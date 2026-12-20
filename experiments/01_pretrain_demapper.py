"""
Experiment 01 -- Supervised Pretraining of ResCNN Demapper.

Pretrains ResCNNDemapper strictly on AWGN and quasi-static flat Rayleigh
fading (doppler_hz = 0.0) over SNR in [0, 20] dB using independent training
realizations (seed 100). Unseen 3GPP TDL multipath/Doppler channels are
reserved strictly for online evaluation.

Usage:
    python experiments/01_pretrain_demapper.py --mod 16 --epochs 25
"""

import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models import ResCNNDemapper
from src.channel_models import AWGNChannel, RayleighFadingChannel
from src.ofdm_fec_chain import OFDMFECPipeline


def generate_pretrain_batch(
    pipe_awgn: OFDMFECPipeline,
    pipe_fading: OFDMFECPipeline,
    awgn_ch: AWGNChannel,
    rayleigh_ch: RayleighFadingChannel,
    batch_size: int,
    snr_db_range: tuple,
    channel_type: str,
    device: torch.device,
):
    """Generate one supervised pretraining batch with independent realizations."""
    snr_lo, snr_hi = snr_db_range
    snr_db = torch.rand(1).item() * (snr_hi - snr_lo) + snr_lo

    if channel_type == 'awgn':
        bits = torch.randint(0, 2, (batch_size, pipe_awgn.n), dtype=torch.float32, device=device)
        x = pipe_awgn.map_to_grid(bits)
        y = awgn_ch(x, snr_db)
        return y, bits, pipe_awgn.data_bit_mask, None
    else:
        bits = torch.randint(0, 2, (batch_size, pipe_fading.n), dtype=torch.float32, device=device)
        x = pipe_fading.map_to_grid(bits)
        y = rayleigh_ch(x, snr_db)
        return y, bits, pipe_fading.data_bit_mask, pipe_fading.pilot_mask


def pretrain(args):
    torch.manual_seed(100)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    M = {16: 4, 64: 6, 256: 8}[args.mod]

    print(f"[Pretrain] Device: {device} | Mod: {args.mod}-QAM | Epochs: {args.epochs}")
    print("[Pretrain] Channels: AWGN (0% pilots) + Quasi-static Flat Rayleigh (0 Hz, 1.79% anchor)")
    print("[Pretrain] SNR Range: [0.0, 20.0] dB | Seed: 100")

    hidden_dim = 48 if args.mod == 16 else 64
    num_res_blocks = 3 if args.mod == 16 else 4
    model = ResCNNDemapper(num_bits_per_symbol=M, hidden_dim=hidden_dim, num_res_blocks=num_res_blocks).to(device)
    print(f"[Pretrain] Parameters: {model.count_parameters():,}")

    pipe_awgn = OFDMFECPipeline(num_bits_per_symbol=M, use_phase_anchor=False, device=str(device))
    pipe_fading = OFDMFECPipeline(num_bits_per_symbol=M, use_phase_anchor=True, device=str(device))
    awgn_ch = AWGNChannel()
    rayleigh_ch = RayleighFadingChannel(doppler_hz=0.0)

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss()

    snr_range = (0.0, 20.0)
    best_loss = float('inf')
    os.makedirs('checkpoints', exist_ok=True)
    ckpt_path = f'checkpoints/pretrained_demapper_{args.mod}qam.pt'

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for step in range(args.steps_per_epoch):
            ctype = 'awgn' if step % 2 == 0 else 'rayleigh'
            y_grid, bits, mask, anc_mask = generate_pretrain_batch(
                pipe_awgn, pipe_fading, awgn_ch, rayleigh_ch,
                args.batch_size, snr_range, ctype, device
            )

            optimizer.zero_grad()
            llrs = model(y_grid, anchor_mask=anc_mask)[:, mask]
            loss = criterion(llrs, bits)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / args.steps_per_epoch
        elapsed = time.time() - t0
        print(f"  Epoch {epoch:3d}/{args.epochs} | Loss={avg_loss:.4f} | LR={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
                'config': {
                    'num_bits_per_symbol': M,
                    'hidden_dim': hidden_dim,
                    'num_res_blocks': num_res_blocks,
                    'modulation': f'{args.mod}-QAM',
                    'pretrain_channels': ['awgn', 'rayleigh_flat_0hz'],
                    'pretrain_snr_db': [0.0, 20.0],
                    'seed': 100,
                }
            }, ckpt_path)

    print(f"[Pretrain] Complete. Best loss: {best_loss:.4f} -> {ckpt_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pretrain ResCNN Demapper')
    parser.add_argument('--mod', type=int, default=16, choices=[16, 64, 256])
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--steps_per_epoch', type=int, default=40)
    args = parser.parse_args()
    pretrain(args)
