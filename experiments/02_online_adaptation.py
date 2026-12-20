"""
Experiment 02 -- Online Self-Supervised Adaptation on Unseen 3GPP TDL Channels.

Loads the pretrained ResCNN checkpoint and continuously adapts online via
5G NR LDPC syndrome verification and experience replay without true bit labels.

Usage:
    python experiments/02_online_adaptation.py --mod 16 --snr_db 14 --channel tdl-a
"""

import argparse
import csv
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models import ResCNNDemapper
from src.channel_models import AWGNChannel, RayleighFadingChannel, ThreeGPPTDLChannel
from src.ofdm_fec_chain import OFDMFECPipeline
from src.adaptation import OnlineSelfSupervisedAdaptation


def build_channel(channel_name: str):
    c = channel_name.lower()
    if c == 'awgn':
        return AWGNChannel(), False
    if c == 'rayleigh':
        return RayleighFadingChannel(doppler_hz=30.0), True
    if c.startswith('tdl-'):
        model_letter = c.split('-')[1].upper()
        ds = 300e-9 if model_letter == 'C' else 100e-9
        speed = 15.0 if model_letter == 'C' else 3.0
        return ThreeGPPTDLChannel(model=model_letter, delay_spread=ds, speed_ms=speed), True
    raise ValueError(f"Unsupported channel: {channel_name}")


def run(args):
    torch.manual_seed(2026)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    M = {16: 4, 64: 6}[args.mod]

    ckpt_path = f'checkpoints/pretrained_demapper_{args.mod}qam.pt'
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Run 01_pretrain_demapper.py first ({ckpt_path} missing).")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt['config']
    model = ResCNNDemapper(
        num_bits_per_symbol=cfg['num_bits_per_symbol'],
        hidden_dim=cfg['hidden_dim'],
        num_res_blocks=cfg['num_res_blocks'],
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)

    channel_obj, use_anchor = build_channel(args.channel)
    pipe = OFDMFECPipeline(num_bits_per_symbol=M, use_phase_anchor=use_anchor, device=str(device))
    anc_mask = pipe.pilot_mask if use_anchor else None

    adapter = OnlineSelfSupervisedAdaptation(
        model=model,
        lr=1e-4,
        update_interval=16,
        mini_batch_size=16,
        buffer_capacity=2048,
        epsilon_thresh=args.epsilon,
        use_replay=True,
        data_bit_mask=pipe.data_bit_mask,
        anchor_mask=anc_mask,
        device=device,
    )

    os.makedirs('results', exist_ok=True)
    csv_path = f'results/02_online_adaptation_{args.mod}qam_{args.channel}_snr{args.snr_db}dB.csv'
    results = []

    print(f"[Exp02] {args.mod}-QAM | Channel={args.channel} | SNR={args.snr_db} dB | eps={args.epsilon}")

    for slot in range(args.num_slots):
        u = pipe.generate_random_bits(1)
        c = pipe.encode(u)
        x = pipe.map_to_grid(c)
        y_grid = channel_obj(x, args.snr_db).squeeze(0)
        true_bits = c.squeeze(0)

        model.eval()
        with torch.no_grad():
            llrs = pipe.extract_data_llrs(model(y_grid.unsqueeze(0).to(device), anchor_mask=anc_mask))
        u_hat, dec_bits, syn_ok = pipe.decode_with_syndrome(llrs)

        adapter.step(
            y_grid=y_grid,
            decoded_bits=dec_bits.squeeze(0),
            syndrome_zero=bool(syn_ok[0].item()),
            true_bits=true_bits,
        )

        if (slot + 1) % args.eval_interval == 0:
            with torch.no_grad():
                llrs_eval = pipe.extract_data_llrs(model(y_grid.unsqueeze(0).to(device), anchor_mask=anc_mask))
            u_eval, _, _ = pipe.decode_with_syndrome(llrs_eval)
            raw_ber = ((llrs_eval.cpu() > 0).float() != true_bits.cpu()).float().mean().item()
            post_ber = (u_eval.cpu() != u.cpu()).float().mean().item()
            diag = adapter.get_diagnostics()
            row = {
                'slot': slot + 1,
                'raw_ber': f"{raw_ber:.5f}",
                'post_fec_ber': f"{post_ber:.5f}",
                'buffer_size': diag['buffer_size'],
                'admission_rate': f"{diag['buffer_admission_rate']:.4f}",
                'pseudo_label_acc': f"{diag['avg_pseudo_label_acc']:.5f}" if diag['avg_pseudo_label_acc'] is not None else 'N/A',
                'gradient_steps': diag['gradient_steps'],
            }
            results.append(row)
            print(
                f"  Slot {slot+1:4d} | RawBER={raw_ber:.4f} | PostBER={post_ber:.4f} "
                f"| AdmRate={diag['buffer_admission_rate']:.2%} | Steps={diag['gradient_steps']}"
            )

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"[Exp02] Saved -> {csv_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Online Self-Supervised Adaptation')
    parser.add_argument('--mod', type=int, default=16, choices=[16, 64])
    parser.add_argument('--snr_db', type=float, default=14.0)
    parser.add_argument('--channel', type=str, default='tdl-a')
    parser.add_argument('--epsilon', type=float, default=0.12)
    parser.add_argument('--num_slots', type=int, default=1200)
    parser.add_argument('--eval_interval', type=int, default=100)
    args = parser.parse_args()
    run(args)
