"""
Experiment 06 -- Disagreement Threshold Sweep (0.10, 0.12, 0.20, 0.30).

Evaluates the impact of the Hamming disagreement threshold epsilon_thresh on:
  - Pseudo-label acceptance rate
  - Pseudo-label bit accuracy and block purity
  - Number of gradient updates
  - Final adapted pre-FEC and post-FEC BER on unseen 3GPP TDL-C channel
"""

import argparse
import csv
import os
import random
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models import ResCNNDemapper
from src.channel_models import ThreeGPPTDLChannel
from src.ofdm_fec_chain import OFDMFECPipeline
from src.adaptation import OnlineSelfSupervisedAdaptation


def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    M = {16: 4, 64: 6}[args.mod]

    ckpt_path = f'checkpoints/pretrained_demapper_{args.mod}qam.pt'
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Run 01_pretrain_demapper.py first ({ckpt_path} missing).")

    pipe = OFDMFECPipeline(num_bits_per_symbol=M, use_phase_anchor=True, num_ldpc_iter=15, device=str(device))
    anc_mask = pipe.pilot_mask
    thresholds = [0.10, 0.12, 0.20, 0.30]
    summary = []

    print(f"[Exp06] Threshold Sweep | {args.mod}-QAM | TDL-C ({args.speed_ms} m/s) | SNR={args.snr_db} dB")

    for eps in thresholds:
        torch.manual_seed(3030)
        random.seed(3030)

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt['config']
        model = ResCNNDemapper(cfg['num_bits_per_symbol'], cfg['hidden_dim'], cfg['num_res_blocks'])
        model.load_state_dict(ckpt['model_state_dict'])
        model.to(device)

        ch = ThreeGPPTDLChannel(model='C', delay_spread=300e-9, speed_ms=args.speed_ms)
        adapter = OnlineSelfSupervisedAdaptation(
            model=model,
            lr=6e-4,
            update_interval=8,
            mini_batch_size=16,
            buffer_capacity=2048,
            epsilon_thresh=eps,
            use_replay=True,
            data_bit_mask=pipe.data_bit_mask,
            anchor_mask=anc_mask,
            device=device,
        )

        raw_bers, post_bers = [], []
        for slot in range(args.num_slots):
            u = pipe.generate_random_bits(1)
            c = pipe.encode(u)
            x = pipe.map_to_grid(c)
            y_grid = ch(x, args.snr_db).squeeze(0)
            true_c = c.squeeze(0)

            model.eval()
            with torch.no_grad():
                llrs = pipe.extract_data_llrs(model(y_grid.unsqueeze(0).to(device), anchor_mask=anc_mask))
            u_hat, dec_c, syn_ok = pipe.decode_with_syndrome(llrs)

            raw_ber = ((llrs.cpu() > 0).float() != true_c.cpu()).float().mean().item()
            post_ber = (u_hat.cpu() != u.cpu()).float().mean().item()
            raw_bers.append(raw_ber)
            post_bers.append(post_ber)

            adapter.step(
                y_grid=y_grid,
                decoded_bits=dec_c.squeeze(0),
                syndrome_zero=bool(syn_ok[0].item()),
                true_bits=true_c,
            )

        diag = adapter.get_diagnostics()
        late_raw = float(np.mean(raw_bers[-200:]))
        late_post = float(np.mean(post_bers[-200:]))
        row = {
            'epsilon': eps,
            'admission_rate': diag['buffer_admission_rate'],
            'pseudo_bit_accuracy': diag['avg_pseudo_label_acc'] or 0.0,
            'pseudo_block_purity': diag['pseudo_block_purity'] or 0.0,
            'gradient_steps': diag['gradient_steps'],
            'final_raw_ber': late_raw,
            'final_post_ber': late_post,
        }
        summary.append(row)
        print(
            f"  eps={eps:.2f} | Accept={row['admission_rate']:6.2%} | "
            f"BitAcc={row['pseudo_bit_accuracy']:7.4f} | BlkPurity={row['pseudo_block_purity']:6.2%} | "
            f"Updates={row['gradient_steps']:3d} | FinalRawBER={late_raw:.5f} | FinalPostBER={late_post:.5f}"
        )

    os.makedirs('results', exist_ok=True)
    csv_path = f'results/06_threshold_sweep_{args.mod}qam_snr{args.snr_db}dB.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    eps_vals = [r['epsilon'] for r in summary]
    bers = [r['final_raw_ber'] for r in summary]
    accs = [r['admission_rate'] * 100.0 for r in summary]
    purities = [r['pseudo_block_purity'] * 100.0 for r in summary]

    fig, ax1 = plt.subplots(figsize=(6.8, 4.2))
    ax1.plot(eps_vals, bers, 'o-', color='#1f77b4', linewidth=2.0, markersize=7, label='Adapted Pre-FEC BER')
    ax1.set_xlabel('Disagreement Threshold ($\\varepsilon_{\\mathrm{thresh}}$)', fontsize=10)
    ax1.set_ylabel('Final Adapted Pre-FEC BER', fontsize=10, color='#1f77b4')
    ax1.set_xticks(eps_vals)
    ax1.grid(True, linestyle='--', alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(eps_vals, accs, 's--', color='#2ca02c', linewidth=1.8, markersize=6, label='Acceptance Rate (%)')
    ax2.plot(eps_vals, purities, '^:', color='#d62728', linewidth=1.8, markersize=6, label='Block Purity (%)')
    ax2.set_ylabel('Percentage (%)', fontsize=10)
    ax2.set_ylim(0, 105)

    ax1.axvline(0.12, color='gray', linestyle='--', alpha=0.7)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right', fontsize=8.5, framealpha=0.92)
    plt.title(f'Impact of Disagreement Threshold on Adaptation (16-QAM, TDL-C, SNR={args.snr_db:.0f} dB)', fontsize=10.5)
    plt.tight_layout()
    plt.savefig('paper/fig_threshold_sweep.png', dpi=300)
    plt.close(fig)
    print(f"[Exp06] Saved -> {csv_path}, paper/fig_threshold_sweep.png")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Threshold Sweep Experiment')
    parser.add_argument('--mod', type=int, default=16, choices=[16, 64])
    parser.add_argument('--snr_db', type=float, default=16.0)
    parser.add_argument('--speed_ms', type=float, default=15.0)
    parser.add_argument('--num_slots', type=int, default=600)
    args = parser.parse_args()
    run(args)
