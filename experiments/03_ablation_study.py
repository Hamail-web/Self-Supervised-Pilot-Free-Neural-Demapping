"""
Experiment 03 -- Four-Way Ablation Study on Unseen 3GPP TDL-C Channel.

Compares four configurations starting from the identical pretrained checkpoint
and operating on the exact same out-of-distribution 3GPP TDL-C slot sequence:

  Config A -- Fixed ResCNN (no online weight updates)
  Config B -- Self-Supervised ResCNN without Experience Replay
  Config C -- Self-Supervised ResCNN + Experience Replay (Proposed)
  Config D -- Supervised ResCNN + Experience Replay (Upper Bound using true bits)

Generates `results/03_ablation_16qam_tdlC_snr16.0dB.csv` and `paper/fig_ablation_tdl.png`.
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
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models import ResCNNDemapper
from src.channel_models import ThreeGPPTDLChannel
from src.ofdm_fec_chain import OFDMFECPipeline
from src.adaptation import OnlineSelfSupervisedAdaptation


class SupervisedOnlineAdapter:
    """Upper-bound reference adapting with true transmitted bits and replay."""

    def __init__(self, model, data_bit_mask, anchor_mask=None, lr=6e-4, update_interval=8, batch_size=16, device=None):
        self.model = model
        self.device = device or torch.device('cpu')
        self.data_bit_mask = data_bit_mask.to(self.device)
        self.anchor_mask = anchor_mask.to(self.device) if anchor_mask is not None else None
        self.interval = update_interval
        self.bs = batch_size
        self._buffer = []
        self._step = 0
        self.gradient_steps = 0
        self.opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        self.crit = nn.BCEWithLogitsLoss()

    def step(self, y_grid, true_bits):
        self._buffer.append((y_grid.detach().cpu(), true_bits.detach().cpu()))
        if len(self._buffer) > 2048:
            self._buffer.pop(0)
        self._step += 1
        if self._step % self.interval == 0 and len(self._buffer) >= self.bs:
            batch = random.sample(self._buffer, self.bs)
            yb = torch.stack([s[0] for s in batch]).to(self.device)
            bb = torch.stack([s[1] for s in batch]).float().to(self.device)
            self.model.train()
            self.opt.zero_grad()
            llrs = self.model(yb, anchor_mask=self.anchor_mask)[:, self.data_bit_mask]
            loss = self.crit(llrs, bb)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            self.gradient_steps += 1


def eval_raw_ber(model, pipe, y_grid, true_c, anc_mask, device):
    model.eval()
    with torch.no_grad():
        llrs = pipe.extract_data_llrs(model(y_grid.unsqueeze(0).to(device), anchor_mask=anc_mask))
    raw_ber = ((llrs.cpu() > 0).float() != true_c.cpu()).float().mean().item()
    return llrs, raw_ber


def run(args):
    torch.manual_seed(2027)
    random.seed(2027)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    M = {16: 4, 64: 6}[args.mod]

    ckpt_path = f'checkpoints/pretrained_demapper_{args.mod}qam.pt'
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Run 01_pretrain_demapper.py first ({ckpt_path} missing).")

    def load_model():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt['config']
        m = ResCNNDemapper(cfg['num_bits_per_symbol'], cfg['hidden_dim'], cfg['num_res_blocks'])
        m.load_state_dict(ckpt['model_state_dict'])
        return m.to(device)

    model_fixed = load_model()
    model_noreplay = load_model()
    model_proposed = load_model()
    model_sup = load_model()

    pipe = OFDMFECPipeline(num_bits_per_symbol=M, use_phase_anchor=True, num_ldpc_iter=15, device=str(device))
    anc_mask = pipe.pilot_mask
    ds = 300e-9 if args.tdl_model == 'C' else 100e-9
    ch = ThreeGPPTDLChannel(model=args.tdl_model, delay_spread=ds, speed_ms=args.speed_ms)

    adapter_noreplay = OnlineSelfSupervisedAdaptation(
        model=model_noreplay, lr=6e-4, update_interval=8, mini_batch_size=8,
        epsilon_thresh=0.12, use_replay=False, data_bit_mask=pipe.data_bit_mask,
        anchor_mask=anc_mask, device=device,
    )
    adapter_proposed = OnlineSelfSupervisedAdaptation(
        model=model_proposed, lr=6e-4, update_interval=8, mini_batch_size=16,
        buffer_capacity=2048, epsilon_thresh=0.12, use_replay=True,
        data_bit_mask=pipe.data_bit_mask, anchor_mask=anc_mask, device=device,
    )
    adapter_sup = SupervisedOnlineAdapter(
        model=model_sup, data_bit_mask=pipe.data_bit_mask, anchor_mask=anc_mask,
        lr=6e-4, update_interval=8, batch_size=16, device=device,
    )

    os.makedirs('results', exist_ok=True)
    csv_path = f'results/03_ablation_{args.mod}qam_tdl{args.tdl_model}_snr{args.snr_db}dB.csv'
    results = []

    win_raw = {'A': [], 'B': [], 'C': [], 'D': []}
    win_post = {'A': [], 'B': [], 'C': [], 'D': []}
    eval_llrs = {'A': [], 'D': []}
    eval_u = []

    print(f"[Exp03] 4-Way Ablation | {args.mod}-QAM | TDL-{args.tdl_model} ({args.speed_ms} m/s) | SNR={args.snr_db} dB")
    print(f"{'Slot':>6} | {'Fixed':>10} | {'SSL-NoReplay':>12} | {'SSL+Replay':>10} | {'Supervised':>10} (Raw / Post BER)")
    print("-" * 78)

    for slot in range(args.num_slots):
        u = pipe.generate_random_bits(1)
        c = pipe.encode(u)
        x = pipe.map_to_grid(c)
        y_grid = ch(x, args.snr_db).squeeze(0)
        true_c = c.squeeze(0)

        llrs_a, ra = eval_raw_ber(model_fixed, pipe, y_grid, true_c, anc_mask, device)
        llrs_b, rb = eval_raw_ber(model_noreplay, pipe, y_grid, true_c, anc_mask, device)
        llrs_c, rc = eval_raw_ber(model_proposed, pipe, y_grid, true_c, anc_mask, device)
        llrs_d, rd = eval_raw_ber(model_sup, pipe, y_grid, true_c, anc_mask, device)

        win_raw['A'].append(ra)
        win_raw['B'].append(rb)
        win_raw['C'].append(rc)
        win_raw['D'].append(rd)
        eval_llrs['A'].append(llrs_a)
        eval_llrs['D'].append(llrs_d)
        eval_u.append(u)

        # Decode B and C per slot (also yields post-FEC BER and syndrome check)
        u_b, dec_b, syn_b = pipe.decode_with_syndrome(llrs_b)
        pb = (u_b.cpu() != u.cpu()).float().mean().item()
        win_post['B'].append(pb)
        adapter_noreplay.step(y_grid, dec_b.squeeze(0), bool(syn_b[0].item()), true_bits=true_c)

        u_c, dec_c, syn_c = pipe.decode_with_syndrome(llrs_c)
        pc = (u_c.cpu() != u.cpu()).float().mean().item()
        win_post['C'].append(pc)
        adapter_proposed.step(y_grid, dec_c.squeeze(0), bool(syn_c[0].item()), true_bits=true_c)

        adapter_sup.step(y_grid, true_c)

        if (slot + 1) % args.eval_interval == 0:
            # Batched post-FEC decode for A and D over the window
            u_cat = torch.cat(eval_u, dim=0)
            ua_hat = pipe.decoder_info(torch.cat(eval_llrs['A'], dim=0).to(device))
            ud_hat = pipe.decoder_info(torch.cat(eval_llrs['D'], dim=0).to(device))
            post_a = (ua_hat.cpu() != u_cat.cpu()).float().mean().item()
            post_d = (ud_hat.cpu() != u_cat.cpu()).float().mean().item()

            row = {
                'slot': slot + 1,
                'raw_fixed': sum(win_raw['A']) / len(win_raw['A']),
                'raw_ssl_noreplay': sum(win_raw['B']) / len(win_raw['B']),
                'raw_ssl_replay': sum(win_raw['C']) / len(win_raw['C']),
                'raw_supervised': sum(win_raw['D']) / len(win_raw['D']),
                'post_fixed': post_a,
                'post_ssl_noreplay': sum(win_post['B']) / len(win_post['B']),
                'post_ssl_replay': sum(win_post['C']) / len(win_post['C']),
                'post_supervised': post_d,
                'steps_noreplay': adapter_noreplay.gradient_steps,
                'steps_replay': adapter_proposed.gradient_steps,
            }
            results.append(row)
            print(
                f"{slot+1:6d} | {row['raw_fixed']:.4f}/{row['post_fixed']:.4f} | "
                f"{row['raw_ssl_noreplay']:.4f}/{row['post_ssl_noreplay']:.4f} | "
                f"{row['raw_ssl_replay']:.4f}/{row['post_ssl_replay']:.4f} | "
                f"{row['raw_supervised']:.4f}/{row['post_supervised']:.4f}"
            )
            win_raw = {k: [] for k in win_raw}
            win_post = {k: [] for k in win_post}
            eval_llrs = {'A': [], 'D': []}
            eval_u = []

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # Plot 4-way ablation curve
    slots_x = [r['slot'] for r in results]
    plt.figure(figsize=(7.2, 4.4))
    plt.plot(slots_x, [r['raw_fixed'] for r in results], 'r--o', linewidth=1.8, label='Fixed ResCNN (No Adaptation)')
    plt.plot(slots_x, [r['raw_ssl_noreplay'] for r in results], '-.s', color='#ff7f0e', linewidth=1.8, label='Self-Supervised (No Replay)')
    plt.plot(slots_x, [r['raw_ssl_replay'] for r in results], 'b-^', linewidth=2.2, label='Proposed Self-Supervised + Replay')
    plt.plot(slots_x, [r['raw_supervised'] for r in results], 'g:d', linewidth=2.0, label='Supervised Upper Bound + Replay')
    plt.xlabel('OFDM Slot Index', fontsize=10)
    plt.ylabel('Window-Average Pre-FEC BER', fontsize=10)
    plt.title(f'Four-Way Ablation on Unseen 3GPP TDL-{args.tdl_model} ({args.speed_ms:.0f} m/s, SNR={args.snr_db:.0f} dB)', fontsize=10.5)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(fontsize=8.8)
    plt.tight_layout()
    plt.savefig('paper/fig_ablation_tdl.png', dpi=300)
    plt.close()

    print(f"\n[Exp03] Saved -> {csv_path}, paper/fig_ablation_tdl.png")
    print("[Exp03] Diagnostics (SSL-NoReplay):", adapter_noreplay.get_diagnostics())
    print("[Exp03] Diagnostics (SSL+Replay):  ", adapter_proposed.get_diagnostics())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='4-Way Ablation Study')
    parser.add_argument('--mod', type=int, default=16, choices=[16, 64])
    parser.add_argument('--snr_db', type=float, default=16.0)
    parser.add_argument('--tdl_model', type=str, default='C', choices=['A', 'B', 'C', 'D', 'E'])
    parser.add_argument('--speed_ms', type=float, default=15.0)
    parser.add_argument('--num_slots', type=int, default=640)
    parser.add_argument('--eval_interval', type=int, default=80)
    args = parser.parse_args()
    run(args)
