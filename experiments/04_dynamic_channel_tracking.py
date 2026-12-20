"""
Experiment 04 -- Dynamic Channel Tracking Over Standard 3GPP TDL Transitions.

Evaluates online adaptation under sudden transitions to unseen 3GPP TDL channels:
  Phase 0 (slots    0 -  249): AWGN, 16 dB
  Phase 1 (slots  250 -  849): 3GPP TDL-A (delay spread 100 ns, speed 3 m/s), 16 dB
  Phase 2 (slots  850 - 1599): 3GPP TDL-C (delay spread 300 ns, speed 15 m/s), 16 dB

Logs per-slot BER, moving-average BER evolution, pseudo-label acceptance rate
during transitions, cumulative weight updates, and recovery slot counts.
Generates `paper/fig_dynamic_tdl_tracking.png`.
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
from src.channel_models import DynamicChannelScheduler
from src.ofdm_fec_chain import OFDMFECPipeline
from src.adaptation import OnlineSelfSupervisedAdaptation


def compute_recovery_slots(ber_series: list, start_idx: int, end_idx: int, window: int = 40) -> tuple:
    """
    Measure number of slots after `start_idx` required for moving-average BER
    to reach within 15% of the late-phase adapted steady-state BER.
    """
    phase_slice = ber_series[start_idx:end_idx]
    if len(phase_slice) < window * 2:
        return None, None, None

    ma = np.convolve(phase_slice, np.ones(window) / window, mode='valid')
    initial_peak = float(np.max(ma[:min(len(ma), 40)]))
    steady_state = float(np.mean(phase_slice[-min(200, len(phase_slice) // 3):]))
    target = steady_state * 1.15 + 1e-4

    peak_pos = int(np.argmax(ma[:min(len(ma), 40)]))
    rec_slots = len(phase_slice)
    for idx in range(peak_pos, len(ma)):
        if ma[idx] <= target:
            rec_slots = idx + window // 2
            break
    return initial_peak, steady_state, rec_slots


def run(args):
    torch.manual_seed(42)
    random.seed(42)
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
    model_adaptive = load_model()

    pipe = OFDMFECPipeline(num_bits_per_symbol=M, use_phase_anchor=True, num_ldpc_iter=15, device=str(device))
    anc_mask = pipe.pilot_mask

    adapter_noreplay = OnlineSelfSupervisedAdaptation(
        model=model_noreplay, lr=6e-4, update_interval=8, mini_batch_size=8,
        epsilon_thresh=0.12, use_replay=False, data_bit_mask=pipe.data_bit_mask,
        anchor_mask=anc_mask, device=device,
    )
    adapter = OnlineSelfSupervisedAdaptation(
        model=model_adaptive, lr=6e-4, update_interval=8, mini_batch_size=16,
        buffer_capacity=2048, epsilon_thresh=0.12, use_replay=True,
        data_bit_mask=pipe.data_bit_mask, anchor_mask=anc_mask, device=device,
    )

    t1 = args.t1
    t2 = args.t2
    total_slots = args.num_slots

    schedule = [
        {'start_slot': 0,  'channel': 'awgn', 'snr_db': args.snr_db, 'label': 'AWGN'},
        {'start_slot': t1, 'channel': 'tdl',  'model': 'A', 'delay_spread': 100e-9,
         'speed_ms': 3.0,  'snr_db': args.snr_db, 'label': 'TDL-A (3 m/s)'},
        {'start_slot': t2, 'channel': 'tdl',  'model': 'C', 'delay_spread': 300e-9,
         'speed_ms': 15.0, 'snr_db': args.snr_db, 'label': 'TDL-C (15 m/s)'},
    ]
    scheduler = DynamicChannelScheduler(schedule)
    print(scheduler.get_schedule_summary())

    raw_fixed_log, raw_noreplay_log, raw_adapt_log = [], [], []
    post_noreplay_log, post_adapt_log = [], []
    fixed_llrs_buf, true_u_buf = [], []
    phase_log = []

    for slot in range(total_slots):
        u = pipe.generate_random_bits(1)
        c = pipe.encode(u)
        x = pipe.map_to_grid(c)
        y_grid_b, phase_label = scheduler.transmit(x, slot)
        y_grid = y_grid_b.squeeze(0)
        true_c = c.squeeze(0)
        true_u_buf.append(u)

        # Fixed baseline raw BER (batched post-FEC decode later for speed)
        model_fixed.eval()
        with torch.no_grad():
            llrs_f = pipe.extract_data_llrs(model_fixed(y_grid.unsqueeze(0).to(device), anchor_mask=anc_mask))
        raw_fixed_log.append(((llrs_f.cpu() > 0).float() != true_c.cpu()).float().mean().item())
        fixed_llrs_buf.append(llrs_f.cpu())

        # No-Replay model
        model_noreplay.eval()
        with torch.no_grad():
            llrs_nr = pipe.extract_data_llrs(model_noreplay(y_grid.unsqueeze(0).to(device), anchor_mask=anc_mask))
        raw_noreplay_log.append(((llrs_nr.cpu() > 0).float() != true_c.cpu()).float().mean().item())
        u_nr, dec_nr, syn_nr = pipe.decode_with_syndrome(llrs_nr)
        post_noreplay_log.append((u_nr.cpu() != u.cpu()).float().mean().item())
        adapter_noreplay.step(y_grid, dec_nr.squeeze(0), bool(syn_nr[0].item()), true_bits=true_c)

        # Proposed Adaptive + Replay model
        model_adaptive.eval()
        with torch.no_grad():
            llrs_ad = pipe.extract_data_llrs(model_adaptive(y_grid.unsqueeze(0).to(device), anchor_mask=anc_mask))
        raw_adapt_log.append(((llrs_ad.cpu() > 0).float() != true_c.cpu()).float().mean().item())
        u_ad, dec_ad, syn_ad = pipe.decode_with_syndrome(llrs_ad)
        post_adapt_log.append((u_ad.cpu() != u.cpu()).float().mean().item())
        adapter.step(y_grid, dec_ad.squeeze(0), bool(syn_ad[0].item()), true_bits=true_c)

        phase_log.append(phase_label)

        if (slot + 1) % 150 == 0:
            w = slice(max(0, slot - 49), slot + 1)
            acc_w = np.mean(adapter.admitted_history[w])
            print(
                f"  Slot {slot+1:4d} [{phase_label:14s}] | "
                f"Fixed={np.mean(raw_fixed_log[w]):.4f} | "
                f"NoRep={np.mean(raw_noreplay_log[w]):.4f} | "
                f"Adapt={np.mean(raw_adapt_log[w]):.4f} | "
                f"PostAdapt={np.mean(post_adapt_log[w]):.4f} | "
                f"Acc={acc_w:.1%} | Upd={adapter.gradient_steps}"
            )

    # Batched post-FEC BER for Fixed model
    post_fixed_log = []
    for i in range(0, total_slots, 40):
        ll_b = torch.cat(fixed_llrs_buf[i:i + 40], dim=0).to(device)
        u_b = torch.cat(true_u_buf[i:i + 40], dim=0).cpu()
        u_hat = pipe.decoder_info(ll_b).cpu()
        for j in range(u_hat.shape[0]):
            post_fixed_log.append((u_hat[j] != u_b[j]).float().mean().item())

    os.makedirs('results', exist_ok=True)
    csv_path = f'results/04_dynamic_tdl_{args.mod}qam_snr{args.snr_db}dB.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'slot', 'phase', 'raw_ber_fixed', 'raw_ber_noreplay', 'raw_ber_adaptive',
            'post_ber_fixed', 'post_ber_noreplay', 'post_ber_adaptive',
            'admitted', 'cumulative_updates',
        ])
        for i in range(total_slots):
            writer.writerow([
                i + 1, phase_log[i],
                f"{raw_fixed_log[i]:.6f}", f"{raw_noreplay_log[i]:.6f}", f"{raw_adapt_log[i]:.6f}",
                f"{post_fixed_log[i]:.6f}", f"{post_noreplay_log[i]:.6f}", f"{post_adapt_log[i]:.6f}",
                int(adapter.admitted_history[i]), adapter.gradient_steps_history[i],
            ])

    metrics_rows = []
    for pname, s_idx, e_idx in [('TDL-A (3 m/s)', t1, t2), ('TDL-C (15 m/s)', t2, total_slots)]:
        peak, steady, rec_slots = compute_recovery_slots(raw_adapt_log, s_idx, e_idx, window=40)
        trans_end = min(e_idx, s_idx + (rec_slots if rec_slots else 200))
        acc_trans = float(np.mean(adapter.admitted_history[s_idx:trans_end]))
        acc_steady = float(np.mean(adapter.admitted_history[max(s_idx, e_idx - 200):e_idx]))
        updates_rec = adapter.gradient_steps_history[trans_end - 1] - (adapter.gradient_steps_history[s_idx - 1] if s_idx > 0 else 0)
        updates_phase = adapter.gradient_steps_history[e_idx - 1] - (adapter.gradient_steps_history[s_idx - 1] if s_idx > 0 else 0)
        fixed_mean = float(np.mean(raw_fixed_log[s_idx:e_idx]))
        fixed_post = float(np.mean(post_fixed_log[s_idx:e_idx]))
        adapt_late = float(np.mean(raw_adapt_log[max(s_idx, e_idx - 200):e_idx]))
        adapt_post_late = float(np.mean(post_adapt_log[max(s_idx, e_idx - 200):e_idx]))
        metrics_rows.append({
            'transition': pname,
            'fixed_raw_ber': fixed_mean,
            'fixed_post_ber': fixed_post,
            'peak_raw_ber': peak,
            'adapted_steady_raw_ber': adapt_late,
            'adapted_steady_post_ber': adapt_post_late,
            'recovery_slots': rec_slots,
            'acc_rate_transition': acc_trans,
            'acc_rate_steady': acc_steady,
            'updates_to_recover': updates_rec,
            'updates_total_phase': updates_phase,
        })
        print(
            f"\n[Summary {pname}] Fixed(raw/post)={fixed_mean:.4f}/{fixed_post:.4f} -> "
            f"Peak={peak:.4f} -> Adapted(raw/post)={adapt_late:.4f}/{adapt_post_late:.4f} | "
            f"Recovery={rec_slots} slots | Updates={updates_rec} (total {updates_phase}) | "
            f"AcceptRate(trans/steady)={acc_trans:.1%}/{acc_steady:.1%}"
        )

    metrics_path = f'results/04_transition_metrics_{args.mod}qam.csv'
    with open(metrics_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=metrics_rows[0].keys())
        writer.writeheader()
        writer.writerows(metrics_rows)

    plot_tracking_figure(
        raw_fixed_log, raw_noreplay_log, raw_adapt_log,
        adapter.admitted_history, adapter.gradient_steps_history,
        t1, t2, total_slots, args.snr_db,
        out_path='paper/fig_dynamic_tdl_tracking.png',
    )
    print(f"[Exp04] Saved -> {csv_path}, {metrics_path}, paper/fig_dynamic_tdl_tracking.png")


def plot_tracking_figure(
    raw_fixed, raw_noreplay, raw_adapt, admitted_hist, updates_hist,
    t1, t2, total_slots, snr_db, out_path
):
    win = 40
    kernel = np.ones(win) / win
    slots = np.arange(win, total_slots + 1)

    ma_fixed = np.convolve(raw_fixed, kernel, mode='valid')
    ma_noreplay = np.convolve(raw_noreplay, kernel, mode='valid')
    ma_adapt = np.convolve(raw_adapt, kernel, mode='valid')
    ma_acc = np.convolve(np.array(admitted_hist, dtype=float), kernel, mode='valid') * 100.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 5.8), sharex=True, gridspec_kw={'height_ratios': [2.2, 1.0]})

    ax1.semilogy(slots, np.clip(ma_fixed, 1e-4, 1.0), color='#d62728', linestyle='--', linewidth=1.6, label='Fixed ResCNN (No Adaptation)')
    ax1.semilogy(slots, np.clip(ma_noreplay, 1e-4, 1.0), color='#ff7f0e', linestyle='-.', linewidth=1.6, label='Self-Supervised ResCNN (No Replay)')
    ax1.semilogy(slots, np.clip(ma_adapt, 1e-4, 1.0), color='#1f77b4', linestyle='-', linewidth=2.1, label='Proposed Self-Supervised + Replay')

    ax1.axvline(t1, color='k', linestyle=':', linewidth=1.2)
    ax1.axvline(t2, color='k', linestyle=':', linewidth=1.2)
    ax1.text(t1 * 0.5, 0.25, f'AWGN\n({snr_db:.0f} dB)', ha='center', fontsize=9, fontweight='bold')
    ax1.text((t1 + t2) * 0.5, 0.25, '3GPP TDL-A\n(100 ns, 3 m/s)', ha='center', fontsize=9, fontweight='bold')
    ax1.text((t2 + total_slots) * 0.5, 0.25, '3GPP TDL-C\n(300 ns, 15 m/s)', ha='center', fontsize=9, fontweight='bold')

    ax1.set_ylabel('Moving-Average Pre-FEC BER', fontsize=10)
    ax1.set_ylim(2e-3, 0.45)
    ax1.grid(True, which='both', linestyle='--', alpha=0.35)
    ax1.legend(loc='lower right', fontsize=8.8, framealpha=0.92)
    ax1.set_title(f'Online BER Evolution Across Standard 3GPP TDL Transitions (16-QAM, SNR = {snr_db:.0f} dB)', fontsize=11)

    ax2.plot(slots, ma_acc, color='#2ca02c', linewidth=1.8, label='Pseudo-Label Acceptance Rate (%)')
    ax2.axvline(t1, color='k', linestyle=':', linewidth=1.2)
    ax2.axvline(t2, color='k', linestyle=':', linewidth=1.2)
    ax2.set_ylabel('Accept Rate (%)', fontsize=10, color='#2ca02c')
    ax2.set_ylim(0, 108)
    ax2.set_xlabel('OFDM Slot Index', fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.35)

    ax2b = ax2.twinx()
    ax2b.plot(np.arange(1, total_slots + 1), updates_hist, color='#9467bd', linestyle='--', linewidth=1.5, label='Cumulative Weight Updates')
    ax2b.set_ylabel('Weight Updates', fontsize=10, color='#9467bd')

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='lower right', fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Dynamic 3GPP TDL Channel Tracking')
    parser.add_argument('--mod', type=int, default=16, choices=[16, 64])
    parser.add_argument('--snr_db', type=float, default=16.0)
    parser.add_argument('--t1', type=int, default=250)
    parser.add_argument('--t2', type=int, default=800)
    parser.add_argument('--num_slots', type=int, default=1500)
    args = parser.parse_args()
    run(args)
