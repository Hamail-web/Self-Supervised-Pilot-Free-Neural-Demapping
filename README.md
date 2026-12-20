# Self-Supervised Pilot-Free Neural Demapping With 5G NR LDPC

**Hamail Ali (Corresponding Author), Shervin Vakili**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Code and simulation scripts for online self-supervised neural demapping over OFDM channels using 5G NR LDPC parity-check syndrome feedback and experience replay.

## Repository Structure

```text
Self-Supervised-Pilot-Free-Neural-Demapping/
├── src/
│   ├── models.py            # 2D ResCNN demapper (ConvBlock2D, ResBlock2D, ResCNNDemapper)
│   ├── ofdm_fec_chain.py    # 3GPP 5G NR LDPC + QAM OFDM grid pipeline (Sionna 2.0.1)
│   ├── channel_models.py    # AWGN, flat Rayleigh, 3GPP TR 38.901 TDL, dynamic scheduler
│   ├── adaptation.py        # Syndrome-gated replay buffer and online update engine
│   └── baselines.py         # Exact Log-MAP AWGN, 3GPP LS/LMMSE, and Perfect-CSI MMSE
├── experiments/
│   ├── 01_pretrain_demapper.py         # Stage 1: offline pretraining (AWGN + 0 Hz Rayleigh)
│   ├── 02_online_adaptation.py         # Online self-supervised adaptation on TDL/Rayleigh
│   ├── 03_ablation_study.py            # 4-way ablation: Fixed / No-Replay / Replay / Supervised
│   ├── 04_dynamic_channel_tracking.py  # BER evolution over AWGN -> TDL-A -> TDL-C transitions
│   ├── 05_evaluate_baselines.py        # SNR sweep against conventional baselines
│   └── 06_threshold_sweep.py           # Disagreement threshold sweep (0.10, 0.12, 0.20, 0.30)
├── checkpoints/
│   └── pretrained_demapper_16qam.pt    # Pretrained 16-QAM ResCNN weights
├── results/                            # Saved CSV outputs from experiment runs
├── paper/                              # LaTeX source and generated paper figures
├── requirements.txt
└── README.md
```

## Method Overview

1. **Offline Pretraining (Stage 1):** The 2D ResCNN demapper is pretrained on independent synthetic AWGN (0% pilot overhead) and quasi-static 0 Hz flat block-Rayleigh slots (1.79% sparse phase anchors) over 0-20 dB SNR.
2. **Online Self-Supervised Adaptation (Stage 2):** During deployment on unseen frequency-selective, time-varying 3GPP TDL channels, the receiver decodes soft LLRs using 5G NR LDPC belief propagation. Blocks passing zero syndrome (`H * c_hat^T == 0 mod 2`) and the Hamming disagreement gate (`delta <= 0.12`) are admitted to the replay buffer to drive AdamW updates without ground-truth bit labels.

## Setup

```bash
git clone https://github.com/Hamail-web/Self-Supervised-Pilot-Free-Neural-Demapping.git
cd Self-Supervised-Pilot-Free-Neural-Demapping

python -m venv venv
venv\Scripts\activate   # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Optional: `sionna==2.0.1` is used for 3GPP 5G NR LDPC (`LDPC5GEncoder` / `LDPC5GDecoder`) and 3GPP TR 38.901 TDL channel generation (`TDL`). When Sionna is not installed, `channel_models.py` and `ofdm_fec_chain.py` fall back to PyTorch implementations.

## Running the Experiments

```bash
# 1. Pretrain 16-QAM ResCNN on AWGN + 0 Hz flat Rayleigh (0-20 dB)
python experiments/01_pretrain_demapper.py --mod 16 --epochs 16

# 2. Online self-supervised adaptation on unseen 3GPP TDL-A
python experiments/02_online_adaptation.py --mod 16 --snr_db 16.0 --channel tdl-a

# 3. Four-way ablation on unseen 3GPP TDL-C (Fixed / No-Replay / Replay / Supervised)
python experiments/03_ablation_study.py --mod 16 --snr_db 16.0 --tdl_model C --speed_ms 15.0

# 4. Dynamic channel tracking across AWGN -> TDL-A -> TDL-C
python experiments/04_dynamic_channel_tracking.py --mod 16 --snr_db 16.0

# 5. Baseline BER vs. SNR evaluation
python experiments/05_evaluate_baselines.py --mod 16 --channel awgn

# 6. Disagreement threshold sweep (0.10, 0.12, 0.20, 0.30)
python experiments/06_threshold_sweep.py --mod 16 --snr_db 14.0
```

## Summary of 3GPP TDL Results (16-QAM)

- **Dynamic TDL Tracking (`04_dynamic_channel_tracking.py`, SNR = 16 dB):**
  - **AWGN -> TDL-A (100 ns, 3 m/s):** Fixed raw/post-FEC BER is `0.0679 / 0.0383`; adaptive recovers to `0.0326 / 0.0143` in 333 slots (36 recovery updates, 86.2% transition / 94.0% steady acceptance).
  - **TDL-A -> TDL-C (300 ns, 15 m/s):** Fixed raw/post-FEC BER is `0.1665 / 0.1563`; adaptive recovers to `0.0558 / 0.0193` in 87 slots (9 recovery updates, 78.2% transition / 84.5% steady acceptance).
- **Four-Way Ablation (`03_ablation_study.py`, TDL-C 15 m/s, SNR = 16 dB, slot 480):**
  - Fixed: `0.1699 / 0.1587` | Self-Sup (No Replay): `0.0988 / 0.0631` | Proposed (+ Replay): `0.1037 / 0.0692` | Supervised Upper Bound: `0.0584 / 0.0175`.
- **Threshold Sweep (`06_threshold_sweep.py`, TDL-C 15 m/s, SNR = 14 dB):**
  - `eps = 0.12` yields the highest acceptance (`43.50%`, 20 updates, 100% purity) and lowest post-FEC BER (`0.1044`) compared to `0.10` (`0.1289`), `0.20` (`0.1160`), and `0.30` (`0.1048`).

## Authors

- **Hamail Ali** (Corresponding Author) — Dept. of Electrical Engineering, MCS, NUST; ECCoLe Lab, INRS-EMT (`hamail.hamail-ali@inrs.ca`)
- **Shervin Vakili** — ECCoLe Lab, INRS-EMT, Université du Québec, Montréal, Canada (`shervin.vakili@inrs.ca`)

## Acknowledgments

Supported in part by the Mitacs Globalink Research Internship (GRI) Program and NSERC Discovery Grant RGPIN-2022-04531.
