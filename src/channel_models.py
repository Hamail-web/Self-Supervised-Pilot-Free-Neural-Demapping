"""
Channel Models for Self-Supervised Pilot-Free Neural Demapping.

Provides PyTorch-compatible channel simulation:
  - AWGNChannel             : Additive White Gaussian Noise
  - RayleighFadingChannel   : Block-fading Rayleigh channel with optional Doppler
  - ThreeGPPTDLChannel      : Standard 3GPP TR 38.901 TDL-A/B/C/D/E time-varying channels
  - DynamicChannelScheduler : Switches channel type mid-experiment for tracking studies

All classes operate on complex64 tensors shaped [Batch, Subcarriers, Symbols].
"""

import math
import numpy as np
import torch

try:
    from sionna.phy.channel.tr38901 import TDL as SionnaTDL
    from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
    SIONNA_TDL_AVAILABLE = True
except ImportError:
    SIONNA_TDL_AVAILABLE = False


class AWGNChannel:
    """
    Additive White Gaussian Noise channel: y = x + n, n ~ CN(0, sigma^2 I).
    """

    def __call__(self, x: torch.Tensor, snr_db: float) -> torch.Tensor:
        sigma2 = 10.0 ** (-snr_db / 10.0)
        sigma = (sigma2 / 2.0) ** 0.5
        noise_re = torch.randn_like(x.real) * sigma
        noise_im = torch.randn_like(x.imag) * sigma
        return x + torch.complex(noise_re, noise_im)

    def get_noise_var(self, snr_db: float) -> float:
        return 10.0 ** (-snr_db / 10.0)


class RayleighFadingChannel:
    """
    Frequency-flat block Rayleigh fading channel with optional Doppler phase rotation.

    Model: y[t] = h[t] * x[t] + n[t], h[t] ~ CN(0, 1).
    When doppler_hz > 0, adjacent OFDM symbols follow a first-order AR Jakes model.
    """

    def __init__(self, doppler_hz: float = 0.0, sample_rate_hz: float = 14000.0):
        self.doppler_hz = doppler_hz
        self.sample_rate_hz = sample_rate_hz
        self._rho = float(np.j0(2 * np.pi * doppler_hz / sample_rate_hz)) if doppler_hz > 0 else 1.0

    def __call__(
        self,
        x: torch.Tensor,
        snr_db: float,
        return_channel: bool = False,
    ):
        batch, n_sc, n_sym = x.shape
        device = x.device
        sigma2 = 10.0 ** (-snr_db / 10.0)
        sigma = (sigma2 / 2.0) ** 0.5

        rho = self._rho
        H_t = torch.zeros(batch, 1, n_sym, dtype=torch.complex64, device=device)

        # Frequency-flat block fading within the coherence block, evolving across symbols
        h_re = torch.randn(batch, 1, device=device) / (2.0 ** 0.5)
        h_im = torch.randn(batch, 1, device=device) / (2.0 ** 0.5)
        H_t[:, :, 0] = torch.complex(h_re, h_im)

        innov_std = ((1.0 - rho ** 2) / 2.0) ** 0.5
        for t in range(1, n_sym):
            if rho == 1.0:
                H_t[:, :, t] = H_t[:, :, 0]
            else:
                innov_re = torch.randn(batch, 1, device=device) * innov_std
                innov_im = torch.randn(batch, 1, device=device) * innov_std
                H_t[:, :, t] = rho * H_t[:, :, t - 1] + torch.complex(innov_re, innov_im)

        H = H_t.expand(batch, n_sc, n_sym).clone()

        y = H * x + torch.complex(
            torch.randn_like(x.real) * sigma,
            torch.randn_like(x.imag) * sigma,
        )

        if return_channel:
            return y, H
        return y

    def get_noise_var(self, snr_db: float) -> float:
        return 10.0 ** (-snr_db / 10.0)


class ThreeGPPTDLChannel:
    """
    Standard 3GPP TR 38.901 Tapped Delay Line (TDL) frequency-selective,
    time-varying channel model powered by Sionna's TR 38.901 implementation.

    Supports models 'A', 'B', 'C', 'D', 'E' with configurable RMS delay spread,
    carrier frequency, and UE speed (Doppler). Falls back to a multi-tap
    frequency-selective PyTorch model if Sionna is unavailable.
    """

    def __init__(
        self,
        model: str = 'A',
        delay_spread: float = 100e-9,
        carrier_frequency: float = 3.5e9,
        speed_ms: float = 3.0,
        subcarrier_spacing: float = 15e3,
        symbol_rate_hz: float = 14000.0,
        num_subcarriers: int = 64,
    ):
        self.model_name = model.upper()
        self.delay_spread = delay_spread
        self.carrier_frequency = carrier_frequency
        self.speed_ms = speed_ms
        self.subcarrier_spacing = subcarrier_spacing
        self.symbol_rate_hz = symbol_rate_hz
        self.num_subcarriers = num_subcarriers
        self.doppler_hz = (speed_ms * carrier_frequency) / 3e8

        self._tdl = None
        self._freqs = None
        if SIONNA_TDL_AVAILABLE:
            self._tdl = SionnaTDL(
                model=self.model_name,
                delay_spread=delay_spread,
                carrier_frequency=carrier_frequency,
                min_speed=speed_ms,
                max_speed=speed_ms,
            )
            self._freqs = subcarrier_frequencies(num_subcarriers, subcarrier_spacing)

    def __call__(
        self,
        x: torch.Tensor,
        snr_db: float,
        return_channel: bool = False,
    ):
        batch, n_sc, n_sym = x.shape
        device = x.device
        sigma2 = 10.0 ** (-snr_db / 10.0)
        sigma = (sigma2 / 2.0) ** 0.5

        if SIONNA_TDL_AVAILABLE and self._tdl is not None and n_sc == self.num_subcarriers:
            a, tau = self._tdl(
                batch_size=batch,
                num_time_steps=n_sym,
                sampling_frequency=self.symbol_rate_hz,
            )
            freqs = self._freqs.to(a.device) if hasattr(self._freqs, 'to') else self._freqs
            # Output shape from Sionna: [batch, 1, 1, 1, 1, n_sym, n_sc]
            h_freq = cir_to_ofdm_channel(freqs, a, tau, normalize=True)
            H = h_freq.view(batch, n_sym, n_sc).permute(0, 2, 1).to(device=device, dtype=torch.complex64)
        else:
            # Multi-tap frequency-selective fallback when Sionna is absent
            n_taps = 6
            tap_delays = torch.linspace(0, self.delay_spread * 3.0, n_taps, device=device)
            tap_powers = torch.exp(-torch.arange(n_taps, dtype=torch.float32, device=device) * 0.6)
            tap_powers = tap_powers / tap_powers.sum()

            rho = float(np.j0(2 * np.pi * self.doppler_hz / self.symbol_rate_hz)) if self.doppler_hz > 0 else 1.0
            taps = torch.zeros(batch, n_taps, n_sym, dtype=torch.complex64, device=device)
            taps[:, :, 0] = torch.complex(
                torch.randn(batch, n_taps, device=device),
                torch.randn(batch, n_taps, device=device),
            ) * torch.sqrt(tap_powers / 2.0).unsqueeze(0)

            innov = torch.sqrt(tap_powers * (1.0 - rho ** 2) / 2.0).unsqueeze(0)
            for t in range(1, n_sym):
                step_noise = torch.complex(
                    torch.randn(batch, n_taps, device=device),
                    torch.randn(batch, n_taps, device=device),
                ) * innov
                taps[:, :, t] = rho * taps[:, :, t - 1] + step_noise

            freqs = torch.arange(n_sc, dtype=torch.float32, device=device) * self.subcarrier_spacing
            phase = -2.0 * math.pi * freqs.unsqueeze(1) * tap_delays.unsqueeze(0)  # [n_sc, n_taps]
            fourier = torch.complex(torch.cos(phase), torch.sin(phase))
            H = torch.einsum('fn,bnt->bft', fourier, taps)

        y = H * x + torch.complex(
            torch.randn_like(x.real) * sigma,
            torch.randn_like(x.imag) * sigma,
        )

        if return_channel:
            return y, H
        return y

    def get_noise_var(self, snr_db: float) -> float:
        return 10.0 ** (-snr_db / 10.0)


class DynamicChannelScheduler:
    """
    Schedules a sequence of channel configurations across OFDM slots to evaluate
    online adaptation under sudden channel transitions (AWGN, Rayleigh, 3GPP TDL).
    """

    def __init__(self, schedule: list):
        self.schedule = sorted(schedule, key=lambda s: s['start_slot'])
        self._channels = {}
        for idx, entry in enumerate(self.schedule):
            ctype = entry['channel'].lower()
            if ctype == 'awgn':
                self._channels[idx] = AWGNChannel()
            elif ctype == 'rayleigh':
                self._channels[idx] = RayleighFadingChannel(
                    doppler_hz=entry.get('doppler_hz', 0.0),
                    sample_rate_hz=entry.get('sample_rate_hz', 14000.0),
                )
            elif ctype == 'tdl':
                self._channels[idx] = ThreeGPPTDLChannel(
                    model=entry.get('model', 'A'),
                    delay_spread=entry.get('delay_spread', 100e-9),
                    carrier_frequency=entry.get('carrier_frequency', 3.5e9),
                    speed_ms=entry.get('speed_ms', 3.0),
                    subcarrier_spacing=entry.get('subcarrier_spacing', 15e3),
                    symbol_rate_hz=entry.get('symbol_rate_hz', 14000.0),
                    num_subcarriers=entry.get('num_subcarriers', 64),
                )
            else:
                raise ValueError(f"Unknown channel type: {entry['channel']}")

    def _get_entry(self, slot: int):
        active_idx = 0
        for idx, entry in enumerate(self.schedule):
            if slot >= entry['start_slot']:
                active_idx = idx
            else:
                break
        return self._channels[active_idx], self.schedule[active_idx]

    def transmit(self, x: torch.Tensor, slot: int, return_channel: bool = False):
        ch, entry = self._get_entry(slot)
        snr_db = entry['snr_db']
        label = entry.get('label', type(ch).__name__)

        if isinstance(ch, AWGNChannel):
            y = ch(x, snr_db)
            if return_channel:
                return y, torch.ones_like(x), label
            return y, label

        if return_channel:
            y, H = ch(x, snr_db, return_channel=True)
            return y, H, label
        y = ch(x, snr_db, return_channel=False)
        return y, label

    def get_schedule_summary(self) -> str:
        lines = ["DynamicChannelScheduler schedule:"]
        for entry in self.schedule:
            ctype = entry['channel'].upper()
            if ctype == 'TDL':
                detail = (
                    f"TDL-{entry.get('model', 'A')} "
                    f"ds={entry.get('delay_spread', 100e-9)*1e9:.0f}ns "
                    f"v={entry.get('speed_ms', 3.0):.1f}m/s"
                )
            else:
                detail = f"Doppler={entry.get('doppler_hz', 0.0):.1f} Hz"
            lines.append(
                f"  Slot {entry['start_slot']:4d}+  |  {ctype:8s} "
                f"|  SNR={entry['snr_db']:5.1f} dB  |  {detail}"
            )
        return "\n".join(lines)
