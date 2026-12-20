"""
Neural Demapper Architecture for 2D OFDM Resource Grids.

Processes received 2D time-frequency OFDM resource grids and outputs calibrated
soft Log-Likelihood Ratios (LLRs) for downstream 5G NR LDPC decoding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock2D(nn.Module):
    """2D Convolutional Block with Group Normalization and GELU activation."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True)
        self.norm = nn.GroupNorm(num_groups=1, num_channels=out_channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResBlock2D(nn.Module):
    """2D Residual Convolutional Block to preserve fine time-frequency channel correlations."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.norm1 = nn.GroupNorm(num_groups=1, num_channels=channels)
        self.act1 = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.norm2 = nn.GroupNorm(num_groups=1, num_channels=channels)
        self.act2 = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act1(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act2(out + residual)


class ResCNNDemapper(nn.Module):
    """
    Joint 2D Time-Frequency Residual CNN Neural Demapper.

    Supports both:
      - Pilot-free AWGN reception (anchor_mask=None, relative deviation channels = 0)
      - Ultra-sparse phase-anchor reception (<= 2.1% overhead) under fading/TDL channels,
        providing coarse bulk phase derotation plus interpolated relative anchor deviation.
    """

    def __init__(
        self,
        num_bits_per_symbol: int = 4,
        hidden_dim: int = 48,
        num_res_blocks: int = 3,
        temperature: float = 1.0,
        fft_size: int = 64,
        num_ofdm_symbols: int = 14,
    ):
        super().__init__()
        self.num_bits_per_symbol = num_bits_per_symbol
        self.hidden_dim = hidden_dim

        # 4 channels: [Re(y_in), Im(y_in), Re(h_rel), Im(h_rel)]
        self.input_proj = ConvBlock2D(in_channels=4, out_channels=hidden_dim)

        self.res_blocks = nn.ModuleList([
            ResBlock2D(channels=hidden_dim) for _ in range(num_res_blocks)
        ])

        self.output_conv = nn.Conv2d(hidden_dim, num_bits_per_symbol, kernel_size=3, padding=1, bias=True)
        self.scale = nn.Parameter(torch.tensor(temperature, dtype=torch.float32))

        # Coordinate grid mapping sparse anchor locations (sc=4::8, sym=[2,11]) onto [64, 14]
        sc_coords = (torch.arange(fft_size, dtype=torch.float32) - 4.0) / 56.0 * 2.0 - 1.0
        sym_coords = (torch.arange(num_ofdm_symbols, dtype=torch.float32) - 2.0) / 9.0 * 2.0 - 1.0
        gy, gx = torch.meshgrid(sc_coords.clamp(-1.0, 1.0), sym_coords.clamp(-1.0, 1.0), indexing='ij')
        self.register_buffer('anchor_interp_grid', torch.stack([gx, gy], dim=-1).unsqueeze(0))

    def forward(
        self,
        y_grid: torch.Tensor,
        anchor_mask: torch.Tensor = None,
        anchor_symbol: complex = (1.0 + 1.0j) / (2.0 ** 0.5),
    ) -> torch.Tensor:
        """
        Forward pass returning calibrated soft LLRs [Batch, Subcarriers * Symbols * M].
        """
        if torch.is_complex(y_grid):
            B, SC, SYM = y_grid.shape
            h_rel = torch.zeros(B, SC, SYM, dtype=torch.complex64, device=y_grid.device)
            if anchor_mask is not None and anchor_mask.any():
                # Coarse bulk phase/gain normalization + 2D relative anchor deviation
                h_anc = y_grid[:, 4::8, [2, 11]] / anchor_symbol  # [B, 8, 2]
                h_bulk = h_anc.mean(dim=(-2, -1), keepdim=True)
                y_in = y_grid * torch.conj(h_bulk) / (h_bulk.abs() ** 2 + 0.05)

                h_dev = (h_anc / (h_bulk + 1e-6)) - 1.0
                h_ri = torch.stack([h_dev.real, h_dev.imag], dim=1)
                grid = self.anchor_interp_grid.expand(B, -1, -1, -1)
                h_2d = F.grid_sample(h_ri, grid, mode='bilinear', padding_mode='border', align_corners=True)
                h_rel = torch.complex(h_2d[:, 0], h_2d[:, 1])
            else:
                y_in = y_grid

            x = torch.stack([y_in.real, y_in.imag, h_rel.real, h_rel.imag], dim=1).float()
        else:
            x = y_grid

        feat = self.input_proj(x)
        for block in self.res_blocks:
            feat = block(feat)

        raw_logits = self.output_conv(feat)
        calibrated_llrs = raw_logits * self.scale

        b, m, sc, sym = calibrated_llrs.shape
        return calibrated_llrs.permute(0, 2, 3, 1).contiguous().view(b, -1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
