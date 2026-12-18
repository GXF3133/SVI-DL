

import torch
import torch.nn as nn
import torch.nn.functional as F


class MixtureOfSpectralFilters(nn.Module):
  

    def __init__(self, channels, group=32, num_filters=4, size=64,
                 init_scale=1e-5, hidden_ratio=0.125, freq_scale=False):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(size)) if freq_scale else None
        self.num_filters = num_filters
        self.channels_per_group = max(1, channels // group)
        self.group = min(group, channels)
        self.bank = nn.Parameter(torch.randn(num_filters, self.channels_per_group, size)
                                 * init_scale)
        hidden = max(8, int(channels * hidden_ratio))
        self.router = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.group * num_filters),
        )

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            xf = x.float()
            batch, channels, length = xf.shape
            spectrum = torch.fft.rfft(xf, dim=-1, norm="ortho")
            bins = spectrum.shape[-1]

            bank = self.bank
            if bank.shape[-1] != bins:
                bank = F.interpolate(bank, size=bins, mode="linear", align_corners=False)

            route = self.router(xf.mean(dim=-1)).view(batch, self.group,
                                                      self.num_filters).tanh()
            weights = torch.einsum("bgf,fcr->bgcr", route, bank).reshape(batch, channels, bins)
            spectrum = torch.complex(spectrum.real * weights, spectrum.imag * weights)
            if self.gain is not None:
                gain = self.gain
                if gain.numel() != bins:
                    gain = F.interpolate(gain.view(1, 1, -1), size=bins,
                                         mode="linear", align_corners=False).view(-1)
                spectrum = spectrum * gain
            filtered = torch.fft.irfft(spectrum, n=length, dim=-1, norm="ortho")
        return (xf + filtered).to(x.dtype)

class MoSFBlock(nn.Module):
  

    def __init__(self, channels, ratio=4, **mosf_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.mosf = MixtureOfSpectralFilters(channels, **mosf_kwargs)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Conv1d(channels, int(channels * ratio), 1),
            nn.GELU(),
            nn.Conv1d(int(channels * ratio), channels, 1),
        )

    def forward(self, x):
        h = self.mosf(self.norm1(x.transpose(1, 2)).transpose(1, 2))
        x = x + h
        f = self.ffn(self.norm2(x.transpose(1, 2)).transpose(1, 2))
        return x + f