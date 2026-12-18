
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..mosf import MixtureOfSpectralFilters
from ..ssm import BidirectionalSSM


def window_partition(x, w):
    B, L, C = x.shape
    nW = L // w
    return x.view(B, nW, w, C).reshape(B * nW, w, C), nW


def window_reverse(win, w, nW, L):
    B = win.shape[0] // nW
    return win.view(B, nW, w, -1).reshape(B, L, -1)


class WindowAttention1d(nn.Module):
    def __init__(self, dim, heads, window):
        super().__init__()
        self.h = heads
        self.d = dim // heads
        self.scale = self.d ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.bias_table = nn.Parameter(torch.zeros((2 * window - 1), heads))
        nn.init.trunc_normal_(self.bias_table, std=0.02)
        idx = torch.arange(window); rel = idx[:, None] - idx[None, :] + window - 1
        self.register_buffer('rel_index', rel.reshape(-1), persistent=False)

    def forward(self, x, L):
        BnW, w, C = x.shape
        qkv = self.qkv(x).reshape(BnW, w, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        bias = self.bias_table[self.rel_index].reshape(w, w, self.h).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(BnW, w, C)
        return self.proj(out)


class SwinBlock1d(nn.Module):
    def __init__(self, dim, heads, window, shift, mlp_ratio=2.0):
        super().__init__()
        self.window = window
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention1d(dim, heads, window)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x, L):
        w, sh = self.window, self.shift
        shortcut = x
        h = self.norm1(x)
        if sh:
            h = torch.roll(h, shifts=-sh, dims=1)
        win, nW = window_partition(h, w)
        win = self.attn(win, L)
        h = window_reverse(win, w, nW, L)
        if sh:
            h = torch.roll(h, shifts=sh, dims=1)
        x = shortcut + h
        return x + self.mlp(self.norm2(x))


class RSTB1d(nn.Module):
    def __init__(self, dim, heads, window, num_blocks, mlp_ratio=2.0, mixer="msa"):
        super().__init__()
        if mixer == "msa":
            self.blocks = nn.ModuleList([
                SwinBlock1d(dim, heads, window, 0 if i % 2 == 0 else window // 2, mlp_ratio)
                for i in range(num_blocks)])
        else:

            self.blocks = nn.ModuleList([
                MixerBlock1d(dim, mixer if mixer != "hybrid" else ("mosf" if i % 2 == 0 else "ssm"),
                             mlp_ratio)
                for i in range(num_blocks)])
        self.conv = nn.Conv1d(dim, dim, 3, padding=1)

    def forward(self, x, L):
        res = x
        for b in self.blocks:
            x = b(x, L)
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return x + res


class SwinIR1D(nn.Module):
    def __init__(self, in_ch=3, n_classes=2, dim=64, num_rstb=4, blocks_per_rstb=2,
                 heads=4, window=64, use_fdam=True, use_mamba=False, mamba_dim=128,
                 mixer="msa"):
        super().__init__()
        self.window = window
        self.shallow = nn.Conv1d(in_ch, dim, 3, padding=1)
        self.mixer = mixer
        self.body = nn.ModuleList([RSTB1d(dim, heads, window, blocks_per_rstb, mixer=mixer)
                                   for _ in range(num_rstb)])
        self.norm = nn.LayerNorm(dim)
        self.conv_tail = nn.Conv1d(dim, dim, 3, padding=1)

        self.fdam = MixtureOfSpectralFilters(dim) if (use_fdam and mixer == "msa") else nn.Identity()
        self.mamba = BidirectionalSSM(dim, inner_dim=mamba_dim) if (use_mamba and mixer == "msa") else nn.Identity()
        self.head = nn.Conv1d(dim, n_classes, 3, padding=1)

    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(-1)
        B, C, L = x.shape
        pad = (-L) % self.window
        xp = F.pad(x, (0, pad)) if pad else x
        h = self.shallow(xp).transpose(1, 2)          # (B,L,C)
        for blk in self.body:
            h = blk(h, h.shape[1])
        h = self.norm(h).transpose(1, 2)
        h = self.fdam(h)
        h = self.mamba(h)
        h = self.conv_tail(h)
        h = self.head(h)
        if pad:
            h = h[..., :L]
        return h.transpose(2, 1)

class SpectralMixer(nn.Module):


    def __init__(self, dim, kind="mosf", **kwargs):
        super().__init__()
        if kind == "mosf":
            self.op = MixtureOfSpectralFilters(dim, **kwargs)
        elif kind == "ssm":
            self.op = BidirectionalSSM(dim, inner_dim=kwargs.get("inner_dim", 128))
        else:
            raise ValueError(f"{kind}")

    def forward(self, x):
        return self.op(x.transpose(1, 2)).transpose(1, 2)


class MixerBlock1d(nn.Module):


    def __init__(self, dim, kind="mosf", mlp_ratio=2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = SpectralMixer(dim, kind)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x, L=None):
        x = x + self.mixer(self.norm1(x))
        return x + self.mlp(self.norm2(x))