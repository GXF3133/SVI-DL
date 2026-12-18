
import torch
import torch.nn as nn
import torch.nn.functional as F


class GDSConv1d(nn.Module):
    def __init__(self, cin, cout, k=5, s=1, groups=1, bias=False):
        super().__init__()
        self.dw = nn.Conv1d(cin, cin, k, s, padding=k // 2, groups=cin, bias=bias)
        self.pw = nn.Conv1d(cin, cout, 1, groups=groups, bias=bias)

    def forward(self, x):
        return self.pw(self.dw(x))


class SeismicFeatureExtractor(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.p1 = nn.Sequential(GDSConv1d(cin, cout, 3), nn.BatchNorm1d(cout))
        self.p2 = nn.Sequential(GDSConv1d(cin, cout, 5), nn.BatchNorm1d(cout))
        self.p3 = nn.Sequential(GDSConv1d(cin, cout, 7), nn.BatchNorm1d(cout))

    def forward(self, x):
        return self.p1(x) + self.p2(x) + self.p3(x)


class XiaoNet1D(nn.Module):
    def __init__(self, in_ch=3, n_classes=2, base=7):
        super().__init__()
        c = base
        self.enc1 = nn.Sequential(GDSConv1d(in_ch, c, 7), nn.BatchNorm1d(c), nn.Hardswish(inplace=True))
        self.enc2 = nn.Sequential(GDSConv1d(c, c * 2, 5, 4), nn.BatchNorm1d(c * 2), nn.Hardswish(inplace=True))
        self.enc3 = nn.Sequential(GDSConv1d(c * 2, c * 4, 5, 4), nn.BatchNorm1d(c * 4), nn.Hardswish(inplace=True))
        self.bottleneck = nn.Sequential(GDSConv1d(c * 4, c * 8, 3, 4), nn.BatchNorm1d(c * 8), nn.Hardswish(inplace=True))
        self.multi_scale = SeismicFeatureExtractor(c * 8, c * 8)
        self.dec3 = nn.Sequential(nn.Upsample(scale_factor=4, mode="nearest"),
                                  GDSConv1d(c * 8, c * 4, 5), nn.BatchNorm1d(c * 4), nn.Hardswish(inplace=True))
        self.dec2 = nn.Sequential(nn.Upsample(scale_factor=4, mode="nearest"),
                                  GDSConv1d(c * 4, c * 2, 5), nn.BatchNorm1d(c * 2), nn.Hardswish(inplace=True))
        self.dec1 = nn.Sequential(nn.Upsample(scale_factor=4, mode="nearest"),
                                  GDSConv1d(c * 2, c, 5), nn.BatchNorm1d(c), nn.Hardswish(inplace=True))
        self.out = nn.Conv1d(c, n_classes + 1, 1)   # P / S / noise，取 P

    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(-1)
        L = x.shape[-1]
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.multi_scale(self.bottleneck(e3))
        d3 = self.dec3(b)[..., :e3.size(-1)] + e3
        d2 = self.dec2(d3)[..., :e2.size(-1)] + e2
        d1 = self.dec1(d2)[..., :e1.size(-1)] + e1
        o = self.out(d1)
        if o.shape[-1] != L:
            o = F.interpolate(o, size=L, mode="linear", align_corners=False)
        p = o[:, 0, :]
        return torch.stack([torch.zeros_like(p), p], dim=-1)
