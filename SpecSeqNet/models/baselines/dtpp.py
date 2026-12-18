
import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConv(nn.Module):
    def __init__(self, cin, cout, k=3, d=1):
        super().__init__()
        self.dw = nn.Conv1d(cin, cin, k, padding=d * (k - 1) // 2, dilation=d, groups=cin, bias=False)
        self.pw = nn.Conv1d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class TCNBlock(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.c1 = DSConv(c, c, 3, d)
        self.c2 = DSConv(c, c, 3, d)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        return x + self.drop(self.c2(self.c1(x)))


class DTPP1D(nn.Module):
    def __init__(self, in_ch=3, n_classes=2, ch=32, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.stem = nn.Sequential(DSConv(in_ch, ch, 7, 1), DSConv(ch, ch, 5, 1))
        self.blocks = nn.ModuleList([TCNBlock(ch, d) for d in dilations])
        self.fuse = nn.Conv1d(ch * len(dilations), ch, 1)
        self.head = nn.Sequential(nn.Conv1d(ch, ch, 3, padding=1), nn.GELU(), nn.Conv1d(ch, n_classes, 1))

    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(-1)
        x = self.stem(x)
        feats = []
        for b in self.blocks:
            x = b(x)
            feats.append(x)
        x = self.fuse(torch.cat(feats, 1))
        return self.head(x).transpose(2, 1)
