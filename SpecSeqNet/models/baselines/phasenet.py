
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(cin, cout, k, s=1):
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, s, padding=k // 2, bias=False),
        nn.BatchNorm1d(cout),
        nn.ReLU(inplace=True),
    )


class PhaseNet1D(nn.Module):
    def __init__(self, in_ch=3, n_classes=2, ch=(32, 64, 128, 256)):
        super().__init__()
        c1, c2, c3, c4 = ch
        self.e1 = nn.Sequential(conv_bn(in_ch, c1, 7, 2), conv_bn(c1, c1, 3))
        self.e2 = nn.Sequential(conv_bn(c1, c2, 3, 2), conv_bn(c2, c2, 3))
        self.e3 = nn.Sequential(conv_bn(c2, c3, 3, 2), conv_bn(c3, c3, 3))
        self.e4 = nn.Sequential(conv_bn(c3, c4, 3, 2), conv_bn(c4, c4, 3))
        self.up4 = nn.ConvTranspose1d(c4, c3, 3, 2, padding=1, output_padding=1)
        self.d4 = nn.Sequential(conv_bn(c3 * 2, c3, 3), conv_bn(c3, c3, 3))
        self.up3 = nn.ConvTranspose1d(c3, c2, 3, 2, padding=1, output_padding=1)
        self.d3 = nn.Sequential(conv_bn(c2 * 2, c2, 3), conv_bn(c2, c2, 3))
        self.up2 = nn.ConvTranspose1d(c2, c1, 3, 2, padding=1, output_padding=1)
        self.d2 = nn.Sequential(conv_bn(c1 * 2, c1, 3), conv_bn(c1, c1, 3))
        self.up1 = nn.ConvTranspose1d(c1, c1, 3, 2, padding=1, output_padding=1)
        self.d1 = nn.Sequential(conv_bn(c1, c1, 3), conv_bn(c1, c1, 3))
        self.out = nn.Conv1d(c1, n_classes, 1)

    @staticmethod
    def _fit(x, ref):
        if x.shape[-1] != ref.shape[-1]:
            x = F.interpolate(x, size=ref.shape[-1], mode="linear", align_corners=False)
        return x

    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(-1)
        L = x.shape[-1]
        x1 = self.e1(x)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        x4 = self.e4(x3)
        y = torch.cat([self._fit(self.up4(x4), x3), x3], 1); y = self.d4(y)
        z = torch.cat([self._fit(self.up3(y), x2), x2], 1); z = self.d3(z)
        w = torch.cat([self._fit(self.up2(z), x1), x1], 1); w = self.d2(w)
        v = self.d1(self.up1(w))
        out = self.out(v)
        if out.shape[-1] != L:
            out = F.interpolate(out, size=L, mode="linear", align_corners=False)
        return out.transpose(2, 1)
