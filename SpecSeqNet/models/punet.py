
import torch
import torch.nn as nn

from .blocks import Down, Up, make_block
from .mosf import MixtureOfSpectralFilters, MoSFBlock
from .ssm import BidirectionalSSM


class PUNet(nn.Module):
 
    def __init__(self, in_channels=3, num_classes=2, base_width=32,
                 bottleneck_width=None, depthwise_from=4,
                 fdam_stages=(3, 4, 5), fdam_decoder=False,
                 use_ssm=True, ssm_dim=128, freq_scale=False, mosf_block=False):
        super().__init__()
        w1, w2, w3, w4 = base_width, base_width * 2, base_width * 4, base_width * 8
        mid = bottleneck_width or w4

        def block(in_ch, out_ch, level):
            return make_block(in_ch, out_ch, depthwise=level >= depthwise_from)

        self.c1 = block(in_channels, w1, 1); self.d1 = Down(w1, 1 >= depthwise_from)
        self.c2 = block(w1, w2, 2);          self.d2 = Down(w2, 2 >= depthwise_from)
        self.c3 = block(w2, w3, 3);          self.d3 = Down(w3, 3 >= depthwise_from)
        self.c4 = block(w3, w4, 4);          self.d4 = Down(w4, 4 >= depthwise_from)
        self.c5 = block(w4, mid, 5)

        self.u1 = Up(mid); self.c6 = block(mid // 2 + w4, w4, 4)
        self.u2 = Up(w4);  self.c7 = block(w4 // 2 + w3, w3, 3)
        self.u3 = Up(w3);  self.c8 = block(w3 // 2 + w2, w2, 2)
        self.u4 = Up(w2);  self.c9 = block(w2 // 2 + w1, w1, 1)
        self.out = nn.Conv1d(w1, num_classes, 5, padding="same")

        stages = set(fdam_stages or ())
        make = MoSFBlock if mosf_block else MixtureOfSpectralFilters
        self.mosf3 = make(w3, freq_scale=freq_scale) if 3 in stages else nn.Identity()
        self.mosf4 = make(w4, freq_scale=freq_scale) if 4 in stages else nn.Identity()
        self.mosf5 = make(mid, freq_scale=freq_scale) if 5 in stages else nn.Identity()
        if fdam_decoder:
            self.mosf_o1 = MixtureOfSpectralFilters(w4)
            self.mosf_o2 = MixtureOfSpectralFilters(w3)
            self.mosf_o3 = MixtureOfSpectralFilters(w2)
        else:
            self.mosf_o1 = self.mosf_o2 = self.mosf_o3 = nn.Identity()

        self.ssm = BidirectionalSSM(mid, inner_dim=ssm_dim) if use_ssm else nn.Identity()

    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(-1)

        r1 = self.c1(x)
        r2 = self.c2(self.d1(r1))
        r3 = self.mosf3(self.c3(self.d2(r2)))
        r4 = self.mosf4(self.c4(self.d3(r3)))

        r5 = self.c5(self.d4(r4))
        r5 = self.ssm(r5)
        r5 = self.mosf5(r5)

        o1 = self.mosf_o1(self.c6(self.u1(r5, r4)))
        o2 = self.mosf_o2(self.c7(self.u2(o1, r3)))
        o3 = self.mosf_o3(self.c8(self.u3(o2, r2)))
        o4 = self.c9(self.u4(o3, r1))
        return self.out(o4).transpose(2, 1)


def punet(**kwargs):

    return PUNet(**kwargs)