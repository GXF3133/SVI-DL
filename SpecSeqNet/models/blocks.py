
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):


    def __init__(self, in_channels, out_channels, kernel_size=5):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               padding="same", bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               padding="same", bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.act = nn.LeakyReLU()

    def forward(self, x):
        x = self.act(self.bn1(self.conv1(x)))
        return self.act(self.bn2(self.conv2(x)))


class DSConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=5):
        super().__init__()
        self.dw1 = nn.Conv1d(in_channels, in_channels, kernel_size,
                             padding="same", groups=in_channels, bias=False)
        self.pw1 = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.dw2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                             padding="same", groups=out_channels, bias=False)
        self.pw2 = nn.Conv1d(out_channels, out_channels, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.act = nn.LeakyReLU()

    def forward(self, x):
        x = self.act(self.bn1(self.pw1(self.dw1(x))))
        return self.act(self.bn2(self.pw2(self.dw2(x))))


def make_block(in_channels, out_channels, kernel_size=5, depthwise=False):

    cls = DSConvBlock if depthwise else ConvBlock
    return cls(in_channels, out_channels, kernel_size)


class Down(nn.Module):


    def __init__(self, channels, depthwise=False):
        super().__init__()
        self.pool = nn.MaxPool1d(2)
        if depthwise:
            self.conv = nn.Conv1d(channels, channels, 3, padding="same",
                                  groups=channels, bias=False)
            self.point = nn.Conv1d(channels, channels, 1, bias=False)
        else:
            self.conv = nn.Conv1d(channels, channels, 3, padding="same", bias=False)
            self.point = nn.Identity()
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.LeakyReLU()

    def forward(self, x):
        x = self.pool(x)
        return self.act(self.bn(self.point(self.conv(x))))


class Up(nn.Module):


    def __init__(self, channels):
        super().__init__()
        self.project = nn.Conv1d(channels, channels // 2, 1)

    def forward(self, x, skip):
        up = F.interpolate(x, size=skip.shape[-1], mode="linear", align_corners=False)
        return torch.cat([self.project(up), skip], dim=1)