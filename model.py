"""U-Net forward surrogate for metasurface color-router inverse design.

The network predicts the RGB electric-field amplitude maps (3 x 32 x 32) produced
by a 16 x 16 binary Si3N4 nanopillar metasurface, replacing full-wave FDTD inside
a genetic-algorithm optimization loop. ~4.9M parameters.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Five [Conv 3x3 (no bias) - BatchNorm - ReLU] blocks (first in->out, then out->out)."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        ch = [in_ch, out_ch, out_ch, out_ch, out_ch, out_ch]
        layers = []
        for k in range(5):
            layers += [nn.Conv2d(ch[k], ch[k + 1], 3, padding=1, bias=False),
                       nn.BatchNorm2d(ch[k + 1]), nn.ReLU(inplace=True)]
        self.double_conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.mpconv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.mpconv(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        dy, dx = x2.size(2) - x1.size(2), x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.conv(x)


class ForwardNet(nn.Module):
    """U-Net forward model. Input 1 x 32 x 32 (16 x 16 structure upsampled), output 3 x 32 x 32."""
    def __init__(self, n_channels=1, n_classes=3):
        super().__init__()
        self.inc = DoubleConv(n_channels, 16)
        self.down1 = Down(16, 32)
        self.down2 = Down(32, 64)
        self.down3 = Down(64, 128)
        self.down4 = Down(128, 256)
        self.up1 = Up(256, 128)
        self.up2 = Up(128, 64)
        self.up3 = Up(64, 32)
        self.up4 = Up(32, 16)
        self.outc = OutConv(16, n_classes)
        self.drop = nn.Dropout(0.5)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.drop(self.down3(x3))
        x5 = self.drop(self.down4(x4))
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


if __name__ == "__main__":
    net = ForwardNet()
    n = sum(p.numel() for p in net.state_dict().values())
    print("ForwardNet state_dict size:", f"{n:,}")
