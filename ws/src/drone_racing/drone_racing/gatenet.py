"""GateNet dari paper MonoRace: U-Net kecil yang menandai piksel mana saja yang termasuk bingkai gate."""
import torch
from torch import nn

SIZE = 384      # piksel, sisi potongan gambar yang dibaca jaringan
FACTOR = 4      # pembagi jumlah kanal U-Net asli


def double(inputs, outputs):
    layers = []
    for channels in (inputs, outputs):
        layers += [nn.Conv2d(channels, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(True)]
    return nn.Sequential(*layers)


class Up(nn.Module):
    def __init__(self, inputs, skip, outputs):
        super().__init__()
        self.grow = nn.Sequential(nn.ConvTranspose2d(inputs, skip, 2, stride=2), nn.BatchNorm2d(skip))
        self.mix = double(skip, outputs)

    def forward(self, x, skip):
        return self.mix(self.grow(x) + skip)


class GateNet(nn.Module):
    """Masukan (n, 3, tinggi, lebar) bernilai 0..1, sisinya kelipatan 16. Keluaran: logit per piksel.

    Saat melatih keluarannya lima peta, dari yang paling kasar ke yang paling halus.
    """

    def __init__(self, factor=FACTOR):
        super().__init__()
        c = [k // factor for k in (64, 128, 256, 512, 512)]
        self.start = double(3, c[0])
        self.down = nn.ModuleList(nn.Sequential(nn.MaxPool2d(2), double(a, b)) for a, b in zip(c, c[1:]))
        ups = [c[2], c[1], c[0], c[0]]
        self.up = nn.ModuleList(Up(a, skip, b) for a, skip, b in zip([c[4], *ups], reversed(c[:4]), ups))
        self.out = nn.ModuleList(nn.Conv2d(k, 1, 1) for k in (c[4], *ups))

    def forward(self, image):
        x, skips = self.start(image), []
        for down in self.down:
            skips.append(x)
            x = down(x)
        maps = [self.out[0](x)] if self.training else []
        for k, up in enumerate(self.up):
            x = up(x, skips.pop())
            if self.training:
                maps.append(self.out[k + 1](x))
        return maps if self.training else self.out[-1](x)


def load_gatenet(path, device='cuda'):
    net = GateNet()
    net.load_state_dict(torch.load(path, map_location=device))
    return net.to(device).eval()
