"""CycleGAN (Zhu et al., 2017) : générateur ResNet à 9 blocs + discriminateurs PatchGAN (InstanceNorm)."""
from functools import partial

from torch import nn

from .pix2pix import PatchGANDiscriminator


class ResnetBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, bias=False), nn.InstanceNorm2d(dim), nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, bias=False), nn.InstanceNorm2d(dim),
        )

    def forward(self, x):
        return x + self.block(x)


class ResnetGenerator(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_filters: int = 64, n_blocks: int = 9):
        super().__init__()
        f = base_filters
        layers = [nn.ReflectionPad2d(3), nn.Conv2d(in_channels, f, 7, bias=False), nn.InstanceNorm2d(f), nn.ReLU(inplace=True)]
        for m in (1, 2):  # sous-échantillonnage ×4
            layers += [nn.Conv2d(f * m, f * m * 2, 3, 2, 1, bias=False), nn.InstanceNorm2d(f * m * 2), nn.ReLU(inplace=True)]
        layers += [ResnetBlock(f * 4) for _ in range(n_blocks)]
        for m in (4, 2):  # sur-échantillonnage ×4
            layers += [nn.ConvTranspose2d(f * m, f * m // 2, 3, 2, 1, output_padding=1, bias=False),
                       nn.InstanceNorm2d(f * m // 2), nn.ReLU(inplace=True)]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(f, out_channels, 7), nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def cyclegan_discriminator(in_channels: int = 1, base_filters: int = 64) -> PatchGANDiscriminator:
    """Discriminateur non conditionnel (une seule modalité en entrée)."""
    return PatchGANDiscriminator(in_channels, base_filters, norm=partial(nn.InstanceNorm2d))
