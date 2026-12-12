"""Pix2Pix (Isola et al., 2017) : générateur U-Net + discriminateur PatchGAN 70×70 conditionnel."""
from torch import nn

from .unet import UNetGenerator

__all__ = ["UNetGenerator", "PatchGANDiscriminator"]


class PatchGANDiscriminator(nn.Module):
    """Classe chaque patch 70×70 comme réel/généré. Entrée : concat(T1, T2) en conditionnel.

    Pour 256×256 en entrée, la sortie est une carte 30×30 de logits.
    """

    def __init__(self, in_channels: int = 2, base_filters: int = 64, n_layers: int = 3, norm=nn.BatchNorm2d):
        super().__init__()
        f = base_filters
        layers = [nn.Conv2d(in_channels, f, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True)]
        mult = 1
        for i in range(1, n_layers + 1):
            prev, mult = mult, min(2 ** i, 8)
            stride = 2 if i < n_layers else 1
            layers += [nn.Conv2d(f * prev, f * mult, 4, stride, 1, bias=False), norm(f * mult), nn.LeakyReLU(0.2, inplace=True)]
        layers.append(nn.Conv2d(f * mult, 1, 4, 1, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
