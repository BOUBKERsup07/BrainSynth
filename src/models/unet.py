"""Générateur U-Net 256×256 (Ronneberger et al. 2015 ; variante Pix2Pix d'Isola et al. 2017).

Utilisé par :
  - la baseline U-Net (perte L1 seule, sans discriminateur) ;
  - le générateur de Pix2Pix (L1 + perte adversariale).
"""
import torch
from torch import nn


class Down(nn.Module):
    def __init__(self, cin: int, cout: int, norm: bool = True):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not norm)]
        if norm:
            layers.append(nn.BatchNorm2d(cout))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    def __init__(self, cin: int, cout: int, dropout: float = 0.0):
        super().__init__()
        layers = [nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x, skip):
        return torch.cat([self.block(x), skip], dim=1)


class UNetGenerator(nn.Module):
    """Encodeur-décodeur à 8 niveaux avec skip connections : 256 → 1 → 256.

    Sortie dans [-1, 1] (tanh), comme les images normalisées en entrée.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_filters: int = 64, dropout: float = 0.5):
        super().__init__()
        f = base_filters
        self.downs = nn.ModuleList([
            Down(in_channels, f, norm=False),   # 128
            Down(f, f * 2),                     # 64
            Down(f * 2, f * 4),                 # 32
            Down(f * 4, f * 8),                 # 16
            Down(f * 8, f * 8),                 # 8
            Down(f * 8, f * 8),                 # 4
            Down(f * 8, f * 8),                 # 2
        ])
        self.bottleneck = nn.Sequential(nn.Conv2d(f * 8, f * 8, 4, 2, 1), nn.ReLU(inplace=True))  # 1
        self.ups = nn.ModuleList([
            Up(f * 8, f * 8, dropout),          # 2
            Up(f * 16, f * 8, dropout),         # 4
            Up(f * 16, f * 8, dropout),         # 8
            Up(f * 16, f * 8),                  # 16
            Up(f * 16, f * 4),                  # 32
            Up(f * 8, f * 2),                   # 64
            Up(f * 4, f),                       # 128
        ])
        self.final = nn.Sequential(nn.ConvTranspose2d(f * 2, out_channels, 4, 2, 1), nn.Tanh())  # 256

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
        x = self.bottleneck(x)
        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)
        return self.final(x)
