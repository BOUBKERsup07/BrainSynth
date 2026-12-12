import torch

from src.models.cyclegan import ResnetGenerator, cyclegan_discriminator
from src.models.pix2pix import PatchGANDiscriminator
from src.models.unet import UNetGenerator


def test_unet_shape_and_range():
    g = UNetGenerator().eval()
    y = g(torch.randn(2, 1, 256, 256))
    assert y.shape == (2, 1, 256, 256)
    assert y.min() >= -1 and y.max() <= 1


def test_patchgan_output_is_30x30():
    d = PatchGANDiscriminator(in_channels=2)
    assert d(torch.randn(2, 2, 256, 256)).shape == (2, 1, 30, 30)


def test_cyclegan_shapes():
    g = ResnetGenerator().eval()
    assert g(torch.randn(1, 1, 256, 256)).shape == (1, 1, 256, 256)
    assert cyclegan_discriminator()(torch.randn(1, 1, 256, 256)).shape == (1, 1, 30, 30)
