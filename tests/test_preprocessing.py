import numpy as np

from src.data.preprocessing import prepare, to_unit
from src.evaluation.metrics import compute_metrics


def test_prepare_returns_normalized_square():
    img = np.random.rand(181, 217).astype(np.float32) * 1000
    out = prepare(img)
    assert out.shape == (256, 256)
    assert out.min() >= -1 and out.max() <= 1


def test_identical_images_give_perfect_metrics():
    a = to_unit(prepare(np.random.rand(256, 256)))
    m = compute_metrics(a, a)
    assert m["mae"] == 0 and m["psnr"] == float("inf") and abs(m["ssim"] - 1) < 1e-6


def test_prepare_is_float32():
    assert prepare(np.random.rand(64, 64) * 100).dtype == np.float32
