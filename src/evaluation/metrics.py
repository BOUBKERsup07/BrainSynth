"""Métriques d'évaluation : PSNR, SSIM, MAE, calculées sur des images dans [0, 1].

Un masque (cerveau) peut être fourni pour ignorer le fond noir, qui gonfle artificiellement les scores.
"""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def brain_mask(img: np.ndarray, threshold: float = 0.05) -> np.ndarray:
    return img > threshold


def compute_metrics(real: np.ndarray, fake: np.ndarray, mask: np.ndarray | None = None) -> dict:
    real, fake = real.astype(np.float64), fake.astype(np.float64)
    if mask is None:
        mask = np.ones_like(real, dtype=bool)
    diff = np.abs(real - fake)[mask]
    mse = float(np.mean(diff ** 2))
    psnr = float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))
    _, ssim_map = structural_similarity(real, fake, data_range=1.0, full=True)
    return {
        "psnr": psnr,
        "ssim": float(ssim_map[mask].mean()),
        "mae": float(diff.mean()),
        "psnr_full": float("inf") if np.array_equal(real, fake) else float(peak_signal_noise_ratio(real, fake, data_range=1.0)),
    }


def error_map(real: np.ndarray, fake: np.ndarray) -> np.ndarray:
    return np.abs(real.astype(np.float32) - fake.astype(np.float32))
