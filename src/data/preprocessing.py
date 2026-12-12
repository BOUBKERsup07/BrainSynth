"""Prétraitement partagé entre l'entraînement et l'inférence (même normalisation des deux côtés)."""
from pathlib import Path

import numpy as np

IMAGE_SIZE = 256


def normalize(img: np.ndarray, low: float = 0.5, high: float = 99.5) -> np.ndarray:
    """Découpe les percentiles extrêmes puis ramène l'intensité dans [-1, 1]."""
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, [low, high])
    if hi <= lo:
        return np.full_like(img, -1.0)
    return (np.clip((img - lo) / (hi - lo), 0, 1) * 2 - 1).astype(np.float32)


def to_unit(img: np.ndarray) -> np.ndarray:
    """[-1, 1] → [0, 1] (pour l'affichage et les métriques)."""
    return np.clip((img + 1) / 2, 0, 1)


def resize_square(img: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Complète en carré (fond = minimum) puis redimensionne, sans déformer l'anatomie."""
    import cv2

    h, w = img.shape
    s = max(h, w)
    canvas = np.full((s, s), img.min(), dtype=np.float32)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA if s > size else cv2.INTER_LINEAR)


def load_slice(path: Path, slice_index: int | None = None) -> tuple[np.ndarray, dict]:
    """Charge une coupe 2D depuis PNG/JPG, .npy ou NIfTI (.nii / .nii.gz).

    Pour un volume, on prend une coupe axiale (index donné, sinon la coupe centrale).
    Retourne l'image brute (float32) et des informations sur la source.
    """
    name = path.name.lower()
    info = {"source": path.name}
    if name.endswith((".nii", ".nii.gz")):
        import nibabel as nib

        vol = nib.as_closest_canonical(nib.load(str(path)))  # RAS : l'axe 2 est axial
        data = np.asarray(vol.dataobj, dtype=np.float32)
        if data.ndim == 4:
            data = data[..., 0]
        n = data.shape[2]
        idx = n // 2 if slice_index is None else int(np.clip(slice_index, 0, n - 1))
        img = np.rot90(data[:, :, idx])  # orientation radiologique pour l'affichage
        info.update(kind="nifti", n_slices=n, slice_index=idx)
    elif name.endswith(".npy"):
        img = np.load(path).astype(np.float32)
        if img.ndim == 3:
            n = img.shape[0]
            idx = n // 2 if slice_index is None else int(np.clip(slice_index, 0, n - 1))
            img = img[idx]
            info.update(n_slices=n, slice_index=idx)
        info["kind"] = "npy"
    else:
        from PIL import Image

        img = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
        info["kind"] = "image"
    return np.ascontiguousarray(img), info


def prepare(img: np.ndarray) -> np.ndarray:
    """Image brute → tableau 256×256 normalisé dans [-1, 1], prêt pour le modèle."""
    return normalize(resize_square(img))
