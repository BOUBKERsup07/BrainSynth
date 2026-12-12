"""Datasets PyTorch lisant data/processed/<split>/<sujet>.npz (produits par scripts/preprocess_ixi.py).

- PairedSlices   : (T1, T2) de la même coupe, pour U-Net et Pix2Pix.
- UnpairedSlices : T1 et T2 tirées indépendamment, pour CycleGAN (on n'exploite pas l'appariement).

Toutes les coupes d'un split sont chargées en mémoire en float16 (≈ 8 Mo par sujet),
et converties en float32 à la volée. Tenseurs renvoyés : 1×256×256 dans [-1, 1].
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load_split(root: Path, split: str, limit: int | None = None):
    files = sorted((Path(root) / split).glob("*.npz"))[:limit]
    if not files:
        raise FileNotFoundError(f"aucun .npz dans {Path(root) / split} (lancer scripts/preprocess_ixi.py)")
    t1, t2, index = [], [], []
    for f in files:
        d = np.load(f)
        t1.append(d["t1"])
        t2.append(d["t2"])
        subject = str(d["subject"])
        index += [(subject, int(s)) for s in d["slices"]]
    return np.concatenate(t1), np.concatenate(t2), index


class PairedSlices(Dataset):
    def __init__(self, root, split: str, flip: bool = False, limit_subjects: int | None = None):
        self.t1, self.t2, self.index = load_split(root, split, limit_subjects)
        self.flip = flip  # symétrie gauche-droite, appliquée identiquement à T1 et T2

    def __len__(self):
        return len(self.t1)

    def __getitem__(self, i):
        a = torch.from_numpy(self.t1[i].astype(np.float32))[None]
        b = torch.from_numpy(self.t2[i].astype(np.float32))[None]
        if self.flip and torch.rand(()) < 0.5:
            a, b = a.flip(-1), b.flip(-1)
        subject, slice_idx = self.index[i]
        return {"t1": a, "t2": b, "subject": subject, "slice": slice_idx}


class UnpairedSlices(PairedSlices):
    """Même source, mais la T2 est tirée au hasard : CycleGAN n'utilise pas les paires."""

    def __init__(self, root, split: str, flip: bool = True, limit_subjects: int | None = None):
        super().__init__(root, split, flip, limit_subjects)

    def __getitem__(self, i):
        # torch.randint et non un np.random.Generator : chaque worker du DataLoader reçoit sa propre graine
        # torch, alors qu'un générateur numpy serait copié à l'identique dans tous les workers.
        j = int(torch.randint(len(self.t2), ()))
        a = torch.from_numpy(self.t1[i].astype(np.float32))[None]
        b = torch.from_numpy(self.t2[j].astype(np.float32))[None]
        if self.flip and torch.rand(()) < 0.5:
            a = a.flip(-1)
        if self.flip and torch.rand(()) < 0.5:
            b = b.flip(-1)
        return {"t1": a, "t2": b}
