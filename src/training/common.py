"""Outils partagés par les entraînements : configuration, graine, initialisation, validation, checkpoints."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from src.evaluation.metrics import brain_mask, compute_metrics

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for dotted, value in (overrides or {}).items():
        if value is None:
            continue
        node = cfg
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return cfg


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_weights(net: nn.Module, gain: float = 0.02) -> nn.Module:
    """Initialisation de Pix2Pix / CycleGAN : N(0, 0.02) pour les convolutions, N(1, 0.02) pour les normalisations."""
    def fn(m):
        name = m.__class__.__name__
        if hasattr(m, "weight") and ("Conv" in name or "Linear" in name):
            nn.init.normal_(m.weight, 0.0, gain)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
        elif "Norm" in name and getattr(m, "weight", None) is not None:
            nn.init.normal_(m.weight, 1.0, gain)
            nn.init.zeros_(m.bias)
    return net.apply(fn)


def linear_decay(epochs: int, decay_epoch: int):
    """Taux d'apprentissage constant jusqu'à decay_epoch, puis décroissance linéaire jusqu'à 0."""
    def f(epoch):
        if epoch < decay_epoch:
            return 1.0
        return max(0.0, 1.0 - (epoch - decay_epoch) / max(1, epochs - decay_epoch))
    return f


def count_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


@torch.no_grad()
def validate(generator: nn.Module, loader, device, max_slices: int | None = None):
    """PSNR / SSIM / MAE dans le masque de la tête, sur des images ramenées dans [0, 1].

    Exactement le même calcul que dans le studio web (compute_metrics + brain_mask).
    Retourne (moyennes, un lot d'exemples pour la figure).
    """
    generator.eval()
    sums, n, example = {"psnr": 0.0, "ssim": 0.0, "mae": 0.0}, 0, None
    for batch in loader:
        t1, t2 = batch["t1"].to(device), batch["t2"].to(device)
        fake = generator(t1).float()
        if example is None:
            example = (t1[:4].cpu(), t2[:4].cpu(), fake[:4].cpu())
        real01 = ((t2.cpu().numpy()[:, 0] + 1) / 2).clip(0, 1)
        fake01 = ((fake.cpu().numpy()[:, 0] + 1) / 2).clip(0, 1)
        for r, f in zip(real01, fake01):
            m = compute_metrics(r, f, brain_mask(r))
            for k in sums:
                sums[k] += m[k]
            n += 1
            if max_slices and n >= max_slices:
                break
        if max_slices and n >= max_slices:
            break
    generator.train()
    return {k: v / max(n, 1) for k, v in sums.items()} | {"n_slices": n}, example


def save_samples(path: Path, example, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t1, t2, fake = example
    n = t1.shape[0]
    fig, axes = plt.subplots(n, 4, figsize=(9, 2.3 * n))
    axes = np.atleast_2d(axes)
    for i in range(n):
        a, b, c = [((x[i, 0].numpy() + 1) / 2).clip(0, 1) for x in (t1, t2, fake)]
        for j, (img, name, cmap) in enumerate([(a, "T1", "gray"), (b, "T2 réelle", "gray"),
                                               (c, "T2 générée", "gray"), (np.abs(b - c), "|erreur|", "inferno")]):
            axes[i, j].imshow(img, cmap=cmap, vmin=0, vmax=1 if j < 3 else 0.3)
            axes[i, j].set_xticks([]), axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(name, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


class History:
    """Journal par époque : CSV lisible + TensorBoard si disponible."""

    def __init__(self, out_dir: Path):
        self.csv = out_dir / "history.csv"
        self.tb = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.tb = SummaryWriter(str(out_dir / "tb"))
        except Exception:
            pass

    def log(self, row: dict) -> None:
        new = not self.csv.exists()
        with open(self.csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        if self.tb:
            for k, v in row.items():
                if k != "epoch" and isinstance(v, (int, float)):
                    self.tb.add_scalar(k.replace("_", "/", 1), v, row["epoch"])
            self.tb.flush()


def export_generator(path: Path, generator: nn.Module, epoch: int, metrics: dict, cfg: dict) -> None:
    """Fichier léger chargé par le studio web (app/inference.py) : à copier dans checkpoints/<modèle>.pt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"generator": generator.state_dict(), "epoch": epoch,
                "metrics": {k: round(float(v), 4) for k, v in metrics.items()}, "config": cfg}, path)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
