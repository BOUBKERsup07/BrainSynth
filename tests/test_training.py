"""Une itération d'entraînement Pix2Pix de bout en bout, puis chargement du checkpoint par le studio."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.common import linear_decay  # noqa: E402


def test_linear_decay():
    f = linear_decay(100, 50)
    assert f(0) == f(49) == 1.0 and f(75) == 0.5 and f(100) == 0.0


def test_pix2pix_one_step_and_export(tmp_path):
    for split in ("train", "val"):
        (tmp_path / split).mkdir()
        x = np.random.uniform(-1, 1, (2, 256, 256)).astype(np.float16)
        np.savez_compressed(tmp_path / split / "IXI001.npz", t1=x, t2=x, slices=np.arange(2, dtype=np.int16),
                            subject="IXI001", site="Guys")
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "src.training.train_paired", "--config", "configs/pix2pix.yaml",
           "--data", str(tmp_path), "--out", str(out), "--epochs", "1", "--max-steps", "1",
           "--batch-size", "2", "--workers", "0", "--val-slices", "2", "--device", "cpu"]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["epochs_done"] == 1 and summary["params"]["discriminator"] > 0
    state = torch.load(out / "pix2pix.pt", map_location="cpu", weights_only=False)
    assert {"generator", "epoch", "metrics", "config"} <= set(state)
    from src.models.unet import UNetGenerator

    UNetGenerator().load_state_dict(state["generator"])  # même format que app/inference.py
    assert (out / "last.pt").exists() and (out / "history.csv").exists()


def test_cyclegan_one_step_and_export(tmp_path):
    """CycleGAN passe par la même commande (train_paired délègue) et exporte G_AB au format du studio."""
    for split in ("train", "val"):
        (tmp_path / split).mkdir()
        x = np.random.uniform(-1, 1, (2, 256, 256)).astype(np.float16)
        np.savez_compressed(tmp_path / split / "IXI001.npz", t1=x, t2=x, slices=np.arange(2, dtype=np.int16),
                            subject="IXI001", site="Guys")
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "src.training.train_paired", "--config", "configs/cyclegan.yaml",
           "--data", str(tmp_path), "--out", str(out), "--epochs", "1", "--max-steps", "1",
           "--batch-size", "2", "--workers", "0", "--val-slices", "2", "--device", "cpu"]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["type"] == "cyclegan" and summary["epochs_done"] == 1
    state = torch.load(out / "cyclegan.pt", map_location="cpu", weights_only=False)
    from src.models.cyclegan import ResnetGenerator

    ResnetGenerator().load_state_dict(state["generator"])  # même construction que app/inference.py
    last = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert {"G_AB", "G_BA", "D_A", "D_B", "opt_G", "opt_D"} <= set(last)


def test_image_pool():
    from src.training.train_cyclegan import ImagePool

    pool = ImagePool(3)
    x = torch.randn(4, 1, 8, 8)
    assert pool.query(x).shape == x.shape and len(pool.images) == 3
    assert ImagePool(0).query(x) is x
