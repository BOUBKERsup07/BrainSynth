"""Split par sujet (pas de fuite) et sélection des coupes."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_splits import split_subjects  # noqa: E402
from preprocess_ixi import select_slices  # noqa: E402


def _rows():
    sites = ["Guys"] * 60 + ["HH"] * 30 + ["IOP"] * 10
    return [{"subject": f"IXI{i:03d}", "site": s} for i, s in enumerate(sites)]


def test_split_disjoint_complete_and_stratified():
    sp = split_subjects(_rows(), seed=42)
    tr, va, te = map(set, (sp["train"], sp["val"], sp["test"]))
    assert not (tr & va or tr & te or va & te)
    assert len(tr | va | te) == 100
    iop = {f"IXI{i:03d}" for i in range(90, 100)}
    assert len(iop & te) >= 1 and len(iop & va) >= 1  # chaque site présent en test


def test_split_reproducible():
    assert split_subjects(_rows(), seed=42) == split_subjects(_rows(), seed=42)
    assert split_subjects(_rows(), seed=42) != split_subjects(_rows(), seed=1)


def test_select_slices_band_and_coverage():
    # tête synthétique : 100 coupes de 1 mm, sommet en k = 89
    t2 = np.zeros((32, 32, 100), np.float32)
    t2[4:28, 4:28, :90] = 1.0
    cov = np.ones_like(t2, bool)
    keep, _, top = select_slices(t2, cov, dz=1.0, band_mm=(10, 50), step=2)
    assert top == 89
    assert keep.max() == 79 and keep.min() >= 39 and np.all(np.diff(keep) == 2)
    cov[:, :, 79] = False  # coupe non couverte par la T1 → écartée
    keep2, _, _ = select_slices(t2, cov, dz=1.0, band_mm=(10, 50), step=2)
    assert 79 not in keep2


@pytest.mark.skipif(not (ROOT / "data/splits.json").exists(), reason="splits.json non généré")
def test_real_splits_file_has_no_leak():
    sp = json.loads((ROOT / "data/splits.json").read_text(encoding="utf-8"))
    tr, va, te = map(set, (sp["train"], sp["val"], sp["test"]))
    assert not (tr & va or tr & te or va & te)
    assert "IXI014" not in tr | va | te


def test_paired_dataset(tmp_path):
    from src.data.dataset import PairedSlices, UnpairedSlices

    (tmp_path / "train").mkdir()
    for sid in ("IXI001", "IXI002"):
        x = np.random.uniform(-1, 1, (3, 256, 256)).astype(np.float16)
        np.savez_compressed(tmp_path / "train" / f"{sid}.npz", t1=x, t2=-x,
                            slices=np.arange(3, dtype=np.int16), subject=sid, site="Guys")
    ds = PairedSlices(tmp_path, "train", flip=True)
    assert len(ds) == 6
    item = ds[4]
    assert item["t1"].shape == (1, 256, 256) and item["t1"].dtype.is_floating_point
    assert np.allclose(item["t1"].numpy(), -item["t2"].numpy())  # paire préservée, même après flip
    assert item["subject"] == "IXI002"
    assert UnpairedSlices(tmp_path, "train")[0]["t2"].shape == (1, 256, 256)
