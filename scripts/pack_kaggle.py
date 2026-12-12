"""Prépare les deux zips à téléverser sur Kaggle (Datasets → New Dataset).

  dist/brainsynth-code.zip            code (src/, configs/, notebooks/kaggle_train.ipynb), ~100 Ko
  dist/brainsynth-ixi-processed.zip   coupes prétraitées (data/processed/{train,val,test}) + splits.json, ~1,9 Go

Le code n'est pas poussé sur GitHub : on l'envoie comme Dataset Kaggle, à remplacer
(« New Version ») à chaque modification.

Usage : python scripts/pack_kaggle.py [--code-only]
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


def add_tree(zf: zipfile.ZipFile, base: Path, pattern: str, arc_root: str = "") -> int:
    n = 0
    for p in sorted(base.glob(pattern)):
        if p.is_file() and "__pycache__" not in p.parts:
            zf.write(p, Path(arc_root) / p.relative_to(base))
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-only", action="store_true")
    args = ap.parse_args()
    DIST.mkdir(exist_ok=True)

    code = DIST / "brainsynth-code.zip"
    with zipfile.ZipFile(code, "w", zipfile.ZIP_DEFLATED) as zf:
        n = sum(add_tree(zf, ROOT, pat) for pat in ("src/**/*.py", "configs/*.yaml", "notebooks/kaggle_train.ipynb",
                                                      "requirements.txt"))
    print(f"{code.relative_to(ROOT)} : {n} fichiers, {code.stat().st_size / 1e3:.0f} Ko")

    if args.code_only:
        return
    data = DIST / "brainsynth-ixi-processed.zip"
    with zipfile.ZipFile(data, "w", zipfile.ZIP_STORED) as zf:  # .npz déjà compressés
        n = sum(add_tree(zf, ROOT / "data/processed", f"{s}/*.npz") for s in ("train", "val", "test"))
        zf.write(ROOT / "data/splits.json", "splits.json")
        zf.write(ROOT / "data/processed/registration_log.csv", "registration_log.csv")
    print(f"{data.relative_to(ROOT)} : {n} sujets, {data.stat().st_size / 1e9:.2f} Go")


if __name__ == "__main__":
    main()
