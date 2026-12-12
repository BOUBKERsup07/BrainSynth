"""Vérifie les paires T1/T2 IXI : sujets communs, dimensions, orientations, voxels.

Usage :
    python scripts/check_pairs.py --raw data/raw --csv docs/ixi_pairs.csv
"""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import nibabel as nib

SUBJECT_RE = re.compile(r"(IXI\d{3})")


def index_by_subject(folder: Path) -> dict[str, Path]:
    files = {}
    for f in sorted(folder.glob("*.nii.gz")):
        m = SUBJECT_RE.match(f.name)
        if m:
            files[m.group(1)] = f
    return files


def describe(path: Path) -> dict:
    img = nib.load(path)  # lit seulement l'en-tête
    zooms = tuple(round(float(z), 3) for z in img.header.get_zooms()[:3])
    return {
        "shape": tuple(img.shape[:3]),
        "voxel_mm": zooms,
        "orientation": "".join(nib.aff2axcodes(img.affine)),
        "site": path.name.split("-")[1],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--csv", type=Path, default=None, help="export détaillé par sujet")
    args = p.parse_args()

    t1, t2 = index_by_subject(args.raw / "T1"), index_by_subject(args.raw / "T2")
    common = sorted(t1.keys() & t2.keys())
    print(f"T1 : {len(t1)} sujets | T2 : {len(t2)} sujets | T1 ET T2 : {len(common)}")
    print(f"T1 sans T2 : {len(t1.keys() - t2.keys())} | T2 sans T1 : {len(t2.keys() - t1.keys())}")

    rows, stats = [], {k: Counter() for k in ("t1_shape", "t2_shape", "t1_orient", "t2_orient", "site")}
    for sid in common:
        a, b = describe(t1[sid]), describe(t2[sid])
        rows.append({"subject": sid, "site": a["site"],
                     "t1_shape": a["shape"], "t1_voxel_mm": a["voxel_mm"], "t1_orient": a["orientation"],
                     "t2_shape": b["shape"], "t2_voxel_mm": b["voxel_mm"], "t2_orient": b["orientation"]})
        stats["t1_shape"][a["shape"]] += 1
        stats["t2_shape"][b["shape"]] += 1
        stats["t1_orient"][a["orientation"]] += 1
        stats["t2_orient"][b["orientation"]] += 1
        stats["site"][a["site"]] += 1

    for name, counter in stats.items():
        print(f"\n{name}:")
        for value, n in counter.most_common():
            print(f"  {value}: {n}")

    if args.csv and rows:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(f"\nDétail exporté : {args.csv}")


if __name__ == "__main__":
    main()
