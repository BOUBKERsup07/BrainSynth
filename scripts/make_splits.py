"""Répartition train / val / test PAR SUJET, stratifiée par site, graine fixe.

Faite avant toute extraction de coupes : un même sujet n'apparaît jamais dans deux
ensembles (pas de fuite de données).

Usage : python scripts/make_splits.py --pairs docs/ixi_pairs.csv --out data/splits.json
"""
import argparse
import csv
import json
import random
from collections import Counter
from datetime import date
from pathlib import Path

EXCLUDE = {
    "IXI014": "T2 tronquée (28 coupes)",
}


def split_subjects(rows, ratios=(0.70, 0.15, 0.15), seed=42):
    by_site: dict[str, list[str]] = {}
    for r in rows:
        by_site.setdefault(r["site"], []).append(r["subject"])
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for site in sorted(by_site):
        subjects = sorted(by_site[site])
        rng.shuffle(subjects)
        n = len(subjects)
        n_val, n_test = round(n * ratios[1]), round(n * ratios[2])
        out["test"] += subjects[:n_test]
        out["val"] += subjects[n_test:n_test + n_val]
        out["train"] += subjects[n_test + n_val:]
    return {k: sorted(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", type=Path, default=Path("docs/ixi_pairs.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/splits.json"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.pairs, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["subject"] not in EXCLUDE]
    splits = split_subjects(rows, seed=args.seed)
    site = {r["subject"]: r["site"] for r in rows}

    # garde-fous
    sets = [set(v) for v in splits.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "fuite entre ensembles"
    assert sum(map(len, sets)) == len(rows)

    payload = {
        "created": date.today().isoformat(),
        "seed": args.seed,
        "ratios": [0.70, 0.15, 0.15],
        "stratified_by": "site",
        "excluded": EXCLUDE,
        "counts": {k: len(v) for k, v in splits.items()},
        "sites": {k: dict(sorted(Counter(site[s] for s in v).items())) for k, v in splits.items()},
        **splits,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for k in ("train", "val", "test"):
        print(f"{k:5s} : {len(splits[k]):3d} sujets  {payload['sites'][k]}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
