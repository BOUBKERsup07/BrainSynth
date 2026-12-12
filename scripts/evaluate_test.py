"""Évaluation finale sur le split TEST (87 sujets jamais vus) : inférence des 3 modèles + métriques par coupe.

Le test n'a servi à rien jusqu'ici (ni entraînement, ni choix d'époque, ni réglages) : c'est la seule mesure
non biaisée. Mêmes métriques que la validation et le studio : PSNR, SSIM, MAE dans le masque de la tête,
images ramenées dans [0, 1].

Sorties (experiments/results/test/) :
  metrics_per_slice.csv     modèle, sujet, site, coupe, psnr, ssim, mae
  preds_<modèle>.npy        T2 générées (float16, N×256×256), réutilisées par analyze_test.py pour les figures
  index.csv                 ordre des coupes (sujet, site, coupe) commun aux fichiers preds_*.npy
  timing.json               temps d'inférence CPU par coupe (expérience 5)

Usage : python scripts/evaluate_test.py [--models unet pix2pix cyclegan] [--limit-subjects N] [--threads 12]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import load_split  # noqa: E402
from src.evaluation.metrics import brain_mask, compute_metrics  # noqa: E402
from src.models.cyclegan import ResnetGenerator  # noqa: E402
from src.models.unet import UNetGenerator  # noqa: E402

BUILD = {"unet": lambda: UNetGenerator(dropout=0.0), "pix2pix": UNetGenerator, "cyclegan": ResnetGenerator,
         "pix2pix_gan_only": UNetGenerator}


def site_of_subjects(root: Path) -> dict:
    return {f.stem: str(np.load(f)["site"]) for f in sorted((root / "test").glob("*.npz"))}


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["unet", "pix2pix", "cyclegan"])
    ap.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--out", default=str(ROOT / "experiments/results/test"))
    ap.add_argument("--limit-subjects", type=int)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=0, help="threads CPU (0 = défaut de torch)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    out, root = Path(args.out), Path(args.data)
    out.mkdir(parents=True, exist_ok=True)

    t1, t2, index = load_split(root, "test", args.limit_subjects)
    sites = site_of_subjects(root)
    print(f"test : {len(index)} coupes, {len({s for s, _ in index})} sujets | CPU {torch.get_num_threads()} threads", flush=True)
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["i", "subject", "site", "slice"])
        w.writerows((i, s, sites[s], k) for i, (s, k) in enumerate(index))

    csv_path = out / "metrics_per_slice.csv"
    done = set()
    if csv_path.exists():  # reprise : on ne refait pas un modèle déjà évalué en entier
        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for mname in {r["model"] for r in rows}:
            if sum(r["model"] == mname for r in rows) == len(index) and (out / f"preds_{mname}.npy").exists():
                done.add(mname)
    timing = json.loads((out / "timing.json").read_text(encoding="utf-8")) if (out / "timing.json").exists() else {}

    for mname in args.models:
        if mname in done:
            print(f"{mname} : déjà évalué, ignoré", flush=True)
            continue
        state = torch.load(Path(args.checkpoints) / f"{mname}.pt", map_location="cpu", weights_only=False)
        G = BUILD[mname]()
        G.load_state_dict(state["generator"])
        G.eval()
        cfg_name = state.get("config", {}).get("name", mname)
        print(f"== {mname} ({cfg_name}, époque {state.get('epoch')}) ==", flush=True)
        preds = np.empty_like(t2, dtype=np.float16)
        t0 = time.time()
        with torch.inference_mode():
            for s in range(0, len(t1), args.batch_size):
                x = torch.from_numpy(t1[s:s + args.batch_size].astype(np.float32))[:, None]
                preds[s:s + len(x)] = G(x)[:, 0].numpy().astype(np.float16)
                if (s // args.batch_size) % 20 == 0:
                    el = time.time() - t0
                    print(f"  {s + len(x)}/{len(t1)} coupes | reste ~{el / (s + len(x)) * (len(t1) - s - len(x)) / 60:.0f} min",
                          flush=True)
        total = time.time() - t0
        # temps unitaire (une coupe à la fois, comme dans le studio)
        with torch.inference_mode():
            x1 = torch.from_numpy(t1[:1].astype(np.float32))[:, None]
            G(x1)
            ts = []
            for _ in range(5):
                a = time.perf_counter()
                G(x1)
                ts.append(time.perf_counter() - a)
        timing[mname] = {"checkpoint": cfg_name, "epoch": state.get("epoch"), "slices": len(t1),
                         "batch_seconds_per_slice": round(total / len(t1), 4),
                         "single_slice_seconds": round(float(np.median(ts)), 4),
                         "threads": torch.get_num_threads()}
        np.save(out / f"preds_{mname}.npy", preds)

        rows = []
        for i, (subj, k) in enumerate(index):  # coupe par coupe : pas de copie float32 du split entier en mémoire
            real01 = ((t2[i].astype(np.float32) + 1) / 2).clip(0, 1)
            fake01 = ((preds[i].astype(np.float32) + 1) / 2).clip(0, 1)
            m = compute_metrics(real01, fake01, brain_mask(real01))
            rows.append({"model": mname, "subject": subj, "site": sites[subj], "slice": k,
                         "psnr": round(m["psnr"], 4), "ssim": round(m["ssim"], 5), "mae": round(m["mae"], 5)})
        new = not csv_path.exists()
        if not new:  # retire d'éventuelles lignes partielles de ce modèle
            with open(csv_path, encoding="utf-8") as f:
                keep = [r for r in csv.DictReader(f) if r["model"] != mname]
            new = True
            rows = keep + rows
        with open(csv_path, "w" if new else "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["model", "subject", "site", "slice", "psnr", "ssim", "mae"])
            w.writeheader()
            w.writerows(rows)
        (out / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
        mine = [r for r in rows if r["model"] == mname]
        print(f"  {mname} : PSNR {np.mean([r['psnr'] for r in mine]):.2f} dB | SSIM {np.mean([float(r['ssim']) for r in mine]):.3f} "
              f"| MAE {np.mean([float(r['mae']) for r in mine]):.4f} | {total / 60:.1f} min", flush=True)
    print("terminé →", out, flush=True)


if __name__ == "__main__":
    main()
