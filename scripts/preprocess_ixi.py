"""Prétraitement IXI : recalage T1 → T2, sélection des coupes axiales, normalisation, sauvegarde.

Pour chaque sujet de data/splits.json :
  1. recalage rigide T1 → T2 (SimpleITK, information mutuelle), T1 rééchantillonnée dans la grille T2 ;
  2. réorientation RAS, sélection des coupes axiales dans une bande fixe sous le sommet
     du crâne (10–85 mm, une sur deux), entièrement couvertes par le champ de vue de la T1 ;
  3. pour chaque coupe : carré 256×256 puis normalisation [-1, 1] (fonction `prepare`,
     exactement la même que dans l'application web) ;
  4. sauvegarde data/processed/<split>/<sujet>.npz (t1, t2 : float16, N×256×256) ;
  5. figure de contrôle reports/qc/registration/<split>_<sujet>.png (avant / après recalage)
     et une ligne dans data/processed/registration_log.csv.

Reprise possible : un sujet déjà traité est ignoré (sauf --overwrite).

Usage :
  python scripts/preprocess_ixi.py --limit 3            # essai rapide
  python scripts/preprocess_ixi.py --workers 4          # tout le dataset
"""
import argparse
import csv
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.preprocessing import IMAGE_SIZE, prepare  # noqa: E402

LOG_FIELDS = [
    "subject", "split", "site", "n_slices", "slice_first", "slice_last", "vertex", "coverage_min",
    "mi_init", "mi_final", "rot_x_deg", "rot_y_deg", "rot_z_deg", "tx_mm", "ty_mm", "tz_mm",
    "iterations", "seconds", "flag",
]


def find(raw: Path, modality: str, subject: str) -> Path:
    hits = sorted((raw / modality).glob(f"{subject}-*-{modality}.nii.gz"))
    if not hits:
        raise FileNotFoundError(f"{subject} : pas de {modality} dans {raw / modality}")
    return hits[0]


def select_slices(t2: np.ndarray, coverage: np.ndarray, dz: float, band_mm=(10.0, 85.0),
                  step: int = 2, min_coverage: float = 0.99):
    """Coupes axiales (axe 2, inférieur → supérieur) dans une bande anatomique fixe.

    Le sommet du crâne est la coupe la plus haute dont l'aire de tête atteint 15 % du maximum ;
    on garde les coupes situées entre band_mm[0] et band_mm[1] mm sous ce sommet (du centre
    semi-ovale aux noyaux gris / mésencéphale), une sur `step`, entièrement couvertes par la T1.
    L'aire de tête seule ne suffit pas : en bas, le visage et le cou ont une grande surface.
    """
    areas, covs = [], []
    for k in range(t2.shape[2]):
        s = t2[:, :, k]
        hi = np.percentile(s, 99.5)
        fg = s > 0.10 * hi if hi > 0 else np.zeros_like(s, bool)
        areas.append(fg.sum())
        covs.append(coverage[:, :, k][fg].mean() if fg.any() else 0.0)
    areas, covs = np.array(areas, float), np.array(covs)
    top = int(np.where(areas >= 0.15 * areas.max())[0].max())
    hi_k = top - int(round(band_mm[0] / dz))
    lo_k = max(0, top - int(round(band_mm[1] / dz)))
    band = np.arange(hi_k, lo_k - 1, -step)[::-1]
    keep = band[covs[band] >= min_coverage]
    return keep, covs, top


def qc_figure(path: Path, subject: str, vols: dict, keep: np.ndarray, info: dict):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage import feature

    def unit(img):
        return (prepare(img) + 1) / 2

    def checker(a, b, n=8):
        yy, xx = np.indices(a.shape) * n // np.array(a.shape)[:, None, None]
        return np.where((yy + xx) % 2 == 0, a, b)

    picks = [keep[len(keep) // 5], keep[len(keep) // 2], keep[4 * len(keep) // 5]]
    cols = ["T1 avant (en-têtes)", "T2 (référence)", "Damier avant", "Damier après", "Contours T1 recalée sur T2"]
    fig, axes = plt.subplots(3, 5, figsize=(12.5, 7.6))
    for r, k in enumerate(picks):
        t1h = unit(np.rot90(vols["t1_header"][:, :, k]))
        t1 = unit(np.rot90(vols["t1"][:, :, k]))
        t2 = unit(np.rot90(vols["t2"][:, :, k]))
        edges = feature.canny(t1, sigma=2.0)
        over = np.dstack([t2, t2, t2])
        over[edges] = (1.0, 0.25, 0.1)
        for c, img in enumerate([t1h, t2, checker(t1h, t2), checker(t1, t2), over]):
            ax = axes[r, c]
            ax.imshow(img, cmap=None if img.ndim == 3 else "gray", vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
            if c == 0:
                ax.set_ylabel(f"coupe {k}", fontsize=9)
    fig.suptitle(
        f"{subject} ({info['site']}, {info['split']}) | IM {info['mi_init']:.3f} → {info['mi_final']:.3f} | "
        f"rot ({info['rot_x_deg']:.1f}, {info['rot_y_deg']:.1f}, {info['rot_z_deg']:.1f})° | "
        f"trans ({info['tx_mm']:.1f}, {info['ty_mm']:.1f}, {info['tz_mm']:.1f}) mm | {info['n_slices']} coupes",
        fontsize=9,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=70)
    plt.close(fig)


def process(subject: str, split: str, site: str, args) -> dict:
    from src.data.registration import register_t1_to_t2, to_ras_arrays

    t0 = time.time()
    t1_path, t2_path = find(args.raw, "T1", subject), find(args.raw, "T2", subject)
    res = register_t1_to_t2(t1_path, t2_path, threads=args.threads)
    vols = to_ras_arrays(res, t2_path)
    keep, covs, top = select_slices(vols["t2"], vols["coverage"], vols["dz"], tuple(args.band_mm),
                                    args.step, args.min_coverage)
    if len(keep) < 10:
        raise RuntimeError(f"seulement {len(keep)} coupes retenues")

    t1 = np.stack([prepare(np.rot90(vols["t1"][:, :, k])) for k in keep]).astype(np.float16)
    t2 = np.stack([prepare(np.rot90(vols["t2"][:, :, k])) for k in keep]).astype(np.float16)
    assert t1.shape == t2.shape == (len(keep), IMAGE_SIZE, IMAGE_SIZE)

    rx, ry, rz, tx, ty, tz = res.params
    info = {
        "subject": subject, "split": split, "site": site, "n_slices": len(keep),
        "slice_first": int(keep[0]), "slice_last": int(keep[-1]), "vertex": top,
        "coverage_min": round(float(covs[keep].min()), 4),
        "mi_init": round(res.init_metric, 4), "mi_final": round(res.metric, 4),
        "rot_x_deg": round(np.degrees(rx), 2), "rot_y_deg": round(np.degrees(ry), 2),
        "rot_z_deg": round(np.degrees(rz), 2),
        "tx_mm": round(tx, 2), "ty_mm": round(ty, 2), "tz_mm": round(tz, 2),
        "iterations": res.iterations,
    }
    # Signale les recalages suspects pour inspection visuelle prioritaire
    flags = []
    if max(abs(info[k]) for k in ("rot_x_deg", "rot_y_deg", "rot_z_deg")) > 10:
        flags.append("rotation>10deg")
    if max(abs(info[k]) for k in ("tx_mm", "ty_mm", "tz_mm")) > 15:
        flags.append("translation>15mm")
    if res.metric > res.init_metric:
        flags.append("IM_degradee")
    info["flag"] = "|".join(flags)

    out = args.out / split / f"{subject}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, t1=t1, t2=t2, slices=keep.astype(np.int16), subject=subject, site=site)
    qc_figure(args.qc / f"{split}_{subject}.png", subject, vols, keep, info)
    info["seconds"] = round(time.time() - t0, 1)
    return info


def main():
    ap = argparse.ArgumentParser(description="Prétraitement IXI T1→T2 (recalage + coupes 256×256)")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--splits", type=Path, default=ROOT / "data/splits.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed")
    ap.add_argument("--qc", type=Path, default=ROOT / "reports/qc/registration")
    ap.add_argument("--band-mm", type=float, nargs=2, default=[10.0, 85.0],
                    help="bande de coupes gardées, en mm sous le sommet du crâne")
    ap.add_argument("--step", type=int, default=2, help="garder une coupe sur N")
    ap.add_argument("--min-coverage", type=float, default=0.99, help="fraction de la tête couverte par la T1")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 3))
    ap.add_argument("--limit", type=int, default=0, help="ne traiter que N sujets (essai)")
    ap.add_argument("--only", nargs="*", help="sujets précis (ex. IXI002 IXI035)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    args.threads = max(1, (os.cpu_count() or 2) // args.workers)

    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    import csv as _csv
    with open(ROOT / "docs/ixi_pairs.csv", newline="", encoding="utf-8") as f:
        site_of = {r["subject"]: r["site"] for r in _csv.DictReader(f)}
    jobs = [(s, k) for k in ("train", "val", "test") for s in splits[k]]
    if args.only:
        jobs = [j for j in jobs if j[0] in set(args.only)]
    if not args.overwrite:
        jobs = [j for j in jobs if not (args.out / j[1] / f"{j[0]}.npz").exists()]
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"{len(jobs)} sujets a traiter | {args.workers} processus x {args.threads} threads", flush=True)

    log_path = args.out / "registration_log.csv"
    args.out.mkdir(parents=True, exist_ok=True)
    new_log = not log_path.exists()
    t_start, done, failed = time.time(), 0, []
    with open(log_path, "a", newline="", encoding="utf-8") as logf, ProcessPoolExecutor(args.workers) as pool:
        writer = csv.DictWriter(logf, fieldnames=LOG_FIELDS)
        if new_log:
            writer.writeheader()
        futures = {pool.submit(process, s, k, site_of[s], args): (s, k) for s, k in jobs}
        for fut in as_completed(futures):
            s, k = futures[fut]
            try:
                info = fut.result()
                writer.writerow(info)
                logf.flush()
                done += 1
                eta = (time.time() - t_start) / done * (len(jobs) - done) / 60
                print(f"[{done}/{len(jobs)}] {s} {k:5s} {info['n_slices']:3d} coupes | "
                      f"IM {info['mi_init']:.3f}->{info['mi_final']:.3f} | {info['seconds']:.0f}s "
                      f"{info['flag']} | reste ~{eta:.0f} min", flush=True)
            except Exception as e:  # un sujet en échec n'arrête pas les autres
                failed.append(s)
                print(f"ECHEC {s} : {e}", flush=True)
                traceback.print_exc()
    print(f"Termine : {done} sujets en {(time.time() - t_start) / 60:.1f} min, echecs : {failed or 'aucun'}")


if __name__ == "__main__":
    main()
