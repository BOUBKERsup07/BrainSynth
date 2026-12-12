"""Analyse des résultats de test (après scripts/evaluate_test.py) : tableaux, tests statistiques, figures.

Unité statistique = le SUJET (moyenne de ses ~31 coupes), pas la coupe : les coupes d'un même cerveau ne sont
pas indépendantes. Comparaisons appariées par sujet : test de Wilcoxon signé, correction de Bonferroni.

Sorties :
  experiments/results/test/report.md         tableaux (global, par site, tests, coût, recalage CycleGAN)
  experiments/results/test/per_subject.csv   moyennes par sujet et par modèle
  experiments/results/summary.json           tableau de la landing page (/api/results)
  reports/figures/test_*.png, training_*.png figures du rapport

Usage : python scripts/analyze_test.py [--no-shift]
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import load_split  # noqa: E402
from src.evaluation.metrics import brain_mask, compute_metrics  # noqa: E402

LABELS = {"unet": "U-Net (L1)", "pix2pix": "Pix2Pix v2 (L1 + GAN)", "pix2pix_gan_only": "GAN seul (sans L1)", "cyclegan": "CycleGAN (non apparié)"}
COLORS = {"unet": "#4C72B0", "pix2pix": "#DD8452", "pix2pix_gan_only": "#C44E52", "cyclegan": "#55A868"}
METRICS = ("psnr", "ssim", "mae")
RES, TEST, FIG = ROOT / "experiments/results", ROOT / "experiments/results/test", ROOT / "reports/figures"


def to01(x):
    return ((x.astype(np.float32) + 1) / 2).clip(0, 1)


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean_std(v):
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{np.mean(v):.3f}"


def estimate_cyclegan_shift(max_shift=6, n_slices=120):
    """Décalage vertical global de CycleGAN, estimé sur la VALIDATION (jamais sur le test)."""
    import torch

    from src.models.cyclegan import ResnetGenerator

    t1, t2, _ = load_split(ROOT / "data/processed", "val")
    idx = np.linspace(0, len(t1) - 1, n_slices).round().astype(int)
    G = ResnetGenerator()
    G.load_state_dict(torch.load(ROOT / "checkpoints/cyclegan.pt", map_location="cpu", weights_only=False)["generator"])
    G.eval()
    with torch.inference_mode():
        fake = np.concatenate([G(torch.from_numpy(t1[idx[s:s + 16]].astype(np.float32))[:, None])[:, 0].numpy()
                               for s in range(0, len(idx), 16)])
    real = to01(t2[idx])
    fake = to01(fake)
    scores = {}
    for dy in range(-max_shift, max_shift + 1):
        scores[dy] = float(np.mean([compute_metrics(r, np.roll(f, dy, 0), brain_mask(r))["psnr"] for r, f in zip(real, fake)]))
    return max(scores, key=scores.get), scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-shift", action="store_true", help="ne pas estimer le décalage de CycleGAN")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_csv(TEST / "metrics_per_slice.csv")
    index = read_csv(TEST / "index.csv")
    models = [m for m in LABELS if any(r["model"] == m for r in rows)]
    timing = json.loads((TEST / "timing.json").read_text(encoding="utf-8"))
    site = {r["subject"]: r["site"] for r in index}

    # ---- moyennes par sujet ----
    per = defaultdict(lambda: defaultdict(list))  # per[model][subject] -> [(psnr, ssim, mae)]
    for r in rows:
        per[r["model"]][r["subject"]].append([float(r[k]) for k in METRICS])
    subjects = sorted(per[models[0]])
    subj_mean = {m: np.array([np.mean(per[m][s], axis=0) for s in subjects]) for m in models}  # (n_subj, 3)
    with open(TEST / "per_subject.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject", "site"] + [f"{m}_{k}" for m in models for k in METRICS])
        for i, s in enumerate(subjects):
            w.writerow([s, site[s]] + [round(float(subj_mean[m][i, j]), 5) for m in models for j in range(3)])

    lines = ["# Évaluation sur le split test", "",
             f"{len(subjects)} sujets jamais vus, {len(index)} coupes axiales 256×256, métriques dans le masque de la tête, "
             "images dans [0, 1]. Moyenne ± écart-type **entre sujets** (chaque sujet = moyenne de ses coupes).", "",
             "## Exp. 1–2 : comparaison globale", "",
             "| Modèle | Checkpoint | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | PSNR par coupe (min / médiane / max) |",
             "|---|---|---|---|---|---|"]
    for m in models:
        sl = np.array([float(r["psnr"]) for r in rows if r["model"] == m])
        lines.append(f"| {LABELS[m]} | {timing[m]['checkpoint']}, époque {timing[m]['epoch']} | "
                     + " | ".join(mean_std(subj_mean[m][:, j]) for j in range(3))
                     + f" | {sl.min():.1f} / {np.median(sl):.1f} / {sl.max():.1f} |")

    # ---- tests appariés ----
    pairs = [(a, b) for a, b in (("unet", "pix2pix"), ("pix2pix", "pix2pix_gan_only"), ("pix2pix", "cyclegan"), ("unet", "cyclegan")) if a in models and b in models]
    lines += ["", f"### Tests de Wilcoxon signés, appariés par sujet (n = {len(subjects)}, Bonferroni × {len(pairs) * 3})", "",
              "| Comparaison | Métrique | Différence médiane (A − B) | Sujets où A est meilleur | p corrigée |", "|---|---|---|---|---|"]
    tests = []
    for a, b in pairs:
        for j, k in enumerate(METRICS):
            d = subj_mean[a][:, j] - subj_mean[b][:, j]
            p = min(1.0, float(wilcoxon(subj_mean[a][:, j], subj_mean[b][:, j]).pvalue) * len(pairs) * 3)
            better = int(np.sum(d < 0 if k == "mae" else d > 0))
            tests.append({"a": a, "b": b, "metric": k, "median_diff": float(np.median(d)), "a_better": better, "p_bonf": p})
            lines.append(f"| {LABELS[a]} vs {LABELS[b]} | {k.upper()} | {np.median(d):+.4f} | {better}/{len(subjects)} | "
                         f"{'< 1e-10' if p < 1e-10 else f'{p:.2e}'} |")

    # ---- Exp. 3 : par site ----
    sites = sorted(set(site.values()))
    lines += ["", "## Exp. 3 : par site d'acquisition (PSNR dB / SSIM, moyenne des sujets)", "",
              "| Site | Sujets | " + " | ".join(LABELS[m] for m in models) + " |", "|---|---|" + "---|" * len(models)]
    for st in sites:
        sel = np.array([site[s] == st for s in subjects])
        lines.append(f"| {st} | {sel.sum()} | " + " | ".join(
            f"{subj_mean[m][sel, 0].mean():.2f} / {subj_mean[m][sel, 1].mean():.3f}" for m in models) + " |")

    # ---- ablation : rôle de chaque perte ----
    abl = [(m, f) for m, f in (("unet", "L1 seule"), ("pix2pix_gan_only", "GAN seul (λ_L1 = 0)"), ("pix2pix", "L1 + GAN (λ_L1 = 100)"))
           if m in models]
    if len(abl) == 3:
        lines += ["", "## Ablation : rôle de chaque perte (même générateur U-Net 54 M)", "",
                  "| Perte | Modèle | PSNR (dB) | SSIM | MAE |", "|---|---|---|---|---|"]
        for m, f in abl:
            lines.append(f"| {f} | {LABELS[m]} | " + " | ".join(mean_std(subj_mean[m][:, j]) for j in range(3)) + " |")
        lines += ["", "U-Net (L1 seule) est entraîné sans dropout ; GAN seul et L1 + GAN partagent la configuration v2 "
                  "(LSGAN, lr de D × 0,5, label 0,9). GAN seul : 50 époques au lieu de 100."]

    # ---- Exp. 5 : coût ----
    summ = {m: json.loads((RES / d / "summary.json").read_text(encoding="utf-8"))
            for m, d in (("unet", "unet"), ("pix2pix", "pix2pix_v2"), ("pix2pix_gan_only", "pix2pix_gan_only"), ("cyclegan", "cyclegan")) if (RES / d / "summary.json").exists()}
    lines += ["", "## Exp. 5 : coût de calcul", "",
              "| Modèle | Paramètres (inférence) | Entraînement (T4, AMP) | Inférence CPU, 1 coupe | Inférence CPU, par lots |",
              "|---|---|---|---|---|"]
    for m in models:
        s = summ.get(m, {})
        p = s.get("params", {}).get("generator", 0) / 1e6
        tr = f"{s.get('mean_epoch_seconds', 0):.0f} s/époque × {s.get('epochs_done', '?')} = {s.get('mean_epoch_seconds', 0) * s.get('epochs_done', 0) / 3600:.1f} h"
        lines.append(f"| {LABELS[m]} | {p:.1f} M | {tr} | {timing[m]['single_slice_seconds'] * 1000:.0f} ms | "
                     f"{timing[m]['batch_seconds_per_slice'] * 1000:.0f} ms ({timing[m]['threads']} threads) |")

    # ---- Exp. 4 : position de la coupe ----
    pos = {}
    by_subj = defaultdict(list)
    for r in index:
        by_subj[r["subject"]].append(int(r["slice"]))
    for s, ks in by_subj.items():
        ks = sorted(ks)
        for rank, k in enumerate(ks):
            pos[(s, k)] = rank / max(1, len(ks) - 1)  # 0 = coupe la plus basse, 1 = la plus haute
    bins = np.linspace(0, 1, 6)
    lines += ["", "## Exp. 4 : PSNR selon la position de la coupe (0 = bas de la bande, 1 = haut, près du vertex)", "",
              "| Position | " + " | ".join(LABELS[m] for m in models) + " |", "|---|" + "---|" * len(models)]
    nb = len(bins) - 1
    for b, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        cells = []
        for m in models:
            v = [float(r["psnr"]) for r in rows
                 if r["model"] == m and min(int(pos[(r["subject"], int(r["slice"]))] * nb), nb - 1) == b]
            cells.append(f"{np.mean(v):.2f}")
        lines.append(f"| {lo:.1f}–{hi:.1f} | " + " | ".join(cells) + " |")

    # ---- CycleGAN : décalage géométrique ----
    shift = None
    if "cyclegan" in models and not args.no_shift:
        print("estimation du décalage de CycleGAN sur la validation...", flush=True)
        shift, scores = estimate_cyclegan_shift()
        _, t2, _ = load_split(ROOT / "data/processed", "test")
        pred = np.load(TEST / "preds_cyclegan.npy")
        shifted = defaultdict(list)
        for i, r in enumerate(index):
            real = to01(t2[i])
            m_ = compute_metrics(real, np.roll(to01(pred[i]), shift, 0), brain_mask(real))
            shifted[r["subject"]].append([m_[k] for k in METRICS])
        sh = np.array([np.mean(shifted[s], axis=0) for s in subjects])
        lines += ["", "## CycleGAN : effet du décalage géométrique", "",
                  f"Décalage vertical estimé sur 120 coupes de **validation** : {shift:+d} px "
                  f"(PSNR val : {scores[0]:.2f} dB sans décalage → {scores[shift]:.2f} dB). Appliqué tel quel au test :", "",
                  "| CycleGAN | PSNR (dB) | SSIM | MAE |", "|---|---|---|---|",
                  "| tel quel | " + " | ".join(mean_std(subj_mean["cyclegan"][:, j]) for j in range(3)) + " |",
                  f"| décalé de {shift:+d} px | " + " | ".join(mean_std(sh[:, j]) for j in range(3)) + " |", "",
                  "Le décalage n'explique qu'une partie de l'écart : le contraste tissu par tissu n'est pas appris non plus."]

    (TEST / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ---- tableau de la landing page ----
    write = {"available": True, "split": "test", "n_slices": len(index),
             "note": "Moyennes par sujet, métriques dans le masque de la tête, images dans [0, 1].",
             "models": [{"model": m, "label": LABELS[m], "checkpoint": timing[m]["checkpoint"], "epoch": timing[m]["epoch"],
                         **{k: round(float(subj_mean[m][:, j].mean()), 4) for j, k in enumerate(METRICS)},
                         **{f"{k}_std": round(float(subj_mean[m][:, j].std(ddof=1)), 4) for j, k in enumerate(METRICS)},
                         "n_subjects": len(subjects)} for m in models],
             "tests": tests, "cyclegan_shift_px": shift}
    (RES / "summary.json").write_text(json.dumps(write, indent=2, ensure_ascii=False), encoding="utf-8")

    # ================= figures =================
    # 1) distribution par sujet
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for j, (k, ax) in enumerate(zip(METRICS, axes)):
        data = [subj_mean[m][:, j] for m in models]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
        for patch, m in zip(bp["boxes"], models):
            patch.set_facecolor(COLORS[m]), patch.set_alpha(0.55)
        for i, (d, m) in enumerate(zip(data, models)):
            ax.scatter(np.random.default_rng(0).normal(i + 1, 0.06, len(d)), d, s=7, color=COLORS[m], alpha=0.8, zorder=3)
        ax.set_xticks(range(1, len(models) + 1), [LABELS[m].split(" (")[0] for m in models])
        ax.set_title(f"{k.upper()} {'(dB) ↑' if k == 'psnr' else '↑' if k == 'ssim' else '↓'}")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Test : un point = un sujet (n = {len(subjects)})")
    fig.tight_layout()
    fig.savefig(FIG / "test_boxplots.png", dpi=130)
    plt.close(fig)

    # 2) exemples : sujets au 10e, 50e et 90e centile de PSNR (modèle principal), coupe médiane du sujet
    t1, t2, _ = load_split(ROOT / "data/processed", "test")
    preds = {m: np.load(TEST / f"preds_{m}.npy", mmap_mode="r") for m in models}
    ref = "pix2pix" if "pix2pix" in models else models[0]
    order = np.argsort(subj_mean[ref][:, 0])
    picks = {"pire sujet": order[0], "10e centile": order[int(0.1 * len(order))],
             "médiane": order[len(order) // 2], "90e centile": order[int(0.9 * len(order))]}
    def slice_rows(s):
        return [i for i, r in enumerate(index) if r["subject"] == s]
    ncol = 2 + 2 * len(models)
    fig, axes = plt.subplots(len(picks), ncol, figsize=(1.75 * ncol, 1.95 * len(picks)))
    for row, (name, si) in enumerate(picks.items()):
        s = subjects[si]
        ii = slice_rows(s)
        i = ii[len(ii) // 2]
        real = to01(t2[i])
        ims = [(to01(t1[i]), "T1"), (real, "T2 réelle")] + [(to01(preds[m][i]), LABELS[m].split(" (")[0]) for m in models]
        ims += [(np.abs(real - to01(preds[m][i])), f"|err| {LABELS[m].split(' (')[0]}") for m in models]
        for c, (img, title) in enumerate(ims):
            ax = axes[row, c]
            err = title.startswith("|err|")
            ax.imshow(img, cmap="inferno" if err else "gray", vmin=0, vmax=0.3 if err else 1)
            ax.set_xticks([]), ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=8)
        axes[row, 0].set_ylabel(f"{name}\n{s} ({site[s]})\ncoupe {index[i]['slice']}", fontsize=7)
    fig.suptitle(f"Test : sujets classés par PSNR de {LABELS[ref].split(' (')[0]} (coupe centrale de chaque sujet)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "test_examples.png", dpi=120)
    plt.close(fig)

    # 3) pires coupes de chaque modèle (Exp. 4)
    fig, axes = plt.subplots(len(models), 4 * 3, figsize=(20, 1.9 * len(models)))
    for row, m in enumerate(models):
        mrows = [(float(r["psnr"]), k) for k, r in enumerate(r_ for r_ in rows if r_["model"] == m)]
        worst = [k for _, k in sorted(mrows)[:3]]
        for w, i in enumerate(worst):
            real = to01(t2[i])
            fake = to01(preds[m][i])
            for c, (img, title, cmap, vmax) in enumerate([(to01(t1[i]), "T1", "gray", 1), (real, "T2 réelle", "gray", 1),
                                                          (fake, "générée", "gray", 1), (np.abs(real - fake), "|erreur|", "inferno", 0.3)]):
                ax = axes[row, 4 * w + c]
                ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax)
                ax.set_xticks([]), ax.set_yticks([])
                ax.set_title(f"{title}" + (f"\n{index[i]['subject']} c.{index[i]['slice']} {mrows[i][0]:.1f} dB" if c == 0 else ""), fontsize=7)
        axes[row, 0].set_ylabel(LABELS[m].split(" (")[0], fontsize=9)
    fig.suptitle("Exp. 4 : les 3 pires coupes de test de chaque modèle (PSNR le plus bas)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "test_worst_cases.png", dpi=110)
    plt.close(fig)

    # 4) courbes d'entraînement
    runs = [("unet", "U-Net"), ("pix2pix", "Pix2Pix v1"), ("pix2pix_v2", "Pix2Pix v2"), ("pix2pix_gan_only", "GAN seul"), ("cyclegan", "CycleGAN")]
    hist = {d: read_csv(RES / d / "history.csv") for d, _ in runs if (RES / d / "history.csv").exists()}
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for d, lab in runs:
        if d in hist:
            axes[0].plot([int(r["epoch"]) for r in hist[d]], [float(r["val_psnr"]) for r in hist[d]], label=lab)
    axes[0].set(title="PSNR de validation", xlabel="époque", ylabel="dB")
    axes[0].legend(fontsize=8), axes[0].grid(alpha=0.3)
    for d, lab, ls in (("pix2pix", "v1", "-"), ("pix2pix_v2", "v2", "--")):
        if d in hist:
            e = [int(r["epoch"]) for r in hist[d]]
            axes[1].plot(e, [float(r["train_D_real"]) for r in hist[d]], ls, color="#C44E52", label=f"D(réelle) {lab}")
            axes[1].plot(e, [float(r["train_D_fake"]) for r in hist[d]], ls, color="#4C72B0", label=f"D(générée) {lab}")
    axes[1].set(title="Pix2Pix : scores du discriminateur", xlabel="époque")
    axes[1].legend(fontsize=7), axes[1].grid(alpha=0.3)
    for d, lab in runs[:3]:
        if d in hist:
            axes[2].plot([int(r["epoch"]) for r in hist[d]], [float(r["train_loss_G_l1"]) for r in hist[d]], label=lab)
    axes[2].set(title="Perte L1 d'entraînement du générateur", xlabel="époque")
    axes[2].legend(fontsize=8), axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png", dpi=130)
    plt.close(fig)
    print("figures →", FIG, flush=True)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    main()
