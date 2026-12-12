"""Entraînement apparié T1 → T2 : U-Net (L1 seule) et Pix2Pix (L1 + adversariale, PatchGAN).
Avec une config de type cyclegan, délègue à train_cyclegan (entraînement non apparié).

Exemples :
  # essai local rapide (CPU) : 2 sujets, 3 époques de 5 itérations
  python -m src.training.train_paired --config configs/unet.yaml --limit-subjects 2 --epochs 3 --max-steps 5

  # entraînement complet (Kaggle, GPU)
  python -m src.training.train_paired --config configs/pix2pix.yaml --time-limit 11.5

  # reprise après une coupure de session (relit <out>/last.pt)
  python -m src.training.train_paired --config configs/pix2pix.yaml --resume

Sorties dans output_dir (configs/*.yaml) :
  last.pt          état complet (générateur, discriminateur, optimiseurs) pour reprendre
  <nom>.pt         meilleur générateur (PSNR de validation) au format du studio → à copier dans checkpoints/
  history.csv      pertes et métriques par époque ; tb/ pour TensorBoard
  samples/         T1 | T2 réelle | T2 générée | erreur, à chaque époque
  summary.json     meilleure époque, métriques, nombre de paramètres, temps par époque
"""
import argparse
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data.dataset import PairedSlices
from src.models.pix2pix import PatchGANDiscriminator
from src.models.unet import UNetGenerator
from src.training.common import (History, count_params, export_generator, init_weights, linear_decay,
                                 load_config, resolve, save_samples, set_seed, validate, write_json)


def parse_args():
    ap = argparse.ArgumentParser(description="Entraînement U-Net / Pix2Pix (T1 → T2)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--lambda-l1", type=float, help="Pix2Pix : poids de la L1 (0 = GAN seul, pour l'ablation)")
    ap.add_argument("--data", help="dossier des .npz (défaut : data.processed_dir de la config)")
    ap.add_argument("--out", help="dossier de sortie (défaut : output_dir de la config)")
    ap.add_argument("--limit-subjects", type=int, help="n'utiliser que N sujets par split (essai)")
    ap.add_argument("--max-steps", type=int, help="itérations max par époque (essai)")
    ap.add_argument("--val-slices", type=int, help="nombre de coupes de validation évaluées par époque")
    ap.add_argument("--time-limit", type=float, help="heures : s'arrête proprement avant cette durée (sessions Kaggle de 12 h)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def gan_criterion(mode: str):
    return nn.BCEWithLogitsLoss() if mode == "vanilla" else nn.MSELoss()


def main():
    for stream in (sys.stdout, sys.stderr):  # console Windows (cp1252) : accents et flèches sans plantage
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    cfg = load_config(resolve(args.config), {
        "train.epochs": args.epochs, "data.batch_size": args.batch_size, "data.num_workers": args.workers,
        "train.lambda_l1": args.lambda_l1, "data.processed_dir": args.data, "output_dir": args.out,
        "val.max_slices": args.val_slices,
    })
    kind = cfg["model"]["type"]
    if kind == "cyclegan":  # même ligne de commande pour les 3 modèles (le notebook Kaggle n'a pas à changer)
        from src.training.train_cyclegan import main as train_cyclegan

        return train_cyclegan(args)
    assert kind in ("unet", "pix2pix"), kind
    name = cfg.get("name", kind)
    out = resolve(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    set_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = device.type == "cuda"
    tr, dc = cfg["train"], cfg["data"]

    # ---- données (split par sujet déjà fait : data/processed/{train,val}) ----
    root = resolve(dc["processed_dir"])
    train_set = PairedSlices(root, "train", flip=dc.get("flip", True), limit_subjects=args.limit_subjects)
    val_full = PairedSlices(root, "val", flip=False, limit_subjects=args.limit_subjects)
    n_val = min(len(val_full), cfg.get("val", {}).get("max_slices") or len(val_full))
    val_idx = np.linspace(0, len(val_full) - 1, n_val).round().astype(int)  # couvre tous les sujets de val
    val_set = Subset(val_full, val_idx.tolist())
    nw = dc.get("num_workers", 2)
    loader_kw = dict(num_workers=nw, pin_memory=device.type == "cuda", persistent_workers=nw > 0)
    train_loader = DataLoader(train_set, batch_size=dc["batch_size"], shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_set, batch_size=dc["batch_size"], shuffle=False, **loader_kw)
    print(f"{name} | {device} | train {len(train_set)} coupes, val {n_val} coupes | batch {dc['batch_size']}", flush=True)

    # ---- modèles ----
    m = cfg["model"]
    G = init_weights(UNetGenerator(base_filters=m.get("base_filters", 64), dropout=m.get("dropout", 0.0))).to(device)
    opt_G = torch.optim.Adam(G.parameters(), lr=tr["lr"], betas=tuple(tr["betas"]))
    sched_G = torch.optim.lr_scheduler.LambdaLR(opt_G, linear_decay(tr["epochs"], tr.get("decay_epoch", tr["epochs"])))
    D = opt_D = sched_D = None
    if kind == "pix2pix":
        D = init_weights(PatchGANDiscriminator(in_channels=2, base_filters=m.get("base_filters", 64))).to(device)
        # v2 : D apprend plus lentement que G (lr_d_factor < 1) pour éviter qu'il domine
        opt_D = torch.optim.Adam(D.parameters(), lr=tr["lr"] * float(tr.get("lr_d_factor", 1.0)), betas=tuple(tr["betas"]))
        sched_D = torch.optim.lr_scheduler.LambdaLR(opt_D, linear_decay(tr["epochs"], tr.get("decay_epoch", tr["epochs"])))
        gan_mode = tr.get("gan_mode", "vanilla")
        crit_gan = gan_criterion(gan_mode)
        real_label = float(tr.get("real_label", 1.0))  # < 1 : label smoothing unilatéral (cibles de D seulement)
    l1 = nn.L1Loss()
    lambda_l1 = float(tr.get("lambda_l1", 100.0))
    use_amp = bool(tr.get("amp", True)) and device.type == "cuda"
    scaler_G = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_D = torch.amp.GradScaler("cuda", enabled=use_amp)
    params = {"generator": count_params(G), "discriminator": count_params(D) if D else 0}
    print(f"paramètres : G {params['generator'] / 1e6:.1f} M, D {params['discriminator'] / 1e6:.1f} M | AMP {use_amp}", flush=True)

    # ---- reprise ----
    start_epoch, best, best_epoch, epoch_times = 1, -float("inf"), 0, []
    last_path = out / "last.pt"
    if args.resume and last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=False)
        G.load_state_dict(st["G"]), opt_G.load_state_dict(st["opt_G"]), sched_G.load_state_dict(st["sched_G"])
        scaler_G.load_state_dict(st["scaler_G"])
        if D is not None:
            D.load_state_dict(st["D"]), opt_D.load_state_dict(st["opt_D"]), sched_D.load_state_dict(st["sched_D"])
            scaler_D.load_state_dict(st["scaler_D"])
        start_epoch, best, best_epoch, epoch_times = st["epoch"] + 1, st["best"], st["best_epoch"], st["epoch_times"]
        print(f"reprise à l'époque {start_epoch} (meilleur PSNR {best:.2f} dB à l'époque {best_epoch})", flush=True)

    history = History(out)
    t_session = time.time()
    for epoch in range(start_epoch, tr["epochs"] + 1):
        t0 = time.time()
        G.train()
        sums, steps = {}, 0
        for step, batch in enumerate(train_loader):
            if args.max_steps and step >= args.max_steps:
                break
            t1 = batch["t1"].to(device, non_blocking=True)
            t2 = batch["t2"].to(device, non_blocking=True)
            losses = {}
            with torch.autocast(device.type, enabled=use_amp):
                fake = G(t1)

            if kind == "pix2pix":
                # 1) discriminateur : paires réelles (T1, T2) contre paires générées (T1, G(T1))
                for p in D.parameters():
                    p.requires_grad_(True)
                with torch.autocast(device.type, enabled=use_amp):
                    pred_real = D(torch.cat([t1, t2], 1))
                    pred_fake = D(torch.cat([t1, fake.detach()], 1))
                    pred_real, pred_fake = pred_real.float(), pred_fake.float()
                    loss_D = 0.5 * (crit_gan(pred_real, torch.full_like(pred_real, real_label))
                                    + crit_gan(pred_fake, torch.zeros_like(pred_fake)))
                opt_D.zero_grad(set_to_none=True)
                scaler_D.scale(loss_D).backward()
                scaler_D.step(opt_D)
                scaler_D.update()
                losses["loss_D"] = loss_D.item()
                # score moyen de D : probabilité (vanilla) ou sortie brute (lsgan), 1 = « réel », 0 = « généré »
                score = torch.sigmoid if gan_mode == "vanilla" else (lambda x: x)
                losses["D_real"] = score(pred_real).mean().item()
                losses["D_fake"] = score(pred_fake).mean().item()

                # 2) générateur : tromper D + rester proche de la vraie T2 (L1)
                for p in D.parameters():
                    p.requires_grad_(False)
                with torch.autocast(device.type, enabled=use_amp):
                    pred = D(torch.cat([t1, fake], 1)).float()
                    loss_gan = crit_gan(pred, torch.ones_like(pred))
                    loss_l1 = l1(fake.float(), t2)
                    loss_G = loss_gan + lambda_l1 * loss_l1
                losses["loss_G_gan"], losses["loss_G_l1"] = loss_gan.item(), loss_l1.item()
            else:
                with torch.autocast(device.type, enabled=use_amp):
                    loss_G = l1(fake.float(), t2)
                losses["loss_G_l1"] = loss_G.item()

            opt_G.zero_grad(set_to_none=True)
            scaler_G.scale(loss_G).backward()
            scaler_G.step(opt_G)
            scaler_G.update()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v
            steps += 1

        lr = opt_G.param_groups[0]["lr"]
        sched_G.step()
        if sched_D:
            sched_D.step()
        train_time = time.time() - t0
        metrics, example = validate(G, val_loader, device)
        epoch_times.append(train_time)
        row = {"epoch": epoch, **{f"train_{k}": round(v / max(steps, 1), 5) for k, v in sums.items()},
               "val_psnr": round(metrics["psnr"], 3), "val_ssim": round(metrics["ssim"], 4),
               "val_mae": round(metrics["mae"], 4), "lr": lr, "train_seconds": round(train_time, 1)}
        history.log(row)
        save_samples(out / "samples" / f"epoch_{epoch:03d}.png", example,
                     f"{name} | époque {epoch} | val PSNR {metrics['psnr']:.2f} dB, SSIM {metrics['ssim']:.3f}")

        if metrics["psnr"] > best:
            best, best_epoch = metrics["psnr"], epoch
            export_generator(out / f"{name}.pt", G, epoch, {k: metrics[k] for k in ("psnr", "ssim", "mae")}, cfg)
        torch.save({"G": G.state_dict(), "opt_G": opt_G.state_dict(), "sched_G": sched_G.state_dict(),
                    "scaler_G": scaler_G.state_dict(),
                    **({"D": D.state_dict(), "opt_D": opt_D.state_dict(), "sched_D": sched_D.state_dict(),
                        "scaler_D": scaler_D.state_dict()} if D is not None else {}),
                    "epoch": epoch, "best": best, "best_epoch": best_epoch, "epoch_times": epoch_times, "config": cfg},
                   last_path)
        write_json(out / "summary.json", {
            "name": name, "type": kind, "epochs_done": epoch, "epochs_planned": tr["epochs"],
            "best_epoch": best_epoch, "best_val_psnr": round(best, 3), "last_val": {k: round(v, 4) for k, v in metrics.items()},
            "params": params, "mean_epoch_seconds": round(float(np.mean(epoch_times)), 1),
            "device": str(device), "amp": use_amp, "train_slices": len(train_set), "val_slices": n_val,
        })
        print(f"[{name}] époque {epoch}/{tr['epochs']} | " + " ".join(f"{k}={v}" for k, v in row.items() if k != "epoch")
              + (" | meilleur" if best_epoch == epoch else ""), flush=True)

        if args.time_limit:
            elapsed = time.time() - t_session
            per_epoch = elapsed / (epoch - start_epoch + 1)
            if elapsed + 1.2 * per_epoch > args.time_limit * 3600:
                print(f"limite de temps proche : arrêt après l'époque {epoch}, relancer avec --resume", flush=True)
                break
    print(f"terminé : meilleur PSNR val {best:.2f} dB (époque {best_epoch}) → {out / f'{name}.pt'}", flush=True)


if __name__ == "__main__":
    main()
