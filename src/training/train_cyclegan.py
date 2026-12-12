"""Entraînement CycleGAN T1 <-> T2 sur des coupes NON appariées.

A = T1, B = T2.
  G_AB : T1 -> T2   (le générateur évalué et exporté pour le studio)
  G_BA : T2 -> T1
  D_A  : T1 réelle ou générée ?    D_B : T2 réelle ou générée ?

Perte des générateurs = LSGAN(D_B(G_AB(a))) + LSGAN(D_A(G_BA(b)))
                      + λ_cycle · (|G_BA(G_AB(a)) - a| + |G_AB(G_BA(b)) - b|)
                      + λ_id · λ_cycle · (|G_AB(b) - b| + |G_BA(a) - a|)

Exemples :
  python -m src.training.train_cyclegan --config configs/cyclegan.yaml --limit-subjects 2 --epochs 1 --max-steps 5
  python -m src.training.train_cyclegan --config configs/cyclegan.yaml --time-limit 11.5 [--resume]

Mêmes options et mêmes sorties que train_paired (last.pt, cyclegan.pt, history.csv, samples/, summary.json).
"""
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data.dataset import PairedSlices, UnpairedSlices
from src.models.cyclegan import ResnetGenerator, cyclegan_discriminator
from src.training.common import (History, count_params, export_generator, init_weights, linear_decay,
                                 load_config, resolve, save_samples, set_seed, validate, write_json)


class ImagePool:
    """Historique d'images générées : D voit un mélange d'anciennes et de nouvelles (stabilise l'entraînement)."""

    def __init__(self, size: int):
        self.size, self.images = size, []

    def query(self, batch: torch.Tensor) -> torch.Tensor:
        if self.size == 0:
            return batch
        out = []
        for img in batch.detach():
            img = img[None]
            if len(self.images) < self.size:
                self.images.append(img)
                out.append(img)
            elif random.random() < 0.5:
                k = random.randrange(self.size)
                out.append(self.images[k].clone())
                self.images[k] = img
            else:
                out.append(img)
        return torch.cat(out)


def main(args):
    cfg = load_config(resolve(args.config), {
        "train.epochs": args.epochs, "data.batch_size": args.batch_size, "data.num_workers": args.workers,
        "data.processed_dir": args.data, "output_dir": args.out, "val.max_slices": args.val_slices,
    })
    name = cfg.get("name", "cyclegan")
    out = resolve(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    set_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = device.type == "cuda"
    tr, dc, m = cfg["train"], cfg["data"], cfg["model"]

    # ---- données : T1 et T2 tirées indépendamment pour l'entraînement, paires pour la validation ----
    root = resolve(dc["processed_dir"])
    train_set = UnpairedSlices(root, "train", flip=dc.get("flip", True), limit_subjects=args.limit_subjects)
    val_full = PairedSlices(root, "val", flip=False, limit_subjects=args.limit_subjects)
    n_val = min(len(val_full), cfg.get("val", {}).get("max_slices") or len(val_full))
    val_set = Subset(val_full, np.linspace(0, len(val_full) - 1, n_val).round().astype(int).tolist())
    nw = dc.get("num_workers", 2)
    loader_kw = dict(num_workers=nw, pin_memory=device.type == "cuda", persistent_workers=nw > 0)
    train_loader = DataLoader(train_set, batch_size=dc["batch_size"], shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_set, batch_size=8, shuffle=False, **loader_kw)
    n_steps = min(len(train_loader), args.max_steps or len(train_loader))
    print(f"{name} | {device} | train {len(train_set)} coupes (non appariées), val {n_val} coupes (paires) "
          f"| batch {dc['batch_size']} | {n_steps} itérations/époque", flush=True)

    # ---- modèles ----
    f, nb = m.get("base_filters", 64), m.get("n_blocks", 9)
    G_AB = init_weights(ResnetGenerator(base_filters=f, n_blocks=nb)).to(device)
    G_BA = init_weights(ResnetGenerator(base_filters=f, n_blocks=nb)).to(device)
    D_A = init_weights(cyclegan_discriminator(1, f)).to(device)
    D_B = init_weights(cyclegan_discriminator(1, f)).to(device)
    betas = tuple(tr["betas"])
    opt_G = torch.optim.Adam(list(G_AB.parameters()) + list(G_BA.parameters()), lr=tr["lr"], betas=betas)
    opt_D = torch.optim.Adam(list(D_A.parameters()) + list(D_B.parameters()), lr=tr["lr"], betas=betas)
    decay = linear_decay(tr["epochs"], tr.get("decay_epoch", tr["epochs"]))
    sched_G = torch.optim.lr_scheduler.LambdaLR(opt_G, decay)
    sched_D = torch.optim.lr_scheduler.LambdaLR(opt_D, decay)
    mse, l1 = nn.MSELoss(), nn.L1Loss()
    lam_cyc = float(tr.get("lambda_cycle", 10.0))
    lam_id = float(tr.get("lambda_identity", 0.5)) * lam_cyc
    pool_A, pool_B = ImagePool(tr.get("pool_size", 50)), ImagePool(tr.get("pool_size", 50))
    use_amp = bool(tr.get("amp", True)) and device.type == "cuda"
    scaler_G = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_D = torch.amp.GradScaler("cuda", enabled=use_amp)
    params = {"generator": count_params(G_AB), "generators_total": count_params(G_AB) + count_params(G_BA),
              "discriminators_total": count_params(D_A) + count_params(D_B)}
    print(f"paramètres : G_AB {params['generator'] / 1e6:.1f} M (×2), D {params['discriminators_total'] / 2e6:.1f} M (×2) "
          f"| AMP {use_amp}", flush=True)

    nets = {"G_AB": G_AB, "G_BA": G_BA, "D_A": D_A, "D_B": D_B}
    states = {"opt_G": opt_G, "opt_D": opt_D, "sched_G": sched_G, "sched_D": sched_D,
              "scaler_G": scaler_G, "scaler_D": scaler_D}

    # ---- reprise ----
    start_epoch, best, best_epoch, epoch_times = 1, -float("inf"), 0, []
    last_path = out / "last.pt"
    if args.resume and last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=False)
        for k, obj in {**nets, **states}.items():
            obj.load_state_dict(st[k])
        start_epoch, best, best_epoch, epoch_times = st["epoch"] + 1, st["best"], st["best_epoch"], st["epoch_times"]
        print(f"reprise à l'époque {start_epoch} (meilleur PSNR {best:.2f} dB à l'époque {best_epoch})", flush=True)

    def set_grad(nets_, flag):
        for n in nets_:
            for p in n.parameters():
                p.requires_grad_(flag)

    history = History(out)
    t_session = time.time()
    log_every = int(tr.get("log_every", 500))
    for epoch in range(start_epoch, tr["epochs"] + 1):
        t0 = time.time()
        G_AB.train(), G_BA.train()
        sums, steps = {}, 0
        for step, batch in enumerate(train_loader):
            if step >= n_steps:
                break
            a = batch["t1"].to(device, non_blocking=True)
            b = batch["t2"].to(device, non_blocking=True)

            # 1) générateurs (D gelés)
            set_grad([D_A, D_B], False)
            with torch.autocast(device.type, enabled=use_amp):
                fake_b, fake_a = G_AB(a), G_BA(b)
                rec_a, rec_b = G_BA(fake_b), G_AB(fake_a)
                pred_fb, pred_fa = D_B(fake_b).float(), D_A(fake_a).float()
                gan_ab = mse(pred_fb, torch.ones_like(pred_fb))
                gan_ba = mse(pred_fa, torch.ones_like(pred_fa))
                cyc = l1(rec_a.float(), a) + l1(rec_b.float(), b)
                idt = (l1(G_AB(b).float(), b) + l1(G_BA(a).float(), a)) if lam_id > 0 else torch.zeros((), device=device)
                loss_G = gan_ab + gan_ba + lam_cyc * cyc + lam_id * idt
            opt_G.zero_grad(set_to_none=True)
            scaler_G.scale(loss_G).backward()
            scaler_G.step(opt_G)
            scaler_G.update()

            # 2) discriminateurs : réelles contre générées (tirées de l'historique)
            set_grad([D_A, D_B], True)
            with torch.autocast(device.type, enabled=use_amp):
                pa_real, pa_fake = D_A(a).float(), D_A(pool_A.query(fake_a)).float()
                pb_real, pb_fake = D_B(b).float(), D_B(pool_B.query(fake_b)).float()
                loss_DA = 0.5 * (mse(pa_real, torch.ones_like(pa_real)) + mse(pa_fake, torch.zeros_like(pa_fake)))
                loss_DB = 0.5 * (mse(pb_real, torch.ones_like(pb_real)) + mse(pb_fake, torch.zeros_like(pb_fake)))
            opt_D.zero_grad(set_to_none=True)
            scaler_D.scale(loss_DA + loss_DB).backward()
            scaler_D.step(opt_D)
            scaler_D.update()

            losses = {"loss_G_gan_AB": gan_ab.item(), "loss_G_gan_BA": gan_ba.item(), "loss_cycle": cyc.item(),
                      "loss_identity": idt.item(), "loss_D_A": loss_DA.item(), "loss_D_B": loss_DB.item(),
                      "D_B_real": pb_real.mean().item(), "D_B_fake": pb_fake.mean().item()}
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v
            steps += 1
            if log_every and steps % log_every == 0:
                el = time.time() - t0
                print(f"  époque {epoch} : {steps}/{n_steps} it. | cycle {sums['loss_cycle'] / steps:.4f} "
                      f"| D_B réel {sums['D_B_real'] / steps:.2f} / généré {sums['D_B_fake'] / steps:.2f} "
                      f"| reste ~{el / steps * (n_steps - steps) / 60:.0f} min", flush=True)

        lr = opt_G.param_groups[0]["lr"]
        sched_G.step()
        sched_D.step()
        train_time = time.time() - t0
        metrics, example = validate(G_AB, val_loader, device)  # T1 -> T2 sur les paires de validation
        epoch_times.append(train_time)
        row = {"epoch": epoch, **{f"train_{k}": round(v / max(steps, 1), 5) for k, v in sums.items()},
               "val_psnr": round(metrics["psnr"], 3), "val_ssim": round(metrics["ssim"], 4),
               "val_mae": round(metrics["mae"], 4), "lr": lr, "train_seconds": round(train_time, 1)}
        history.log(row)
        save_samples(out / "samples" / f"epoch_{epoch:03d}.png", example,
                     f"{name} | époque {epoch} | val PSNR {metrics['psnr']:.2f} dB, SSIM {metrics['ssim']:.3f}")

        if metrics["psnr"] > best:
            best, best_epoch = metrics["psnr"], epoch
            export_generator(out / f"{name}.pt", G_AB, epoch, {k: metrics[k] for k in ("psnr", "ssim", "mae")}, cfg)
        torch.save({**{k: o.state_dict() for k, o in {**nets, **states}.items()},
                    "epoch": epoch, "best": best, "best_epoch": best_epoch, "epoch_times": epoch_times, "config": cfg},
                   last_path)
        write_json(out / "summary.json", {
            "name": name, "type": "cyclegan", "epochs_done": epoch, "epochs_planned": tr["epochs"],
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
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    from src.training.train_paired import parse_args

    main(parse_args())
