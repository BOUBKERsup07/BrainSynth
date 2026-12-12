<!-- Généré par scripts/analyze_test.py (copie de experiments/results/test/report.md). Figures : reports/figures/ -->
# Évaluation sur le split test

87 sujets jamais vus, 2703 coupes axiales 256×256, métriques dans le masque de la tête, images dans [0, 1]. Moyenne ± écart-type **entre sujets** (chaque sujet = moyenne de ses coupes).

## Exp. 1–2 : comparaison globale

| Modèle | Checkpoint | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | PSNR par coupe (min / médiane / max) |
|---|---|---|---|---|---|
| U-Net (L1) | unet, époque 34 | 20.988 ± 1.476 | 0.791 ± 0.064 | 0.063 ± 0.012 | 11.7 / 21.3 / 26.7 |
| Pix2Pix v2 (L1 + GAN) | pix2pix_v2, époque 35 | 20.452 ± 1.282 | 0.774 ± 0.060 | 0.066 ± 0.011 | 11.7 / 20.7 / 25.5 |
| GAN seul (sans L1) | pix2pix_gan_only, époque 36 | 16.057 ± 1.160 | 0.593 ± 0.093 | 0.111 ± 0.018 | 8.7 / 16.4 / 20.2 |
| CycleGAN (non apparié) | cyclegan, époque 16 | 13.550 ± 0.847 | 0.323 ± 0.060 | 0.147 ± 0.015 | 6.8 / 13.6 / 21.1 |

### Tests de Wilcoxon signés, appariés par sujet (n = 87, Bonferroni × 12)

| Comparaison | Métrique | Différence médiane (A − B) | Sujets où A est meilleur | p corrigée |
|---|---|---|---|---|
| U-Net (L1) vs Pix2Pix v2 (L1 + GAN) | PSNR | +0.6233 | 81/87 | < 1e-10 |
| U-Net (L1) vs Pix2Pix v2 (L1 + GAN) | SSIM | +0.0181 | 82/87 | < 1e-10 |
| U-Net (L1) vs Pix2Pix v2 (L1 + GAN) | MAE | -0.0038 | 74/87 | < 1e-10 |
| Pix2Pix v2 (L1 + GAN) vs GAN seul (sans L1) | PSNR | +4.4425 | 87/87 | < 1e-10 |
| Pix2Pix v2 (L1 + GAN) vs GAN seul (sans L1) | SSIM | +0.1666 | 87/87 | < 1e-10 |
| Pix2Pix v2 (L1 + GAN) vs GAN seul (sans L1) | MAE | -0.0426 | 87/87 | < 1e-10 |
| Pix2Pix v2 (L1 + GAN) vs CycleGAN (non apparié) | PSNR | +7.0838 | 87/87 | < 1e-10 |
| Pix2Pix v2 (L1 + GAN) vs CycleGAN (non apparié) | SSIM | +0.4543 | 87/87 | < 1e-10 |
| Pix2Pix v2 (L1 + GAN) vs CycleGAN (non apparié) | MAE | -0.0813 | 87/87 | < 1e-10 |
| U-Net (L1) vs CycleGAN (non apparié) | PSNR | +7.6184 | 87/87 | < 1e-10 |
| U-Net (L1) vs CycleGAN (non apparié) | SSIM | +0.4716 | 87/87 | < 1e-10 |
| U-Net (L1) vs CycleGAN (non apparié) | MAE | -0.0841 | 87/87 | < 1e-10 |

## Exp. 3 : par site d'acquisition (PSNR dB / SSIM, moyenne des sujets)

| Site | Sujets | U-Net (L1) | Pix2Pix v2 (L1 + GAN) | GAN seul (sans L1) | CycleGAN (non apparié) |
|---|---|---|---|---|---|
| Guys | 48 | 21.67 / 0.824 | 20.97 / 0.804 | 16.28 / 0.640 | 13.20 / 0.303 |
| HH | 28 | 20.79 / 0.776 | 20.48 / 0.764 | 16.62 / 0.597 | 14.16 / 0.348 |
| IOP | 11 | 18.53 / 0.688 | 18.11 / 0.671 | 13.68 / 0.377 | 13.54 / 0.345 |

## Ablation : rôle de chaque perte (même générateur U-Net 54 M)

| Perte | Modèle | PSNR (dB) | SSIM | MAE |
|---|---|---|---|---|
| L1 seule | U-Net (L1) | 20.988 ± 1.476 | 0.791 ± 0.064 | 0.063 ± 0.012 |
| GAN seul (λ_L1 = 0) | GAN seul (sans L1) | 16.057 ± 1.160 | 0.593 ± 0.093 | 0.111 ± 0.018 |
| L1 + GAN (λ_L1 = 100) | Pix2Pix v2 (L1 + GAN) | 20.452 ± 1.282 | 0.774 ± 0.060 | 0.066 ± 0.011 |

U-Net (L1 seule) est entraîné sans dropout ; GAN seul et L1 + GAN partagent la configuration v2 (LSGAN, lr de D × 0,5, label 0,9). GAN seul : 50 époques au lieu de 100.

## Exp. 5 : coût de calcul

| Modèle | Paramètres (inférence) | Entraînement (T4, AMP) | Inférence CPU, 1 coupe | Inférence CPU, par lots |
|---|---|---|---|---|
| U-Net (L1) | 54.4 M | 79 s/époque × 100 = 2.2 h | 260 ms | 84 ms (12 threads) |
| Pix2Pix v2 (L1 + GAN) | 54.4 M | 141 s/époque × 100 = 3.9 h | 239 ms | 122 ms (12 threads) |
| GAN seul (sans L1) | 54.4 M | 136 s/époque × 50 = 1.9 h | 151 ms | 97 ms (8 threads) |
| CycleGAN (non apparié) | 11.4 M | 2419 s/époque × 16 = 10.8 h | 1023 ms | 958 ms (12 threads) |

## Exp. 4 : PSNR selon la position de la coupe (0 = bas de la bande, 1 = haut, près du vertex)

| Position | U-Net (L1) | Pix2Pix v2 (L1 + GAN) | GAN seul (sans L1) | CycleGAN (non apparié) |
|---|---|---|---|---|
| 0.0–0.2 | 21.83 | 21.15 | 16.98 | 15.02 |
| 0.2–0.4 | 22.31 | 21.71 | 17.15 | 14.82 |
| 0.4–0.6 | 21.05 | 20.48 | 16.43 | 13.42 |
| 0.6–0.8 | 20.64 | 20.17 | 15.73 | 12.30 |
| 0.8–1.0 | 19.31 | 18.93 | 14.21 | 12.34 |

## CycleGAN : effet du décalage géométrique

Décalage vertical estimé sur 120 coupes de **validation** : -3 px (PSNR val : 13.73 dB sans décalage → 14.54 dB). Appliqué tel quel au test :

| CycleGAN | PSNR (dB) | SSIM | MAE |
|---|---|---|---|
| tel quel | 13.550 ± 0.847 | 0.323 ± 0.060 | 0.147 ± 0.015 |
| décalé de -3 px | 14.352 ± 0.659 | 0.484 ± 0.048 | 0.130 ± 0.012 |

Le décalage n'explique qu'une partie de l'écart : le contraste tissu par tissu n'est pas appris non plus.
