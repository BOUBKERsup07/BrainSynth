# BrainSynth

**Medical Image Synthesis Using Generative Adversarial Networks: A Comparative Study of Pix2Pix and CycleGAN for Brain MRI Translation**

Traduction d'IRM cérébrales **T1 → T2** sur le dataset IXI, avec trois modèles comparés :

| Modèle | Rôle | Données |
|--------|------|---------|
| U-Net | Baseline sans discriminateur (perte L1) | Appariées |
| Pix2Pix | Modèle principal (cGAN + L1, PatchGAN) | Appariées |
| CycleGAN | Comparaison avancée (cycle-consistency) | Non appariées |

Une ablation complète la comparaison : **GAN seul**, c'est-à-dire Pix2Pix v2 sans la perte L1.

Métriques : PSNR, SSIM et MAE, calculées dans le masque de la tête. Le FID n'a pas été calculé.

## Résultats (test : 87 sujets, 2 703 coupes)

Valeurs : moyenne ± écart-type entre sujets. Pour chaque modèle, on a retenu l'époque qui donnait le meilleur score de validation. Le test n'a servi à aucun réglage.

| Modèle | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ |
|--------|-------------|--------|-------|
| U-Net (L1) | **20,99 ± 1,48** | **0,791** | **0,063** |
| Pix2Pix v2 (L1 + GAN) | 20,45 ± 1,28 | 0,774 | 0,066 |
| GAN seul (sans L1) | 16,06 ± 1,16 | 0,593 | 0,111 |
| CycleGAN (non apparié, 16 époques) | 13,55 ± 0,85 | 0,323 | 0,147 |

Tests de Wilcoxon appariés par sujet, avec correction de Bonferroni (×12), tous à p < 10⁻¹⁰ :

| Comparaison | Écart de PSNR | Sujets où le premier l'emporte |
|---|---|---|
| U-Net > Pix2Pix v2 | +0,62 dB | 81 / 87 |
| Pix2Pix v2 > GAN seul | +4,44 dB | 87 / 87 |
| Pix2Pix v2 > CycleGAN | +7,08 dB | 87 / 87 |

L'analyse complète (par site, par position de coupe, décalage de CycleGAN, coûts) est dans [docs/resultats_test.md](docs/resultats_test.md). Les figures sont dans `reports/figures/`.

La présentation de soutenance se trouve dans `../Soutenance/` (`MedSynthGAN_Final_Defense.pptx` et `.pdf`, voir `README_Presentation.md`).

> ⚠️ Projet de recherche académique. Les images générées ne remplacent pas une acquisition IRM réelle et ne doivent pas être utilisées pour un diagnostic.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # local sans GPU
pip install -r requirements.txt
pytest -q                        # tests des modèles et du prétraitement
```

## Application web (landing page + studio)

```bash
.venv\Scripts\python -m uvicorn app.server:app --reload
```

- http://127.0.0.1:8000 : landing page du projet
- http://127.0.0.1:8000/studio : studio conversationnel T1 → T2 (NIfTI, NPY, PNG ; T2 de référence optionnelle → PSNR, SSIM, MAE et carte d'erreur)
- http://127.0.0.1:8000/docs : documentation de l'API (`/api/status`, `/api/predict`, `/api/results`)

Les modèles sont chargés depuis `checkpoints/{unet,pix2pix,cyclegan}.pt`, entraînés sur Kaggle (voir `docs/kaggle.md`). Tant qu'un checkpoint manque, le studio l'indique clairement. Pour tester le studio avec de vraies données, utilisez les volumes de coupes de sujets du test (T1 et T2 de référence) placés dans `data/demo/` : `IXI554_t1.npy` + `IXI554_t2.npy`, `IXI081_*`, `IXI233_*`. Pour tester la chaîne technique sans modèle entraîné : `set BRAINSYNTH_RANDOM_WEIGHTS=1` (les sorties n'ont alors aucune valeur). Les visuels de la landing sont des fantômes IRM synthétiques (`app/static/js/phantom.js`), pas des données de patients.

## Données (IXI)

Les IRM ne sont pas versionnées. Téléchargement (CC BY-SA 3.0, https://brain-development.org/ixi-dataset/) :

```bash
python scripts/download_ixi.py --out data/raw     # T1 (4,8 Go) + T2 (3,9 Go), reprise possible
python scripts/check_pairs.py --raw data/raw      # sujets T1/T2 disponibles, formes, orientations
python scripts/make_splits.py                     # split par sujet 70/15/15 stratifié par site → data/splits.json
python scripts/preprocess_ixi.py --workers 2      # recalage T1→T2 + coupes 256×256 → data/processed (~1 h 30 sur CPU)
```

Le contrôle visuel du recalage se trouve dans `reports/qc/registration/`. Détails dans [docs/dataset.md](docs/dataset.md).

## Entraînement

```bash
# essai local rapide (CPU) : vérifie que tout tourne
.venv\Scripts\python -m src.training.train_paired --config configs/unet.yaml --limit-subjects 2 --epochs 2 --max-steps 5 --workers 0
# entraînement complet : sur Kaggle (GPU), voir docs/kaggle.md
.venv\Scripts\python scripts/pack_kaggle.py     # → dist/brainsynth-code.zip + dist/brainsynth-ixi-processed.zip
```

## Évaluation sur le test (CPU)

```bash
.venv\Scripts\python scripts/evaluate_test.py --models unet pix2pix cyclegan pix2pix_gan_only --threads 8
.venv\Scripts\python scripts/analyze_test.py    # Wilcoxon, analyses par site et par coupe, figures → experiments/results/test/report.md
```

## Structure

```
configs/          hyperparamètres (unet, pix2pix, pix2pix_v2, pix2pix_gan_only, cyclegan)
data/raw|processed  données (ignorées par git)
docs/             théorie, guide Kaggle, inventaire IXI
notebooks/        exploration, prétraitement, analyse des résultats
scripts/          données, packaging Kaggle, évaluation et analyse du test
src/data          dataset PyTorch et prétraitement
src/models        U-Net, Pix2Pix, CycleGAN
src/training      boucles d'entraînement
src/evaluation    métriques et évaluation
experiments/      résultats des runs
app/              serveur FastAPI + pages web (landing, studio)
reports/          figures et rapport final
tests/            tests unitaires
```

Voir [PLAN.md](PLAN.md) pour la feuille de route.
