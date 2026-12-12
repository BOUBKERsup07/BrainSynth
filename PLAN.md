# BrainSynth — Plan de travail

**Titre académique :** *Medical Image Synthesis Using Generative Adversarial Networks: A Comparative Study of Pix2Pix and CycleGAN for Brain MRI Translation*

**Question de recherche :** Peut-on générer une IRM T2 à partir d'une IRM T1 avec des GANs, tout en préservant les structures anatomiques du cerveau ?

**Tâche unique :** traduction 2D **T1 → T2** (coupes axiales 256×256), dataset **IXI**.

---

## 0. Décisions à verrouiller (section 11 du cahier)

| # | Question | Décision (05/12/2026) |
|---|----------|------------------------|
| 1 | Niveau de réalisation | Projet complet avec application web (FastAPI + landing page + studio en forme de chat), **à la place de Streamlit** |
| 2 | Niveau de comparaison | U-Net + Pix2Pix + CycleGAN, CycleGAN seulement une fois Pix2Pix fonctionnel |
| 3 | Où entraîner | **Kaggle** (GPU T4/P100, environ 30 h/semaine), Colab en secours. Le PC local n'a pas de GPU : voir `docs/kaggle.md` |

## 1. Ce dont on a besoin (accès / comptes)

- **Aucune clé API** n'est nécessaire pour le code.
- **IXI** : téléchargement libre, sans compte (licence CC BY-SA 3.0 → citer la source).
- **Compte Google** (Colab) et/ou **compte Kaggle** (GPU gratuit ~30 h/semaine) pour l'entraînement.
- **Stockage** : ~10 Go pour les archives T1+T2 brutes + données traitées (69 Go libres sur C:).
- Optionnel : Google Drive pour stocker les checkpoints et les données prétraitées.

## 2. Point technique critique : l'alignement IXI

Dans IXI, les T1 et T2 sont **acquises séparément et ne sont pas recalées** : T1 en orientation sagittale, T2 en axiale, avec des tailles de volume différentes. Pix2Pix exige des paires alignées pixel à pixel, donc :

1. Réorienter les deux volumes en RAS (`nibabel.as_closest_canonical`).
2. **Recaler (rigide) la T1 sur la T2** avec SimpleITK (information mutuelle).
3. Contrôler visuellement l'alignement (superposition / damier) sur un échantillon de sujets.
4. Seulement ensuite : normalisation d'intensité, extraction des coupes axiales centrales, redimensionnement 256×256.

## 3. Roadmap (6 semaines)

### Semaine 1 — Théorie + mise en place
- [x] Structure du repository
- [x] Environnement isolé `.venv` (PyTorch CPU en local, suffisant pour le prétraitement et l'inférence)
- [x] Lancer le téléchargement IXI T1 + T2 (`scripts/download_ixi.py`)
- [x] Première version de `docs/theorie.md`, à compléter avec tes lectures
- [ ] Lire : GAN (Goodfellow 2014), Pix2Pix (Isola 2017), CycleGAN (Zhu 2017), U-Net (Ronneberger 2015), Dar et al. 2019 — à confirmer par toi ; ces articles sont résumés au chapitre 2 du rapport et cités dans `Rapport/BrainSynth_Bibliographie.bib`
- [x] Créer un compte Kaggle vérifié par téléphone (GPU) — utilisé pour tous les entraînements
- [x] En avance : architectures `src/models/` (U-Net, PatchGAN, ResNet) + tests de forme
- [x] En avance : application web `app/` (landing + studio), prête à charger les checkpoints
- **Livrable :** étude théorique

### Semaine 2 — Dataset et prétraitement
- [x] `scripts/check_pairs.py --csv docs/ixi_pairs.csv` → 577 paires, T1 en PSR / T2 en LAS (recalage obligatoire), IXI014 à exclure, voir `docs/dataset.md`
- [x] Split **par sujet** 70/15/15, stratifié par site, seed 42 → `data/splits.json` (402 / 87 / 87 sujets), `scripts/make_splits.py`
- [x] Recalage T1→T2 (SimpleITK), 576/576 sujets, 0 échec : 12 470 / 2 697 / 2 703 coupes (train/val/test), bande de coupes 10–85 mm sous le vertex, normalisation par coupe, `.npz` float16 → `scripts/preprocess_ixi.py`, voir `docs/dataset.md`
- [ ] Passer en revue les figures `reports/qc/registration/` — revue manuelle complète non faite ; aucun sujet signalé dans `registration_log.csv` (0 drapeau), le cas extrême IXI492 (9,1 mm) a été vérifié et figure dans le rapport
- [x] En avance : `src/data/dataset.py` (PairedSlices / UnpairedSlices) + tests
- [ ] Notebook `01_dataset_exploration` + `02_preprocessing` — non créés ; remplacés par `docs/dataset.md`, les 576 figures QC et le chapitre 4 du rapport
- **Livrable :** dataset préparé et documenté

### Semaine 3 — U-Net (baseline) + Pix2Pix
- [x] `src/data/dataset.py` (Dataset PyTorch apparié / non apparié)
- [x] `src/models/unet.py`, `src/models/pix2pix.py` (générateur U-Net + PatchGAN 70×70)
- [x] Boucle d'entraînement `src/training/train_paired.py` (U-Net et Pix2Pix) : AMP, lr linéaire décroissant après l'époque 50, validation PSNR/SSIM/MAE par époque, meilleur modèle exporté au format du studio, reprise `--resume`, `--time-limit` pour Kaggle, TensorBoard + `history.csv`
- [x] Tests unitaires (formes, absence de fuite, une itération Pix2Pix + chargement du checkpoint) : 13 tests
- [x] Essai local CPU : la perte L1 passe de 0,63 à 0,08 en 144 itérations, le studio charge les checkpoints
- [x] Notebook `notebooks/kaggle_train.ipynb` + `scripts/pack_kaggle.py` (zips code et données, voir `docs/kaggle.md`)
- [x] Entraînement Kaggle (T4, 100 époques chacun, un seul commit, ~6 h 30) → `experiments/results/{unet,pix2pix}/`
- [x] `unet.pt` et `pix2pix.pt` copiés dans `checkpoints/`. Temps mesurés (exp. 5) : U-Net 79 s/époque, Pix2Pix 136 s/époque
- Résultats (validation) : U-Net meilleur 21,20 dB / SSIM 0,80 (époque 34) ; Pix2Pix meilleur 18,61 dB (époque 3), 18,27 dB / 0,67 à l'époque 100. Pix2Pix : discriminateur dominant (D_real 0,95 / D_fake 0,05), L1 bloquée à 0,057, effondrement à l'époque 82. Générateur de l'époque 100 extrait dans `experiments/results/pix2pix/pix2pix_epoch100.pt`
- [x] Pix2Pix v2 : `configs/pix2pix_v2.yaml` (perte LSGAN, lr de D divisé par 2, label smoothing 0,9), testé en local (13 tests OK)
- [x] Entraînement Kaggle de v2 (141 s/époque). Relance accidentelle de v1 (config `pix2pix`) : 18,69 dB (époque 4), même dérive de D → v1 reproductible (`experiments/results/pix2pix_repro/`)
- [x] Comparaison (validation, 600 coupes) :

  | Modèle | Meilleur PSNR (époque) | SSIM | MAE | Époque 100 | D_real / D_fake fin | L1 train fin |
  |---|---|---|---|---|---|---|
  | U-Net | 21,20 dB (34) | 0,798 | 0,062 | 20,97 dB | — | 0,026 |
  | Pix2Pix v1 | 18,61 dB (3) | 0,697 | 0,081 | 18,27 dB, effondrement à l'ép. 82 (10,3 dB) | 0,95 / 0,05 | 0,057 |
  | **Pix2Pix v2** | **20,62 dB (35)** | 0,781 | 0,064 | 19,73 dB, pas d'effondrement | 0,81 / 0,09 | 0,044 |

  v2 : +2,0 dB sur v1, images plus nettes que U-Net, moins de grain que v1. D reprend l'avantage après l'époque 35 (PSNR 20,6 → 19,7) : le meilleur modèle est donc celui de l'époque 35
- [x] `checkpoints/pix2pix.pt` = v2 époque 35 (v1 conservé dans `experiments/results/pix2pix/`)
- **Livrable :** premier modèle fonctionnel

### Semaine 4 — CycleGAN
- [x] 2 générateurs (ResNet 9 blocs) + 2 discriminateurs PatchGAN (InstanceNorm), LSGAN + cycle (λ = 10) + identité (0,5 × λ), historique de 50 images → `src/training/train_cyclegan.py`, `configs/cyclegan.yaml`
- [x] Entraînement sur données **non appariées** (T2 tirée au hasard dans tout le split train, indépendamment par worker), validation T1 → T2 sur les paires de val (mêmes métriques que U-Net / Pix2Pix)
- [x] Même commande que les autres modèles (`train_paired` délègue selon `model.type`), tests : 15 passent
- [x] Kaggle : 16/20 époques en une session (2 420 s/époque, arrêt propre par `--time-limit`) → `experiments/results/cyclegan/`, `checkpoints/cyclegan.pt` (époque 16)
- Résultat (val) : **13,74 dB / SSIM 0,33 / MAE 0,144**, encore en progression (+0,6 dB sur les 3 dernières époques). Équilibre G/D stable (D_B 0,53 / 0,47), cycle 0,028. Les images sont réalistes mais **décalées de ~3 px vers le bas** de façon systématique (19/24 coupes) : sans contrainte pixel à pixel, le cycle tolère qu'un G décale et que l'autre recentre. Recalée, la sortie ne gagne que +1,3 dB (corrélation d'intensité 0,65) : le contraste tissu par tissu n'est pas appris non plus. Cohérent avec la littérature (Dar et al., 2019 : les variantes cycliques sont en dessous des variantes appariées)
- [ ] Optionnel : finir les époques 17–20 (~2 h 45 GPU, reprise via l'Output de la version en input) — non fait, limite signalée dans le rapport et la soutenance
- [x] Évaluation finale sur les paires de **test** (faite en semaine 5, voir ci-dessous)
- **Livrable :** deuxième modèle fonctionnel

### Semaine 5 — Évaluation et comparaison
- [x] Test (87 sujets, 2 703 coupes) : `scripts/evaluate_test.py` (inférence CPU, reprise par modèle) + `scripts/analyze_test.py` (tableaux, Wilcoxon par sujet + Bonferroni, figures) → `docs/resultats_test.md`, `reports/figures/`, `experiments/results/summary.json` (landing)
  - U-Net 20,99 ± 1,48 dB / SSIM 0,791 ; Pix2Pix v2 20,45 ± 1,28 / 0,774 ; CycleGAN 13,55 ± 0,85 / 0,323 (test ≈ val − 0,2 dB : pas de sur-ajustement au choix d'époque)
  - Exp. 1 : U-Net > Pix2Pix v2 sur 81/87 sujets (+0,62 dB, p < 1e-10) · Exp. 2 : Pix2Pix > CycleGAN sur 87/87 (+7,1 dB)
  - Exp. 3 : même ordre sur les 3 sites ; IOP le plus difficile (18,5 dB U-Net, 11 sujets test, 51 en train)
  - Exp. 4 : pires coupes = haut de la bande, près du vertex (−2,5 dB) ; CycleGAN décalé de −3 px (estimé sur val) → +0,8 dB seulement une fois corrigé
  - Exp. 5 : coût (entraînement T4, inférence CPU) dans le rapport ; les temps CPU sont indicatifs (machine partagée)
- [ ] FID en complément (optionnel, demande le téléchargement des poids Inception) — non calculé, dit explicitement dans le README, le rapport et la présentation
- [x] Ablation Pix2Pix (test, 87 sujets) : L1 seule (= U-Net) 20,99 dB / **GAN seul (λ_L1 = 0, 50 époques, meilleure val époque 36) 16,06 dB, SSIM 0,593** / L1+GAN (= Pix2Pix v2) 20,45 dB. Sans L1, D sature à ~0,45/0,45 (sortie constante LSGAN), images réalistes mais contraste faux et artefact central ; L1+GAN > GAN seul sur 87/87 sujets (+4,4 dB).
- [x] Cartes d'erreur, courbes de pertes, tableau comparatif, meilleurs **et pires** cas (`reports/figures/test_*.png`, `training_curves.png`)
- **Livrable :** résultats expérimentaux

### Semaine 6 — Finalisation
- [x] Studio web : vrais checkpoints branchés (`checkpoints/{unet,pix2pix,cyclegan}.pt`), `experiments/results/summary.json` rempli (tableau de la landing), landing responsive, données de démo `data/demo/`
- [x] README final (`README.md` : résultats, Wilcoxon, ablation, commandes)
- [x] Rapport : `../Rapport/BrainSynth_Rapport_Final.docx` + `.pdf` (54 pages), copie dans `reports/final_report.pdf`, bibliographie `.bib`, figures `BrainSynth_Assets/`
- [x] Présentation : `../Soutenance/BrainSynth_Final_Defense.pptx` + `.pdf` (30 diapositives, Morph, animations, vidéo du studio)
- [x] Questions de soutenance avec réponses : `../Soutenance/BrainSynth_Questions_Soutenance.md`
- [x] Couverture du rapport et diapositive 1 : « Réalisé par CHEYOUKH Boubker », année universitaire 2026 – 2027 (sans établissement ni encadrant)
- [ ] À faire par toi : répéter en mode Diaporama (Morph, vidéo)
- **Livrable :** projet complet ✅ (il ne reste que les éléments optionnels non faits ci-dessus)

## 4. Règles du projet

- Split par sujet, jamais par coupe (pas de data leakage).
- Montrer les échecs, pas seulement les meilleures images.
- FID ≠ fidélité anatomique ; une image générée ne remplace jamais une acquisition réelle.
- Pas d'IRM ni de checkpoints dans Git (voir `.gitignore`).
- Chaque entraînement est reproductible à partir d'un fichier de `configs/` + seed.
