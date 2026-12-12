# Étude théorique — BrainSynth

> Livrable de la semaine 1. Version de travail : à compléter avec tes propres mots et schémas au fil des lectures. Le jour de la soutenance, tu dois savoir l'expliquer sans lire.

## 1. Le problème : traduction d'image à image

On cherche une fonction $G : X \to Y$ qui transforme une coupe **T1** ($x \in X$) en coupe **T2** ($y \in Y$) du **même** cerveau.

- **T1** : la graisse et la substance blanche apparaissent claires, le LCR (liquide céphalo-rachidien) apparaît sombre. Bonne lecture de l'anatomie.
- **T2** : le LCR et l'eau apparaissent clairs, la substance blanche plus sombre que la grise. Bonne détection des œdèmes et des lésions.

La relation T1 → T2 n'est **pas** une simple inversion d'intensité : chaque tissu a son propre contraste dans chaque séquence. Le modèle doit donc reconnaître le tissu à partir du contexte local et global.

## 2. GAN — Generative Adversarial Networks (Goodfellow et al., 2014)

Deux réseaux s'affrontent :

- le **générateur** $G$ produit des échantillons à partir d'un bruit $z$ ;
- le **discriminateur** $D$ estime la probabilité qu'un échantillon soit réel.

Jeu minimax :

$$\min_G \max_D \; \mathbb{E}_{y}[\log D(y)] + \mathbb{E}_{z}[\log(1 - D(G(z)))]$$

À l'équilibre théorique, la distribution générée égale la distribution réelle et $D = 1/2$ partout.

**Difficultés pratiques** : instabilité de l'entraînement, effondrement de modes (*mode collapse*), discriminateur trop fort qui fait disparaître le gradient. En pratique, on utilise la variante *non-saturante* : $G$ maximise $\log D(G(z))$.

## 3. GAN conditionnel (Mirza & Osindero, 2014)

$G$ et $D$ reçoivent une condition $x$ (ici la T1). $D$ ne juge plus « est-ce une T2 réaliste ? » mais « est-ce **la bonne** T2 pour **cette** T1 ? ».

$$\mathcal{L}_{cGAN}(G, D) = \mathbb{E}_{x,y}[\log D(x, y)] + \mathbb{E}_{x}[\log(1 - D(x, G(x)))]$$

## 4. U-Net (Ronneberger et al., 2015)

Encodeur-décodeur avec des **skip connections** qui relient chaque niveau de l'encodeur au niveau symétrique du décodeur.

- L'encodeur réduit la résolution (256 → 1) et capture le contexte global.
- Le décodeur reconstruit la résolution.
- Les skip connections transmettent directement les détails fins (contours, structures), que le goulot d'étranglement perdrait sinon. C'est essentiel pour l'anatomie.

**Baseline BrainSynth** : ce U-Net seul, entraîné avec la perte $\mathcal{L}_{L1} = \mathbb{E}\,\|y - G(x)\|_1$. La L1 seule tend à produire des images **floues**, car elle prédit la moyenne (la médiane) des sorties plausibles.

Implémentation : `src/models/unet.py`.

## 5. Pix2Pix (Isola et al., 2017)

cGAN apparié = générateur U-Net + discriminateur **PatchGAN**.

$$G^* = \arg\min_G \max_D \; \mathcal{L}_{cGAN}(G, D) + \lambda\, \mathcal{L}_{L1}(G), \quad \lambda = 100$$

- **L1** : fidélité basse fréquence, c'est-à-dire la bonne intensité au bon endroit.
- **Adversariale** : netteté haute fréquence, c'est-à-dire une texture réaliste.
- **PatchGAN 70×70** : $D$ classe chaque patch comme réel ou généré (une sortie 30×30 pour une entrée 256×256). Il a moins de paramètres, il est applicable à toute taille d'image et se concentre sur la texture locale.
- Le bruit $z$ est remplacé par du **dropout** dans le générateur.
- Les paires doivent être **alignées pixel à pixel**, d'où le recalage T1 → T2 dans le prétraitement.

**Ablation prévue** : L1 seule ($\lambda = \infty$, équivalent du U-Net) / GAN seul ($\lambda = 0$) / L1 + GAN ($\lambda = 100$).

Implémentation : `src/models/pix2pix.py`.

## 6. CycleGAN (Zhu et al., 2017)

Traduction **sans paires** : deux générateurs $G: X \to Y$ et $F: Y \to X$, et deux discriminateurs $D_Y$ et $D_X$.

$$\mathcal{L} = \mathcal{L}_{GAN}(G, D_Y) + \mathcal{L}_{GAN}(F, D_X) + \lambda_{cyc}\,\mathcal{L}_{cyc} + \lambda_{id}\,\mathcal{L}_{id}$$

- **Cohérence de cycle** : $\mathcal{L}_{cyc} = \|F(G(x)) - x\|_1 + \|G(F(y)) - y\|_1$, avec $\lambda_{cyc} = 10$. Elle empêche $G$ de produire n'importe quelle T2 réaliste sans lien avec l'entrée.
- **Identité** : $\mathcal{L}_{id} = \|G(y) - y\|_1 + \|F(x) - x\|_1$, avec un poids de $0{,}5\,\lambda_{cyc}$. Elle stabilise les intensités.
- Perte **LSGAN** (moindres carrés), plus stable que la log-vraisemblance.
- Générateur ResNet à 9 blocs, InstanceNorm, et un *pool* de 50 images générées pour le discriminateur.

**Risque spécifique en médical** : rien n'oblige $G$ à préserver l'anatomie exacte. Le cycle peut être cohérent tout en « cachant » de l'information (stéganographie, Chu et al., 2017). L'évaluation sur paires de test permet justement de mesurer ce risque.

Implémentation : `src/models/cyclegan.py`.

## 7. Métriques

Toutes sont calculées sur des images dans [0, 1], **dans le masque du cerveau** (`src/evaluation/metrics.py`).

| Métrique | Formule | Remarque |
|---|---|---|
| MAE | $\frac{1}{N}\sum \lvert y - \hat y \rvert$ | intuitive, peu sensible aux valeurs aberrantes |
| PSNR | $10 \log_{10}(1 / \text{MSE})$ | dépend de la normalisation, en dB |
| SSIM | luminance × contraste × structure (fenêtres locales) | plus proche de la perception |
| FID | distance de Fréchet entre caractéristiques Inception | complémentaire seulement : les caractéristiques viennent de photos naturelles et la métrique ne vérifie pas l'anatomie |

## 8. Références à lire

1. Goodfellow et al., *Generative Adversarial Nets*, NeurIPS 2014.
2. Mirza & Osindero, *Conditional Generative Adversarial Nets*, 2014.
3. Ronneberger, Fischer & Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
4. Isola, Zhu, Zhou & Efros, *Image-to-Image Translation with Conditional Adversarial Networks*, CVPR 2017.
5. Zhu, Park, Isola & Efros, *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks*, ICCV 2017.
6. Dar et al., *Image Synthesis in Multi-Contrast MRI with Conditional Generative Adversarial Networks* (pGAN / cGAN), IEEE TMI 2019. Il utilise IXI et c'est la référence directe la plus proche du projet.
7. Chu, Zhmoginov & Sandler, *CycleGAN, a Master of Steganography*, 2017.
8. Les articles cités dans `BrainSynth.docx` : Frontiers (CycleGAN, IRM et sclérose en plaques), Scientific Reports (*MRI Cross-Modality Translation*).

## 9. Questions de soutenance à préparer

- Pourquoi la L1 seule donne-t-elle des images floues ?
- Que « voit » un discriminateur PatchGAN et pourquoi 70×70 ?
- Pourquoi CycleGAN peut-il halluciner des structures malgré la cohérence de cycle ?
- Pourquoi découper le jeu de données par sujet et non par coupe ?
- Pourquoi un bon FID ne prouve-t-il pas la fidélité médicale ?
