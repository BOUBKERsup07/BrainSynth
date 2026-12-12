# Dataset IXI — inventaire (05/12/2026)

Source : https://brain-development.org/ixi-dataset/ (CC BY-SA 3.0). Détail par sujet : `docs/ixi_pairs.csv` (produit par `scripts/check_pairs.py`).

## Disponibilité

| | Sujets |
|---|---|
| T1 | 581 |
| T2 | 578 |
| **T1 et T2** | **577** |
| T1 sans T2 / T2 sans T1 | 4 / 1 |

Sites : Guy's 319, Hammersmith (HH) 185, IOP 73.

## Géométrie

| | T1 | T2 |
|---|---|---|
| Orientation (nibabel) | **PSR** (coupes sagittales) | **LAS** (coupes axiales) |
| Matrice | 256×256×150 (500), ×146 (73, IOP) | 256×256×130 (492), ×136 (73, IOP), autres |
| Voxel | ≈ 0,94 × 0,94 × 1,2 mm | ≈ 0,94 × 0,94 × 1,25 mm |

**Conclusion : les T1 et T2 ne sont pas alignées.** Elles ont des orientations, des plans de coupe et des champs de vue différents. Un recalage T1 → T2 est obligatoire avant de former des paires pour Pix2Pix :

1. réorienter en RAS ;
2. recalage rigide (6 degrés de liberté, information mutuelle, SimpleITK), avec la T2 comme espace de référence, puisque les coupes axiales sont natives en T2 ;
3. rééchantillonner la T1 dans la grille de la T2 ;
4. contrôler visuellement l'alignement (damier ou superposition) sur un échantillon par site.

## Exclusions et points d'attention

- **IXI014** : la T2 n'a que 28 coupes (volume tronqué), à exclure.
- Les volumes IOP (73 sujets) ont des dimensions différentes. Il faut vérifier que le split 70/15/15 est **stratifié par site**, pour que le jeu de test ne soit pas biaisé.
- Le split se fait par sujet, avec une graine fixe, et il est sauvegardé dans `data/splits.json` avant l'extraction des coupes.

## Split (`data/splits.json`, `scripts/make_splits.py`)

Par sujet, stratifié par site, graine 42, IXI014 exclu (576 sujets) :

| | Sujets | Guys | HH | IOP |
|---|---|---|---|---|
| train | 402 | 223 | 128 | 51 |
| val | 87 | 48 | 28 | 11 |
| test | 87 | 48 | 28 | 11 |

## Prétraitement (`scripts/preprocess_ixi.py`)

1. **Recalage rigide T1 → T2** (`src/data/registration.py`) : SimpleITK, information mutuelle de Mattes (50 bins, 5 % d'échantillons), descente de gradient à pas régulier, 3 niveaux (×4, ×2, ×1). Initialisation par les en-têtes NIfTI (repère scanner commun, même session), qui donnent déjà un alignement grossier ; le recalage corrige typiquement 1 à 2 mm et environ 1°. La T1 est rééchantillonnée (linéaire) dans la grille de la T2.
2. **Réorientation RAS** (identique à l'application web).
3. **Sélection des coupes axiales** : bande fixe de **10 à 85 mm sous le sommet du crâne** (des ventricules latéraux au vertex), **une coupe sur deux**, en écartant toute coupe non couverte à 99 % par le champ de vue de la T1. Environ 31 coupes par sujet. L'aire de la tête ne suffit pas comme critère : vers le bas, le visage et le cou ont une grande surface.
4. **Normalisation par coupe** : carré 256×256, percentiles 0,5–99,5, valeurs ramenées dans [-1, 1]. C'est exactement la fonction `prepare` de l'inférence, donc le même traitement à l'entraînement et dans le studio.
5. **Sortie** : `data/processed/<split>/<sujet>.npz` (`t1`, `t2` en float16 N×256×256, `slices`, `subject`, `site`), environ 3,7 Mo par sujet. Journal `data/processed/registration_log.csv` (information mutuelle avant/après, rotations, translations, drapeaux d'alerte).
6. **Contrôle visuel** : `reports/qc/registration/<split>_<sujet>.png`, avec trois coupes, un damier avant/après et les contours de la T1 recalée superposés à la T2. Les sujets avec un drapeau (rotation > 10°, translation > 15 mm, information mutuelle dégradée) sont à regarder en priorité.

### Résultats (576 sujets, 0 échec)

| | Sujets | Coupes 256×256 |
|---|---|---|
| train | 402 | 12 470 |
| val | 87 | 2 697 |
| test | 87 | 2 703 |

- 31 coupes par sujet en médiane (de 21 à 32 ; 3 sujets ont moins de 28 coupes, car le champ de vue de la T1 est plus court) ; 1,9 Go au total.
- Correction appliquée par le recalage, en médiane : rotations de 0,2 à 0,4°, translations de 0,2 à 0,9 mm. Maxima : 6,3° (IXI618) et 9,1 mm (IXI492, mouvement du patient entre les deux séquences, nettement visible sur le damier « avant »). Les deux sont correctement recalés après contrôle visuel.
- L'information mutuelle s'améliore pour tous les sujets (médiane +0,067). Aucun drapeau d'alerte.

Limites connues : pas de correction du biais de champ (N4), ce qui rend les T1 IOP plus sombres et moins contrastées. Pas de retrait du crâne : les métriques utilisent un masque de seuil.

## Volume disque

T1 extraites : 4,6 Go · T2 extraites : 3,6 Go · archives `.tar` : 8,1 Go. Les archives peuvent être supprimées après vérification pour libérer de l'espace (le script les retéléchargerait au besoin).
