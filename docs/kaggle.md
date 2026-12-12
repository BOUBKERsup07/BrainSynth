# Entraînement sur Kaggle (GPU)

Choix retenu : **Kaggle** (GPU T4 ×2 ou P100, environ 30 h par semaine gratuites, sessions de 12 h max). Colab reste une solution de secours. Le PC local n'a pas de GPU : il sert au prétraitement, aux essais rapides et au studio.

## Ce qu'il te faut

1. Un compte Kaggle **vérifié par téléphone**, sinon le GPU est désactivé dans les notebooks.
2. Aucune clé n'est nécessaire si tu passes par l'interface web. Le token API (`kaggle.json`) est optionnel : il ne doit **jamais** aller dans le repository.

## Étape 1 : préparer les zips (sur le PC)

```bash
.venv\Scripts\python scripts\pack_kaggle.py
```

Cela produit deux fichiers dans `dist/` (ignoré par git) :

| Fichier | Contenu | Taille |
|---|---|---|
| `brainsynth-code.zip` | `src/`, `configs/`, `notebooks/kaggle_train.ipynb` | ~20 Ko |
| `brainsynth-ixi-processed.zip` | `train/`, `val/`, `test/` (576 `.npz`), `splits.json`, `registration_log.csv` | ~2 Go |

Après une modification du code, relancer avec `--code-only` et publier une **nouvelle version** du dataset de code.

## Étape 2 : créer les deux datasets (interface web)

Sur kaggle.com → **Create → New Dataset** :
- téléverser `brainsynth-ixi-processed.zip`, titre `brainsynth-ixi-processed`, visibilité **Private** ;
- téléverser `brainsynth-code.zip`, titre `brainsynth-code`, visibilité **Private**.

Kaggle décompresse les zips automatiquement.

## Étape 3 : lancer l'entraînement

1. **Create → New Notebook → File → Import Notebook** : `notebooks/kaggle_train.ipynb`.
2. Panneau de droite : **Accelerator → GPU T4 x2**, puis **Add Input** pour les deux datasets.
3. Dans la 1re cellule : `MODEL = "unet"`. Pour un premier essai, tu peux mettre `EPOCHS = 50`.
4. **Save Version → Save & Run All (Commit)**. La session tourne sans navigateur ouvert. `--time-limit 11.5` arrête proprement l'entraînement avant la limite des 12 h.
5. Recommencer avec `MODEL = "pix2pix"`.

**Si une session est coupée avant la fin :** ajouter l'*Output* de la version précédente comme input du notebook et relancer. La cellule de reprise retrouve `results/<modèle>/last.pt` et continue à l'époque suivante.

## Étape 4 : récupérer les résultats

Dans l'onglet **Output** de la version :
- `results/<modèle>/<modèle>.pt` → à copier dans `checkpoints/` sur le PC : le studio le charge au démarrage ;
- `history.csv`, `summary.json`, `samples/` → pour le rapport (courbes, temps par époque, exemples).

## Budget GPU (temps mesurés sur T4, AMP)

| Modèle | Coupes d'entraînement | Batch | Paramètres | Durée mesurée (100 époques) |
|---|---|---|---|---|
| U-Net | 12 470 | 8 | G 54,4 M | 79 s/époque, ~2 h 15 |
| Pix2Pix | 12 470 | 8 | G 54,4 M + D 2,8 M | 136 s/époque, ~3 h 50 |
| CycleGAN | 12 470 (non appariées) | 4 | 2 × G 11,4 M + 2 × D 2,8 M | 20 époques, à mesurer ; reprise automatique si > 11,5 h |
