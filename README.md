# Classification de la pneumonie sur radiographies thoraciques

Projet de Deep Learning, Classification de radiographies thoraciques en 3 classes (**normal**, **pneumonie bactérienne**, **pneumonie virale**) par apprentissage par transfert, avec comparaison de trois stratégies :

| Stratégie | Couches entraînées | Learning rate |
|---|---|---|
| `feature_extraction` | tête de classification uniquement | 1e-3 |
| `partial_ft` | derniers blocs + tête | 1e-4 |
| `full_ft` | tout le réseau | 1e-5 |
| `scratch` | CNN sans pré-entraînement | 1e-3 |

Modèles : VGG19, Xception, RegNetY-016, CoAtNet-0 et un CNN entraîné de zéro.
Tous les modèles sont entraînés dans **les mêmes conditions** (même split, même prétraitement, mêmes hyperparamètres).

## Données

Jeu de données Kaggle [`kmljts/pneumonia-multiclass`](https://www.kaggle.com/datasets/kmljts/pneumonia-multiclass), téléchargé automatiquement avec `kagglehub` (non versionné dans Git).

- 32 doublons exacts retirés (empreinte MD5) : 5 824 images conservées.
- Split **par patient** (`StratifiedGroupKFold`) pour éviter toute fuite entre train, validation et test : 4 069 / 886 / 869 images.
- Prétraitement : redimensionnement 224×224, normalisation ImageNet.
- Augmentation en ligne (train uniquement) : rotation ±10°, recadrage aléatoire (0,85 à 1), variation de luminosité et de contraste (0,2). Pas de retournement horizontal.
- **Équilibrage** (`BALANCE_TRAIN = True`) : sur-échantillonnage du train avec remise jusqu'à 1 895 images par classe (5 685 au total), perte non pondérée. La validation et le test ne sont jamais modifiés.

## Structure du dépôt

```
src/
  config.py        paramètres communs (seed, LR, epochs, patience, équilibrage...)
  data.py          téléchargement, split par patient, augmentation, DataLoaders
  train.py         boucle d'entraînement commune avec arrêt anticipé
  plot_results.py  courbes, matrices de confusion, ROC, rapports de classification
  gradcam.py       cartes Grad-CAM
  models/          un fichier par modèle + registre (__init__.py)
splits/splits.csv  split généré une seule fois (partagé par tous les modèles)
results/<modèle>/<stratégie>/   history.csv, predictions.csv, info.json, figures
paper/             article LaTeX
```

Les poids (`*.pth`) ne sont pas versionnés (VGG19 : environ 550 Mo, au-delà de la limite de 100 Mo de GitHub).

## Installation

```bash
git clone https://github.com/fatimazahrazligui07-crypto/Pneumonia-Classification-from-Chest-X-Ray-Images.git
cd Pneumonia-Classification-from-Chest-X-Ray-Images
pip install torch torchvision timm kagglehub pandas scikit-learn matplotlib tqdm pillow
```

Un GPU est recommandé (Google Colab ou Kaggle conviennent). Sous Windows en local, mettre `NUM_WORKERS = 0` dans `src/config.py` en cas d'erreur du DataLoader.

## Utilisation

Toutes les commandes se lancent depuis la racine du projet.

**Paramètres**

| Paramètre | Valeurs possibles |
|---|---|
| `<modèle>` | `vgg19`, `xception`, `regnety016`, `coatnet0`, `cnn_scratch` (noms du registre `src/models/__init__.py`) |
| `<stratégie>` | `feature_extraction`, `partial_ft`, `full_ft` (et `scratch` pour le CNN sans pré-entraînement) |

```bash
# 1. Générer le split par patient (une seule fois, ou récupérer splits/splits.csv du dépôt)
python -m src.data

# 2. Entraîner un modèle avec une stratégie
python -m src.train --model <modèle> --strategy <stratégie>

# Entraîner les trois stratégies d'un modèle
for s in feature_extraction partial_ft full_ft; do
  python -m src.train --model <modèle> --strategy $s
done

# Test rapide (2 batches, 1 époque, sortie dans results_test/)
python -m src.train --model <modèle> --strategy <stratégie> --max_batches 2 --epochs 1

# 3. Courbes, matrices de confusion, ROC, rapport (sans GPU)
python -m src.plot_results --model <modèle>                        # toutes ses stratégies
python -m src.plot_results --model <modèle> --strategy <stratégie> # une seule
python -m src.plot_results --model all                             # tous les modèles dans results/

# 4. Grad-CAM (n images par classe, mêmes images pour tous les modèles)
python -m src.gradcam --model <modèle> --strategy <stratégie> --n 3
```

Exemple complet pour Xception :

```bash
for s in feature_extraction partial_ft full_ft; do
  python -m src.train --model xception --strategy $s
done
python -m src.plot_results --model xception
python -m src.gradcam --model xception --strategy full_ft --n 3
```

Résultats produits dans `results/<modèle>/<stratégie>/` : `history.csv`, `predictions.csv`, `info.json`, `curves.png`, `confusion_matrix.png`, `roc.png`, `classification_report.txt`. Les cartes Grad-CAM sont dans `results/gradcam/<modèle>/<stratégie>/`.


## Protocole d'entraînement

| Paramètre | Valeur |
|---|---|
| Optimiseur | AdamW, weight decay 1e-4 |
| Batch | 32 |
| Graine | 42 |
| Époques maximum | 80 |
| Arrêt anticipé | sur l'accuracy de validation, patience 7, `MIN_DELTA` 0,001 |
| Modèle évalué | meilleur modèle sur la validation (`best.pth`), évalué sur le test |

## Résultats sur le test (869 images)

| Modèle | Stratégie | Accuracy | F1 macro | AUC macro |
|---|---|---|---|---|
| CNN scratch | scratch | 0,792 | 0,777 | 0,904 |
| VGG19 | feature extraction | 0,806 | 0,785 | 0,913 |
| VGG19 | partial FT | 0,816 | 0,800 | 0,920 |
| VGG19 | full FT | 0,814 | 0,809 | 0,927 |
| Xception | feature extraction | 0,763 | 0,736 | 0,895 |
| Xception | partial FT | 0,806 | 0,798 | 0,911 |
| Xception | full FT | 0,817 | 0,806 | 0,926 |
| RegNetY-016 | feature extraction | 0,758 | 0,741 | 0,896 |
| RegNetY-016 | partial FT | 0,803 | 0,792 | 0,921 |
| RegNetY-016 | full FT | 0,808 | 0,801 | 0,922 |
| CoAtNet-0 | feature extraction | 0,786 | 0,769 | 0,901 |
| CoAtNet-0 | partial FT | 0,819 | 0,805 | 0,918 |
| CoAtNet-0 | full FT | 0,817 | 0,804 | 0,921 |

Chaque configuration a été entraînée **une seule fois**. Sur 869 images, l'intervalle de confiance à 95 % de l'accuracy est d'environ ±2,7 points, et la variabilité d'une exécution à l'autre est d'environ 1 point : les écarts de un ou deux points ne permettent pas de classer les modèles. La classe virale est la plus difficile (rappel de 0,46 à 0,67 selon la configuration), car elle est souvent confondue avec la classe bactérienne.

## Reproductibilité et bonnes pratiques

- Ne jamais modifier `src/config.py` sans prévenir le groupe : tous les modèles doivent garder les mêmes conditions d'entraînement.
- Ne jamais versionner les poids (`*.pth`) ni le dossier `data/`.
- Ne pas utiliser `git add .` : ajouter uniquement `results/<modèle>/` et les fichiers de code.
- Ne jamais écrire un jeton GitHub dans un fichier ou un notebook partagé.
- Avant de réentraîner un modèle, faire `git pull` pour récupérer la configuration à jour.

## Équipe

Zligui Fatima Zahra, Ziri Aziza, Farah Hafsa, Khalil Basma.
