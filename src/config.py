"""Paramètres communs à tout le projet (ne pas modifier sans prévenir le groupe)."""

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 80          # nombre MAXIMUM d'époques (l'early stopping peut arrêter avant)
PATIENCE = 7         # arrêt si pas d'amélioration pendant 7 époques consécutives
MIN_DELTA = 0.001    # amélioration minimale de l'accuracy de validation (0,1 point)
NUM_WORKERS = 2            # mettre 0 en local sous Windows si erreur DataLoader
OPTIMIZER = "adamw"
WEIGHT_DECAY = 1e-4
BALANCE_TRAIN = True   # équilibre les 3 classes du train par suréchantillonnage + augmentation

CLASSES = ["NORMAL", "PNEUMONIA_BACTERIAL", "PNEUMONIA_VIRAL"]   # ordre alphabétique
NUM_CLASSES = 3

STRATEGIES = ["feature_extraction", "partial_ft", "full_ft", "scratch"]
LR = {
    "feature_extraction": 1e-3,
    "partial_ft": 1e-4,
    "full_ft": 1e-5,
    "scratch": 1e-3,       # CNN sans pré-entraînement
}

SPLIT = (0.7, 0.15, 0.15)   # train / val / test,stratifié PAR PATIENT (approximatif)
SPLITS_CSV = "splits/splits.csv"
DATASET = "kmljts/pneumonia-multiclass"
MEAN = [0.485, 0.456, 0.406]    # statistiques ImageNet
STD = [0.229, 0.224, 0.225]