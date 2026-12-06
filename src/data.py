"""Données : téléchargement, split par patient, prétraitement, augmentation, DataLoaders.

Usage (une seule fois, pour générer splits/splits.csv) :
    python -m src.data
"""
import glob
import hashlib
import os
import re

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src import config as C

EXTS = (".jpg", ".jpeg", ".png")


# --------------------------------------------------------------------------
# Dataset et split
# --------------------------------------------------------------------------
def get_data_root():
    """Télécharge le dataset (mis en cache par kagglehub) et retourne son dossier."""
    import kagglehub
    return kagglehub.dataset_download(C.DATASET)


def patient_id(path):
    """Extrait l'identifiant patient depuis le nom de fichier."""
    name = os.path.basename(path)
    m = re.match(r"person(\d+)_", name)       # pneumonies : person1000_bacteria_2931
    if m:
        return f"P{m.group(1)}"
    m = re.search(r"IM-(\d+)", name)          # normal : IM-0001-0001
    if m:
        return f"N{m.group(1)}"
    return name                               # repli : l'image seule


def build_splits(root, out_csv=C.SPLITS_CSV):
    """Retire les doublons, puis split stratifié PAR PATIENT (~71/14/14)."""
    rows = []
    for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if p.lower().endswith(EXTS):
            with open(p, "rb") as f:
                h = hashlib.md5(f.read()).hexdigest()
            rows.append({"path": os.path.relpath(p, root),
                         "label": os.path.basename(os.path.dirname(p)),
                         "hash": h})
    df = pd.DataFrame(rows)
    print("Images trouvées :", len(df))

    # Doublons exacts : retire les groupes à labels contradictoires, garde 1 copie sinon
    nlab = df.groupby("hash")["label"].nunique()
    df = df[~df["hash"].isin(nlab[nlab > 1].index)]
    df = df.drop_duplicates(subset="hash", keep="first").reset_index(drop=True)
    print("Après suppression des doublons :", len(df))

    df["group"] = df["path"].map(patient_id)
    print("Patients distincts :", df["group"].nunique())

    # Test = 1 fold sur 7 (~14,3 %), puis val = 1 fold sur 6 du reste (~14,3 %)
    s1 = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=C.SEED)
    trval_i, test_i = next(s1.split(df, df["label"], df["group"]))
    trval = df.iloc[trval_i]
    s2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=C.SEED)
    tr_i, va_i = next(s2.split(trval, trval["label"], trval["group"]))

    df["split"] = ""
    df.loc[trval.index[tr_i], "split"] = "train"
    df.loc[trval.index[va_i], "split"] = "val"
    df.loc[df.index[test_i], "split"] = "test"

    # Vérification : aucun patient dans deux splits
    g = {s: set(df[df["split"] == s]["group"]) for s in ["train", "val", "test"]}
    assert not (g["train"] & g["val"] or g["train"] & g["test"] or g["val"] & g["test"])
    print("OK : aucun patient partagé entre les splits")

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df[["path", "label", "split"]].to_csv(out_csv, index=False)
    print(df.groupby(["split", "label"]).size())
    print(df["split"].value_counts(normalize=True).round(3))


# --------------------------------------------------------------------------
# Prétraitement et augmentation (pas de flip horizontal : position du cœur)
# --------------------------------------------------------------------------
train_tf = T.Compose([
    T.Resize((C.IMG_SIZE, C.IMG_SIZE)),
    T.RandomRotation(10),
    T.RandomResizedCrop(C.IMG_SIZE, scale=(0.85, 1.0)),
    T.ColorJitter(brightness=0.2, contrast=0.2),
    T.ToTensor(),
    T.Normalize(C.MEAN, C.STD),
])

eval_tf = T.Compose([
    T.Resize((C.IMG_SIZE, C.IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(C.MEAN, C.STD),
])


class XrayDataset(Dataset):
    def __init__(self, df, root, tf, c2i):
        self.df = df.reset_index(drop=True)
        self.root, self.tf, self.c2i = root, tf, c2i

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(os.path.join(self.root, r["path"])).convert("RGB")  # gris -> 3 canaux
        return self.tf(img), self.c2i[r["label"]]

def balance_train_df(df, seed=C.SEED):
    """Suréchantillonne les classes minoritaires jusqu'à la taille de la plus grande."""
    counts = df["label"].value_counts()
    target = counts.max()
    parts = [df]
    for label, n in counts.items():
        if n < target:
            missing = target - n
            extra = df[df["label"] == label].sample(
                missing, replace=missing > n, random_state=seed)
            parts.append(extra)
    return pd.concat(parts).reset_index(drop=True)

def get_dataloaders(batch_size=C.BATCH_SIZE, root=None, csv=C.SPLITS_CSV):
    """Retourne train_loader, val_loader, test_loader, classes."""
    root = root or get_data_root()
    df = pd.read_csv(csv)
    classes = sorted(df["label"].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    loaders = {}
    for s, tf in [("train", train_tf), ("val", eval_tf), ("test", eval_tf)]:
        d = df[df["split"] == s]
        if s == "train" and C.BALANCE_TRAIN:
           d = balance_train_df(d)
        ds = XrayDataset(d, root, tf, c2i)
        loaders[s] = DataLoader(ds, batch_size, shuffle=(s == "train"),
                                num_workers=C.NUM_WORKERS)
    return loaders["train"], loaders["val"], loaders["test"], classes


def get_class_weights(csv=C.SPLITS_CSV):
    """Poids inverses de la fréquence (train uniquement), ordre alphabétique des classes."""
    df = pd.read_csv(csv)
    counts = df[df["split"] == "train"]["label"].value_counts().sort_index()
    w = counts.sum() / (len(counts) * counts)
    return torch.tensor(w.values, dtype=torch.float)


if __name__ == "__main__":
    build_splits(get_data_root())