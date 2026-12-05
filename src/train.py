"""Boucle d'entraînement commune à tous les modèles.

Arrêt anticipé (early stopping) : l'entraînement s'arrête quand l'accuracy de validation
ne progresse plus de C.MIN_DELTA pendant C.PATIENCE époques consécutives.
C.EPOCHS est alors le nombre MAXIMUM d'époques.

Équilibrage : si C.BALANCE_TRAIN est True, le train est équilibré dans data.py
(suréchantillonnage) et la loss n'est donc PAS pondérée.

Usage :
    python -m src.train --model vgg19 --strategy feature_extraction
    python -m src.train --model vgg19 --strategy full_ft --max_batches 2 --epochs 1   # test rapide
"""
import argparse
import json
import os
import time

import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from src import config as C
from src.data import get_class_weights, get_dataloaders
from src.models import get_model


class EarlyStopping:
    """Suit la meilleure accuracy de validation et décide quand s'arrêter."""

    def __init__(self, patience, min_delta):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.best_epoch, self.bad = -1.0, 0, 0

    def step(self, value, epoch):
        """Retourne True si 'value' améliore le meilleur score d'au moins min_delta."""
        if value > self.best + self.min_delta:
            self.best, self.best_epoch, self.bad = value, epoch, 0
            return True
        self.bad += 1
        return False

    @property
    def should_stop(self):
        return self.bad >= self.patience


def run_epoch(model, loader, loss_fn, device, opt=None, max_batches=None):
    train = opt is not None
    model.train(train)
    tot_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for i, (x, y) in enumerate(tqdm(loader, leave=False)):
            if max_batches and i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return tot_loss / n, correct / n


def main(a):
    torch.manual_seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = a.epochs or C.EPOCHS

    train_l, val_l, test_l, classes = get_dataloaders()
    model = get_model(a.model, len(classes), a.strategy).to(device)

    # MODIFIÉ : train équilibré -> loss non pondérée ; sinon loss pondérée (ancien mode)
    if C.BALANCE_TRAIN:
        loss_fn = nn.CrossEntropyLoss()
    else:
        loss_fn = nn.CrossEntropyLoss(weight=get_class_weights().to(device))
    print(f"Équilibrage du train : {C.BALANCE_TRAIN} | "
          f"loss {'non pondérée' if C.BALANCE_TRAIN else 'pondérée'} | "
          f"images d'entraînement : {len(train_l.dataset)}")      # MODIFIÉ

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=C.LR[a.strategy], weight_decay=C.WEIGHT_DECAY)

    # Mode test rapide (--max_batches) : écrit dans results_test/ pour ne jamais
    # polluer ni bloquer les vrais résultats de results/
    root = "results_test" if a.max_batches else "results"
    if a.max_batches:
        print(f"[MODE TEST] entraînement limité à {a.max_batches} batches par époque "
              f"(validation et test complets) -> sortie dans {root}/ "
              "(résultats non représentatifs)")
    out_dir = f"{root}/{a.model}/{a.strategy}"
    os.makedirs(out_dir, exist_ok=True)
    hist, t0 = [], time.time()
    es = EarlyStopping(C.PATIENCE, C.MIN_DELTA)
    stopped_early = False

    for ep in range(epochs):
        tl, ta = run_epoch(model, train_l, loss_fn, device, opt, a.max_batches)
        vl, va = run_epoch(model, val_l, loss_fn, device, None, None)   # validation complète
        hist.append(dict(epoch=ep + 1, train_loss=tl, train_acc=ta,
                         val_loss=vl, val_acc=va))
        improved = es.step(va, ep + 1)
        print(f"ep{ep + 1}/{epochs}  train {ta:.3f}  val {va:.3f}  "
              f"(best {es.best:.3f} @ ep{es.best_epoch}, patience {es.bad}/{es.patience})")
        if improved:                            # meilleur modèle sur la validation
            torch.save(model.state_dict(), f"{out_dir}/best.pth")
        pd.DataFrame(hist).to_csv(f"{out_dir}/history.csv", index=False)
        if es.should_stop:
            stopped_early = True
            print(f"Early stopping à l'époque {ep + 1} : pas d'amélioration depuis "
                  f"{es.patience} époques (meilleure époque : {es.best_epoch})")
            break

    train_time = time.time() - t0

    # Prédictions sur le test avec le meilleur modèle
    model.load_state_dict(torch.load(f"{out_dir}/best.pth", map_location=device))
    model.eval()
    rows = []
    with torch.no_grad():
        for x, y in test_l:                     # test complet
            p = torch.softmax(model(x.to(device)), 1).cpu()
            for yt, pr in zip(y.tolist(), p):
                rows.append({"y_true": yt, "y_pred": int(pr.argmax()),
                             **{f"p_{c}": float(pr[k]) for k, c in enumerate(classes)}})
    pd.DataFrame(rows).to_csv(f"{out_dir}/predictions.csv", index=False)

    info = dict(model=a.model, strategy=a.strategy, classes=classes,
                total_params=sum(p.numel() for p in model.parameters()),
                trainable_params=sum(p.numel() for p in params),
                train_time_sec=round(train_time, 1), best_val_acc=es.best,
                best_epoch=es.best_epoch, epochs_run=len(hist),
                stopped_early=stopped_early, patience=C.PATIENCE,
                min_delta=C.MIN_DELTA, epochs=epochs, batch_size=C.BATCH_SIZE, lr=C.LR[a.strategy],
                optimizer=C.OPTIMIZER, weight_decay=C.WEIGHT_DECAY, seed=C.SEED,
                balance_train=C.BALANCE_TRAIN,                              # MODIFIÉ
                n_train_images=len(train_l.dataset),                        # MODIFIÉ
                device=device)
    with open(f"{out_dir}/info.json", "w") as f:
        json.dump(info, f, indent=2)
    print("Terminé :", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--strategy", required=True, choices=C.STRATEGIES)
    ap.add_argument("--epochs", type=int, default=None, help="nombre max d'époques (par défaut : config.EPOCHS)")
    ap.add_argument("--max_batches", type=int, default=None, help="TEST RAPIDE : limite l'ENTRAÎNEMENT à N batches par époque, sortie dans results_test/")
    main(ap.parse_args())