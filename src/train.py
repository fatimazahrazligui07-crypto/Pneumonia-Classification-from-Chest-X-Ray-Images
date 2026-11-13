"""Boucle d'entraînement commune à tous les modèles.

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

    loss_fn = nn.CrossEntropyLoss(weight=get_class_weights().to(device))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=C.LR[a.strategy], weight_decay=C.WEIGHT_DECAY)

    out_dir = f"results/{a.model}/{a.strategy}"
    os.makedirs(out_dir, exist_ok=True)
    hist, best_val, t0 = [], 0.0, time.time()

    for ep in range(epochs):
        tl, ta = run_epoch(model, train_l, loss_fn, device, opt, a.max_batches)
        vl, va = run_epoch(model, val_l, loss_fn, device, None, a.max_batches)
        hist.append(dict(epoch=ep + 1, train_loss=tl, train_acc=ta,
                         val_loss=vl, val_acc=va))
        print(f"ep{ep + 1}/{epochs}  train {ta:.3f}  val {va:.3f}")
        if va > best_val:                       # meilleur modèle sur la validation
            best_val = va
            torch.save(model.state_dict(), f"{out_dir}/best.pth")
        pd.DataFrame(hist).to_csv(f"{out_dir}/history.csv", index=False)

    train_time = time.time() - t0

    # Prédictions sur le test avec le meilleur modèle
    model.load_state_dict(torch.load(f"{out_dir}/best.pth", map_location=device))
    model.eval()
    rows = []
    with torch.no_grad():
        for i, (x, y) in enumerate(test_l):
            if a.max_batches and i >= a.max_batches:
                break
            p = torch.softmax(model(x.to(device)), 1).cpu()
            for yt, pr in zip(y.tolist(), p):
                rows.append({"y_true": yt, "y_pred": int(pr.argmax()),
                             **{f"p_{c}": float(pr[k]) for k, c in enumerate(classes)}})
    pd.DataFrame(rows).to_csv(f"{out_dir}/predictions.csv", index=False)

    info = dict(model=a.model, strategy=a.strategy, classes=classes,
                total_params=sum(p.numel() for p in model.parameters()),
                trainable_params=sum(p.numel() for p in params),
                train_time_sec=round(train_time, 1), best_val_acc=best_val,
                epochs=epochs, batch_size=C.BATCH_SIZE, lr=C.LR[a.strategy],
                optimizer=C.OPTIMIZER, weight_decay=C.WEIGHT_DECAY, seed=C.SEED,
                device=device)
    with open(f"{out_dir}/info.json", "w") as f:
        json.dump(info, f, indent=2)
    print("Terminé :", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--strategy", required=True, choices=C.STRATEGIES)
    ap.add_argument("--epochs", type=int, default=None, help="test rapide uniquement")
    ap.add_argument("--max_batches", type=int, default=None, help="test rapide uniquement")
    main(ap.parse_args())