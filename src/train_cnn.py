"""Entraînement du CNN scratch avec early stopping (E3).

Usage :
    python -m src.train_cnn --max_epochs 300 --patience 15
Sorties : memes fichiers que train.py (best.pth, history.csv, predictions.csv, info.json)
          + curves.png + confusion_matrix.png
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from src import config as C
from src.data import get_class_weights, get_dataloaders
from src.models import get_model
from src.train import run_epoch

MODEL, STRATEGY = "cnn_scratch", "scratch"


def save_plots(hist, preds, classes, out_dir, best_ep):
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, k, t in [(ax[0], "acc", "Accuracy"), (ax[1], "loss", "Loss")]:
        a.plot(h.epoch, h[f"train_{k}"], label="train")
        a.plot(h.epoch, h[f"val_{k}"], label="val")
        a.axvline(best_ep, color="gray", ls="--", label=f"best epoch ({best_ep})")
        a.set_title(f"{t} - CNN scratch")
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    fig.savefig(f"{out_dir}/curves.png", dpi=150)
    plt.close(fig)

    cm = confusion_matrix(preds["y_true"], preds["y_pred"], labels=range(len(classes)))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(cmap="Blues", xticks_rotation=20)
    plt.title("Confusion matrix (test) - CNN scratch")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/confusion_matrix.png", dpi=150)
    plt.close()


def main(a):
    torch.manual_seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_l, val_l, test_l, classes = get_dataloaders()
    model = get_model(MODEL, len(classes), STRATEGY).to(device)

    loss_fn = nn.CrossEntropyLoss(weight=get_class_weights().to(device))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=C.LR[STRATEGY], weight_decay=C.WEIGHT_DECAY)

    out_dir = f"results/{MODEL}/{STRATEGY}"
    os.makedirs(out_dir, exist_ok=True)
    hist, best_val, best_ep, bad, t0 = [], 0.0, 0, 0, time.time()

    for ep in range(1, a.max_epochs + 1):
        tl, ta = run_epoch(model, train_l, loss_fn, device, opt)
        vl, va = run_epoch(model, val_l, loss_fn, device)
        hist.append(dict(epoch=ep, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va))
        pd.DataFrame(hist).to_csv(f"{out_dir}/history.csv", index=False)
        print(f"ep{ep}/{a.max_epochs}  train {ta:.3f}  val {va:.3f}  (best {best_val:.3f} @ {best_ep})")

        if va > best_val + a.min_delta:
            best_val, best_ep, bad = va, ep, 0
            torch.save(model.state_dict(), f"{out_dir}/best.pth")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"Early stopping : pas d'amélioration depuis {a.patience} epochs")
                break

    train_time = time.time() - t0

    # Test avec le meilleur modèle
    model.load_state_dict(torch.load(f"{out_dir}/best.pth", map_location=device))
    model.eval()
    rows = []
    with torch.no_grad():
        for x, y in test_l:
            p = torch.softmax(model(x.to(device)), 1).cpu()
            for yt, pr in zip(y.tolist(), p):
                rows.append({"y_true": yt, "y_pred": int(pr.argmax()),
                             **{f"p_{c}": float(pr[k]) for k, c in enumerate(classes)}})
    preds = pd.DataFrame(rows)
    preds.to_csv(f"{out_dir}/predictions.csv", index=False)

    info = dict(model=MODEL, strategy=STRATEGY, classes=classes,
                total_params=sum(p.numel() for p in model.parameters()),
                trainable_params=sum(p.numel() for p in params),
                train_time_sec=round(train_time, 1), best_val_acc=best_val,
                best_epoch=best_ep, epochs_run=len(hist), max_epochs=a.max_epochs,
                patience=a.patience, batch_size=C.BATCH_SIZE, lr=C.LR[STRATEGY],
                optimizer=C.OPTIMIZER, weight_decay=C.WEIGHT_DECAY, seed=C.SEED,
                device=device)
    with open(f"{out_dir}/info.json", "w") as f:
        json.dump(info, f, indent=2)

    save_plots(hist, preds, classes, out_dir, best_ep)
    print("Terminé :", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=15, help="epochs sans amélioration avant arrêt")
    ap.add_argument("--min_delta", type=float, default=1e-3)
    main(ap.parse_args())