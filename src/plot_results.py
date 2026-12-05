"""Courbes d'apprentissage, matrice de confusion, ROC et rapport de classification
à partir de results/<modèle>/<stratégie>/ (history.csv, predictions.csv, info.json).

Usage (depuis la racine du projet, sans GPU) :
    python -m src.plot_results --model vgg19                       # toutes ses stratégies + comparaison
    python -m src.plot_results --model vgg19 --strategy full_ft    # une seule stratégie
    python -m src.plot_results --model all                         # tous les modèles présents dans results/

Fichiers produits dans results/<modèle>/<stratégie>/ :
    curves.png, confusion_matrix.png, roc.png, classification_report.txt
et dans results/<modèle>/ : compare_strategies.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, auc, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize

STRATEGIES = ["feature_extraction", "partial_ft", "full_ft"]
ALL_STRATEGIES = STRATEGIES + ["scratch"]


def available_strategies(model):
    """Stratégies pour lesquelles des résultats existent, dans un ordre stable."""
    base = f"results/{model}"
    found = [s for s in ALL_STRATEGIES if os.path.exists(f"{base}/{s}/predictions.csv")]
    return found


def available_models():
    return sorted(m for m in os.listdir("results")
                  if os.path.isdir(f"results/{m}") and available_strategies(m))
NICE = {"NORMAL": "Normal", "PNEUMONIA_BACTERIAL": "Bacterial pneumonia",
        "PNEUMONIA_VIRAL": "Viral pneumonia"}


def load(d):
    info = json.load(open(f"{d}/info.json"))
    hist = pd.read_csv(f"{d}/history.csv")
    pred = pd.read_csv(f"{d}/predictions.csv")
    classes = info["classes"]
    return info, hist, pred, classes


def plot_curves(d, title):
    """Loss et accuracy (train / validation) par époque."""
    info, h, _, _ = load(d)
    best = int(info.get("best_epoch") or h.loc[h.val_acc.idxmax(), "epoch"])
    stopped = bool(info.get("stopped_early", False))
    if stopped:
        title += f" (early stopping at epoch {int(h.epoch.iloc[-1])})"
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, (col, lab) in zip(ax, [("loss", "Loss"), ("acc", "Accuracy")]):
        a.plot(h.epoch, h[f"train_{col}"], marker="o", ms=3, label="Train")
        a.plot(h.epoch, h[f"val_{col}"], marker="o", ms=3, label="Validation")
        a.axvline(best, color="gray", ls="--", lw=1, label=f"Best epoch ({best})")
        a.set_xlabel("Epoch"); a.set_ylabel(lab); a.grid(alpha=0.3); a.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(f"{d}/curves.png", dpi=200)
    plt.close(fig)


def plot_confusion(d, title):
    """Matrice de confusion : effectifs et proportions par classe réelle."""
    _, _, p, classes = load(d)
    names = [NICE.get(c, c) for c in classes]
    labels = list(range(len(classes)))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        p.y_true, p.y_pred, labels=labels, display_labels=names, ax=ax[0],
        cmap="Blues", colorbar=False, xticks_rotation=20)
    ax[0].set_title("Counts")
    ConfusionMatrixDisplay.from_predictions(
        p.y_true, p.y_pred, labels=labels, display_labels=names, ax=ax[1],
        cmap="Blues", colorbar=False, normalize="true", values_format=".2f",
        xticks_rotation=20)
    ax[1].set_title("Normalized by true class")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(f"{d}/confusion_matrix.png", dpi=200)
    plt.close(fig)


def plot_roc(d, title):
    """Courbes ROC un-contre-tous pour chaque classe + AUC macro."""
    _, _, p, classes = load(d)
    y = label_binarize(p.y_true, classes=list(range(len(classes))))
    probs = p[[f"p_{c}" for c in classes]].values
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(y[:, k], probs[:, k])
        ax.plot(fpr, tpr, label=f"{NICE.get(c, c)} (AUC = {auc(fpr, tpr):.3f})")
    macro = roc_auc_score(y, probs, average="macro")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"{title}\nmacro AUC = {macro:.3f}")
    ax.grid(alpha=0.3); ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{d}/roc.png", dpi=200)
    plt.close(fig)
    return macro


def write_report(d):
    """Accuracy, precision, recall, F1 par classe et en moyenne (sur le test)."""
    _, _, p, classes = load(d)
    txt = classification_report(p.y_true, p.y_pred, target_names=classes, digits=4)
    open(f"{d}/classification_report.txt", "w").write(txt)
    return txt


def plot_compare(model, strategies):
    """Compare la validation des stratégies d'un même modèle."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for s in strategies:
        d = f"results/{model}/{s}"
        if not os.path.exists(f"{d}/history.csv"):
            continue
        h = pd.read_csv(f"{d}/history.csv")
        ax[0].plot(h.epoch, h.val_loss, marker="o", ms=3, label=s)
        ax[1].plot(h.epoch, h.val_acc, marker="o", ms=3, label=s)
    for a, lab in zip(ax, ["Validation loss", "Validation accuracy"]):
        a.set_xlabel("Epoch"); a.set_ylabel(lab); a.grid(alpha=0.3); a.legend()
    fig.suptitle(f"{model}: comparison of transfer strategies")
    fig.tight_layout()
    fig.savefig(f"results/{model}/compare_strategies.png", dpi=200)
    plt.close(fig)


def run_model(model, strategy=None):
    strategies = [strategy] if strategy else available_strategies(model)
    if not strategies:
        print(f"[ignoré] {model} : aucun résultat dans results/{model}/")
        return
    for s in strategies:
        d = f"results/{model}/{s}"
        if not os.path.exists(f"{d}/predictions.csv"):
            print(f"[ignoré] {d} : résultats absents")
            continue
        title = f"{model} - {s}"
        plot_curves(d, title)
        plot_confusion(d, title)
        macro = plot_roc(d, title)
        info = json.load(open(f"{d}/info.json"))
        print(f"\n=== {title}  (n_test = {len(pd.read_csv(f'{d}/predictions.csv'))}, "
              f"macro AUC = {macro:.3f}, époques = {info.get('epochs_run', '?')}, "
              f"meilleure = {info.get('best_epoch', '?')})")
        print(write_report(d))
    if not strategy:
        plot_compare(model, strategies)


def main(a):
    models = available_models() if a.model == "all" else [a.model]
    for m in models:
        run_model(m, a.strategy)
    print("Terminé.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--strategy", choices=ALL_STRATEGIES, default=None)
    main(ap.parse_args())