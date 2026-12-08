"""Évaluation à partir de results/<model>/<strategy>/predictions.csv (aucun réentraînement).

Usage :
    python -m src.evaluate --model xception
Sorties dans results/<model>/evaluation/ :
    summary.csv, metrics_<strategy>.json, roc_<strategy>.png, cm_<strategy>.png
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize

STRATEGIES = ["feature_extraction", "partial_ft", "full_ft"]


def evaluate(model, strategy, res_dir="results", out_root="results"):
    d = f"{res_dir}/{model}/{strategy}"
    pr = pd.read_csv(f"{d}/predictions.csv")
    info = json.load(open(f"{d}/info.json"))
    classes, k = info["classes"], len(info["classes"])
    y, yp = pr["y_true"].values, pr["y_pred"].values
    P = pr[[f"p_{c}" for c in classes]].values           # probabilités softmax
    out = f"{out_root}/{model}/evaluation"
    os.makedirs(out, exist_ok=True)

    # Métriques par classe et globales
    rep = classification_report(y, yp, labels=list(range(k)), target_names=classes,
                                output_dict=True, zero_division=0)
    Y = label_binarize(y, classes=list(range(k)))
    auc_cls = {c: float(roc_auc_score(Y[:, i], P[:, i])) for i, c in enumerate(classes)}
    auc_macro = float(np.mean(list(auc_cls.values())))     # AUC one-vs-rest, moyenne macro

    metrics = dict(
        model=model, strategy=strategy, n_test=int(len(y)),
        accuracy=float(rep["accuracy"]),
        precision_macro=float(rep["macro avg"]["precision"]),
        recall_macro=float(rep["macro avg"]["recall"]),
        f1_macro=float(rep["macro avg"]["f1-score"]),
        auc_macro_ovr=auc_macro, auc_per_class=auc_cls,
        per_class={c: {m: float(rep[c][m]) for m in ["precision", "recall", "f1-score", "support"]}
                   for c in classes},
        total_params=info["total_params"], trainable_params=info["trainable_params"],
        train_time_sec=info["train_time_sec"],
        best_epoch=info.get("best_epoch"), epochs_run=info.get("epochs_run"),
        stopped_early=info.get("stopped_early"),
    )
    json.dump(metrics, open(f"{out}/metrics_{strategy}.json", "w"), indent=2)

    # Courbes ROC (one-vs-rest)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(Y[:, i], P[:, i])
        ax.plot(fpr, tpr, label=f"{c} (AUC={auc_cls[c]:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC : {model} / {strategy}  (macro AUC={auc_macro:.3f})", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{out}/roc_{strategy}.png", dpi=200)
    plt.close(fig)

    # Matrice de confusion (comptes + pourcentage par ligne)
    cm = confusion_matrix(y, yp, labels=list(range(k)))
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix : {model} / {strategy}", fontsize=9)
    for a in range(k):
        for b in range(k):
            ax.text(b, a, f"{cm[a, b]}\n({cmn[a, b]:.0%})", ha="center", va="center",
                    color="white" if cmn[a, b] > 0.5 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/cm_{strategy}.png", dpi=200)
    plt.close(fig)
    return metrics


def main(model):
    rows = []
    for s in STRATEGIES:
        if not os.path.exists(f"results/{model}/{s}/predictions.csv"):
            print(f"[{s}] predictions.csv absent : ignoré")
            continue
        m = evaluate(model, s)
        row = dict(strategy=s, accuracy=m["accuracy"], precision_macro=m["precision_macro"],
                   recall_macro=m["recall_macro"], f1_macro=m["f1_macro"],
                   auc_macro=m["auc_macro_ovr"])
        for c, v in m["auc_per_class"].items():
            row[f"auc_{c}"] = v
        for c, v in m["per_class"].items():
            row[f"recall_{c}"] = v["recall"]
            row[f"f1_{c}"] = v["f1-score"]
        row.update(params_total=m["total_params"], params_trainable=m["trainable_params"],
                   train_time_sec=m["train_time_sec"], best_epoch=m["best_epoch"],
                   epochs_run=m["epochs_run"], stopped_early=m["stopped_early"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(f"results/{model}/evaluation/summary.csv", index=False)
    print(df.round(4).T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
