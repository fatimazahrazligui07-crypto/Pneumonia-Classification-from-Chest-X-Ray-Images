"""Grad-CAM générique (hooks PyTorch) pour tous les modèles du registre.

Usage :
    python -m src.gradcam --model xception --strategy full_ft --n 3
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src import config as C
from src.data import eval_tf, get_data_root
from src.models import get_model


class GradCAM:
    def __init__(self, model, layer):
        self.model = model.eval()
        self.acts, self.grads = None, None
        layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out.detach().clone()
        out.register_hook(lambda g: setattr(self, "grads", g.detach()))

    def __call__(self, x, class_idx=None):
        x = x.clone().requires_grad_(True)    # nécessaire si les premières couches sont gelées
        self.model.zero_grad()
        out = self.model(x)
        if class_idx is None:
            class_idx = out.argmax(1)
        out[torch.arange(len(x)), class_idx].sum().backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam - cam.amin(dim=(2, 3), keepdim=True)
        cam = cam / (cam.amax(dim=(2, 3), keepdim=True) + 1e-8)
        return cam[:, 0].cpu().numpy(), out.detach().softmax(1).cpu()


def target_layer(name, model):
    """Dernière couche spatiale (sortie 4D) de chaque modèle."""
    if name == "vgg19":
        return model.features[-1]
    if name == "regnety016":
        return model.s4
    if name == "cnn_scratch":
        return model.features[-1]
    if name == "coatnet0":
        return model.stages[-1]
    if name == "xception":
        return model.act4
    # xception (ou autre) : dernière Conv2d, à vérifier avec print(model)
    return [m for m in model.modules() if isinstance(m, nn.Conv2d)][-1]


def denorm(x):
    m = torch.tensor(C.MEAN).view(3, 1, 1)
    s = torch.tensor(C.STD).view(3, 1, 1)
    return (x.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


def main(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(C.SPLITS_CSV)
    classes = sorted(df["label"].unique())
    root = a.root or get_data_root()

    model = get_model(a.model, len(classes), a.strategy)
    ckpt = f"results/{a.model}/{a.strategy}/best.pth"
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device).eval()
    
    # Résoudre les couches ReLU in-place qui posent problème pour les gradients
    for mod in model.modules():
        if isinstance(mod, nn.ReLU):
            mod.inplace = False
            
    cam = GradCAM(model, target_layer(a.model, model))

    # Mêmes images pour tous les modèles (seed fixe, split test)
    test = df[df["split"] == "test"]
    sample = test.groupby("label", group_keys=False).sample(n=a.n, random_state=C.SEED)

    out_dir = f"results/gradcam/{a.model}/{a.strategy}"
    os.makedirs(out_dir, exist_ok=True)
    for i, r in enumerate(sample.itertuples()):
        img = Image.open(os.path.join(root, r.path)).convert("RGB")
        x = eval_tf(img).unsqueeze(0).to(device)
        heat, prob = cam(x)
        pred = int(prob.argmax())
        fig, ax = plt.subplots(1, 2, figsize=(7, 3.6))
        ax[0].imshow(denorm(x[0]))
        ax[0].set_title(f"true: {r.label}", fontsize=8)
        ax[1].imshow(denorm(x[0]))
        ax[1].imshow(heat[0], cmap="jet", alpha=0.45)
        ax[1].set_title(f"pred: {classes[pred]} ({prob[0, pred]:.2f})", fontsize=8)
        for t in ax:
            t.axis("off")
        fig.tight_layout()
        fig.savefig(f"{out_dir}/{r.label}_{i}.png", dpi=150)
        plt.close(fig)
    print("Grad-CAM sauvegardé :", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--strategy", required=True, choices=C.STRATEGIES)
    ap.add_argument("--n", type=int, default=3, help="images par classe")
    ap.add_argument("--root", default=None, help="chemin local du dataset (optionnel)")
    main(ap.parse_args())
