import torch.nn as nn
from torchvision import models


def build_vgg19(num_classes, strategy):
    m = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
    m.classifier[6] = nn.Linear(4096, num_classes)      # nouvelle tête

    if strategy == "feature_extraction":      # Mesurer la valeur des convolutions ImageNet sans les modifier
        for p in m.features.parameters():
            p.requires_grad = False                       # seul le classifieur s'entraîne
    elif strategy == "partial_ft":           # Adapter les caractéristiques de haut niveau aux radios
        for p in m.features.parameters():
            p.requires_grad = False
        for p in m.features[28:].parameters():           # dernier bloc convolutif (conv5)
            p.requires_grad = True
    elif strategy == "full_ft":
        pass                                             # tout est entraînable
    else:
        raise ValueError(f"Stratégie non supportée pour VGG19 : {strategy}")
    return m