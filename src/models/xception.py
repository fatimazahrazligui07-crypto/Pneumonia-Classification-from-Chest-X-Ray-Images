import timm
import torch.nn as nn

# Blocs dégelés en partial_ft : fin de l'exit flow (équivalent du bloc conv5 de VGG19)
PARTIAL_FT_PREFIXES = ("block12", "conv3", "bn3", "conv4", "bn4", "fc")


def _keep_frozen_bn_in_eval(model):
    """Garde en mode eval les BatchNorm gelées, même quand train.py appelle model.train(True).
    Sans cela, leurs statistiques (moyenne/variance) seraient modifiées alors que
    leurs poids sont censés rester figés."""
    orig_train = model.train

    def train(mode=True):
        orig_train(mode)
        if mode:
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
                    m.eval()
        return model

    model.train = train


def build_xception(num_classes, strategy):
    # Xception original, pré-entraîné sur ImageNet ; nouvelle tête à num_classes sorties
    m = timm.create_model("legacy_xception", pretrained=True, num_classes=num_classes)

    if strategy == "feature_extraction":
        for name, p in m.named_parameters():
            p.requires_grad = name.startswith("fc")            # seule la tête s'entraîne
    elif strategy == "partial_ft":
        for name, p in m.named_parameters():
            p.requires_grad = name.startswith(PARTIAL_FT_PREFIXES)
    elif strategy == "full_ft":
        pass                                                    # tout est entraînable
    else:
        raise ValueError(f"Stratégie non supportée pour Xception : {strategy}")

    _keep_frozen_bn_in_eval(m)
    return m
