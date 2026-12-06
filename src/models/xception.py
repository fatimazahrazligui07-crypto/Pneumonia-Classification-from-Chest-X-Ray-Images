# Xception pour le projet (interface identique à build_vgg19(num_classes, strategy)).
import timm
import torch.nn as nn

# True : les BatchNorm gelées restent en mode eval (leurs statistiques ne sont pas mises à jour).
# False : comportement par défaut de train.py (model.train(True) remet toutes les BN en apprentissage).
FREEZE_BN = True

# Blocs dégelés en partial_ft : fin de l'exit flow (équivalent du bloc conv5 de VGG19)
PARTIAL_FT_PREFIXES = ("block12", "conv3", "bn3", "conv4", "bn4", "fc")


def _keep_frozen_bn_in_eval(model):
    # train.py appelle model.train(True) à chaque époque : on surcharge train() pour remettre
    # en eval les BatchNorm dont tous les paramètres sont gelés.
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

    if FREEZE_BN:
        _keep_frozen_bn_in_eval(m)
    return m
