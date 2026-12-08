"""Registre des modèles. Chaque étudiante ajoute sa ligne d'import et son entrée."""

from .vgg19 import build_vgg19
from .xception import build_xception
from .coatnet0 import build_coatnet0
from .regnety016 import build_regnety016
from .cnn_scratch import build_cnn_scratch

# from .xception import build_xception

REGISTRY = {
    "vgg19": build_vgg19,
    "xception": build_xception,
    "coatnet0": build_coatnet0,
    "regnety016": build_regnety016,
    "cnn_scratch": build_cnn_scratch,
}


def get_model(name, num_classes, strategy):
    if name not in REGISTRY:
        raise KeyError(
            f"Modèle inconnu : {name}. Disponibles : {list(REGISTRY)}"
        )
    return REGISTRY[name](num_classes, strategy)