
import timm


def build_coatnet0(num_classes, strategy):
    """
    Construit CoAtNet-0 pour la classification des radiographies.

    Args:
        num_classes: nombre de classes à prédire.
        strategy: stratégie d'entraînement.

    Returns:
        Modèle CoAtNet-0 prêt pour l'entraînement.
    """

    supported_strategies = [
        "feature_extraction",
        "partial_ft",
        "full_ft",
        "scratch",
    ]

    if strategy not in supported_strategies:
        raise ValueError(
            f"Stratégie non supportée pour CoAtNet-0 : {strategy}"
        )

    # En scratch, on n'utilise pas de poids pré-entraînés.
    pretrained = strategy != "scratch"

    model = timm.create_model(
        "coatnet_0_rw_224.sw_in1k",
        pretrained=pretrained,
        num_classes=num_classes,
    )

    # 1. Feature Extraction :
    # On entraîne uniquement la tête de classification.
    if strategy == "feature_extraction":
        for param in model.parameters():
            param.requires_grad = False

        for param in model.get_classifier().parameters():
            param.requires_grad = True

    # 2. Partial Fine-Tuning :
    # On entraîne le dernier stage Transformer,
    # la normalisation finale et le classifieur.
    elif strategy == "partial_ft":
        for param in model.parameters():
            param.requires_grad = False

        for param in model.stages[3].parameters():
            param.requires_grad = True

        for param in model.norm.parameters():
            param.requires_grad = True

        for param in model.get_classifier().parameters():
            param.requires_grad = True

    # 3. Full Fine-Tuning :
    # Toutes les couches sont entraînables.
    elif strategy == "full_ft":
        for param in model.parameters():
            param.requires_grad = True

    # 4. Scratch :
    # Modèle initialisé sans poids pré-entraînés.
    elif strategy == "scratch":
        for param in model.parameters():
            param.requires_grad = True

    return model
