import timm
# timm est une bibliothèque qui propose plusieurs architectures
# de Deep Learning pré-entraînées, comme RegNet, ResNet, EfficientNet...

def build_regnety016(num_classes, strategy):
     # Charge l'architecture RegNetY-016 avec des poids pré-entraînés
    # pretrained=True : récupère les poids appris sur ImageNet
    # num_classes : adapte la dernière couche au nombre de classes
    # de notre problème (exemple : Normal et Pneumonia)
    m = timm.create_model("regnety_016", pretrained=True, num_classes=num_classes)

    if strategy == "full_ft":
        p.requires_grad = False
    for p in m.head.parameters():                 # nouvelle tête
        p.requires_grad = True
    if strategy == "partial_ft":
        for p in m.s4.parameters():               # dernier stage convolutif
            p.requires_grad = True
    elif strategy != "feature_extraction":
        raise ValueError(f"Stratégie non supportée pour RegNetY-016 : {strategy}")
    return m