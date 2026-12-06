import timm


def build_regnety016(num_classes, strategy):
    m = timm.create_model("regnety_016", pretrained=True, num_classes=num_classes)

    if strategy == "full_ft":
        return m                                  # tout est entraînable

    for p in m.parameters():
        p.requires_grad = False
    for p in m.head.parameters():                 # nouvelle tête (toujours entraînée)
        p.requires_grad = True
    if strategy == "partial_ft":
        for p in m.s4.parameters():               # dernier stage convolutif
            p.requires_grad = True
    elif strategy != "feature_extraction":
        raise ValueError(f"Stratégie non supportée pour RegNetY-016 : {strategy}")
    return m