import torch.nn as nn


def _block(cin, cout):
    # Conv2d : applique une convolution avec des filtres 3x3
    # cin  : nombre de canaux en entrée
    # cout : nombre de cartes de caractéristiques en sortie
    # padding=1 : conserve les dimensions spatiales avant pooling
    # bias=False : désactive le biais car BatchNorm suit la convolution
    return [nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2)]


class CNNScratch(nn.Module):
    """CNN baseline : 4 blocs conv, entraîné sans poids pré-entraînés."""

    def __init__(self, num_classes):
        super().__init__()
        layers = []
        for cin, cout in [(3, 32), (32, 64), (64, 128), (128, 256)]:
            layers += _block(cin, cout)
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.5),
                                        nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_cnn_scratch(num_classes, strategy):
    if strategy != "scratch":
        raise ValueError("cnn_scratch supporte uniquement la stratégie 'scratch'")
    return CNNScratch(num_classes)