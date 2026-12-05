"""The router of DeMoE (archs/arch_model.py EfficientClassificationHead): from the bottleneck features (before the
middle blocks) to one logit per expert. 1x1 conv to 256 channels, BatchNorm, ReLU, a spatial attention map (1x1 conv,
sigmoid), global average, then a two-layer classifier with BatchNorm. Same module indices as the authors (dropouts
included, inactive in eval mode)."""
import torch.nn as nn


class Router(nn.Module):
    def __init__(self, in_channels, num_classes=5):
        super().__init__()
        self.conv_bottleneck = nn.Sequential(nn.Conv2d(in_channels, 256, kernel_size=1), nn.BatchNorm2d(256),
                                             nn.ReLU(inplace=True), nn.Dropout2d(0.2))
        self.attention = nn.Sequential(nn.Conv2d(256, 1, kernel_size=1), nn.Sigmoid())
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 128), nn.BatchNorm1d(128),
                                        nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        x = self.conv_bottleneck(x)
        return self.classifier(x * self.attention(x))
