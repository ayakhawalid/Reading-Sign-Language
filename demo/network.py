"""The larger CNN of the live demo. Not used in the graded stages."""

from pathlib import Path

import torch
import torch.nn as nn

INPUT_SIZE = 64


def block(n_in, n_out):
    """Two 3x3 convolutions with batch norm and ReLU, then 2x2 max pooling."""
    layers = []
    for a, b in ((n_in, n_out), (n_out, n_out)):
        layers += [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
    return nn.Sequential(*layers, nn.MaxPool2d(2))


class DemoCNN(nn.Module):
    """(n, 1, 64, 64) -> 24 logits. Feature maps shrink 64 -> 32 -> 16 -> 8 -> 4."""

    def __init__(self, width=32, dropout=0.3):
        super().__init__()
        self.blocks = nn.Sequential(block(1, width), block(width, 2 * width),
                                    block(2 * width, 4 * width), block(4 * width, 8 * width))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(8 * width, 24)

    def forward(self, x):
        x = self.blocks((x - 0.5) / 0.25).mean((2, 3))
        return self.fc(self.drop(x))

    def first_maps(self, x):
        """Feature maps after the first convolution and ReLU."""
        return self.blocks[0][:3]((x - 0.5) / 0.25)


def load(path, device="cpu"):
    model = DemoCNN()
    model.load_state_dict(torch.load(Path(path), map_location=device, weights_only=True))
    return model.to(device).eval()
