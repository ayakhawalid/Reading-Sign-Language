"""The larger CNNs of the live demo: our own and ResNet-18. Not used in the graded stages."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_SIZE = 64


def resize(x, size):
    """(n, 1, h, h) -> (n, 1, size, size)."""
    if size <= x.shape[-1]:
        return F.interpolate(x, size=(size, size), mode="area")
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


class MultiPool(nn.Module):
    """Max pooling with 2x2, 3x3 and 5x5 windows side by side, all halving the image.

    A 1x1 convolution mixes the three results back to the original number of channels.
    """

    def __init__(self, channels):
        super().__init__()
        self.pools = nn.ModuleList(nn.MaxPool2d(k, stride=2, padding=p) for k, p in ((2, 0), (3, 1), (5, 2)))
        self.mix = nn.Sequential(nn.Conv2d(3 * channels, channels, 1, bias=False), nn.BatchNorm2d(channels), nn.ReLU())

    def forward(self, x):
        return self.mix(torch.cat([pool(x) for pool in self.pools], 1))


def block(n_in, n_out, pooling):
    """Two 3x3 convolutions with batch norm and ReLU, then pooling that halves the image."""
    layers = []
    for a, b in ((n_in, n_out), (n_out, n_out)):
        layers += [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
    return nn.Sequential(*layers, MultiPool(n_out) if pooling == "multi" else nn.MaxPool2d(2))


class DemoCNN(nn.Module):
    """(n, 1, 64, 64) -> 24 logits. Feature maps shrink 64 -> 32 -> 16 -> 8 -> 4.

    pooling "single": 2x2 max pooling, and the average of every final feature map.
    pooling "multi":  several window sizes in every block; the final maps are pooled
                      over the whole image and over its four quarters, so the last
                      layer also knows roughly where a feature was.
    """

    def __init__(self, width=32, pooling="single", dropout=0.3, input_size=INPUT_SIZE):
        super().__init__()
        self.config = {"width": width, "pooling": pooling, "dropout": dropout, "input_size": input_size}
        self.input_size = input_size
        sizes = [1, width, 2 * width, 4 * width, 8 * width]
        self.blocks = nn.Sequential(*(block(a, b, pooling) for a, b in zip(sizes, sizes[1:])))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(8 * width * (6 if pooling == "multi" else 1), 24)

    def forward(self, x):
        x = self.blocks((x - 0.5) / 0.25)
        if self.config["pooling"] == "multi":
            x = torch.cat([x.mean((2, 3)), x.amax((2, 3)), F.adaptive_avg_pool2d(x, 2).flatten(1)], 1)
        else:
            x = x.mean((2, 3))
        return self.fc(self.drop(x))

    def first_maps(self, x):
        """Feature maps after the first convolution and ReLU."""
        return self.blocks[0][:3]((x - 0.5) / 0.25)


class ResNet(nn.Module):
    """ResNet-18 for one grayscale channel and 24 letters.

    pretrained=True starts from the ImageNet weights (1.2 million everyday photos).
    """

    def __init__(self, pretrained=False, input_size=112, dropout=0.3):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        self.config = {"arch": "resnet18", "input_size": input_size, "dropout": dropout}
        self.input_size = input_size
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        # A gray image has three equal colour channels, so the colour weights can be added up.
        conv = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        conv.weight.data = self.net.conv1.weight.data.sum(1, keepdim=True)
        self.net.conv1 = conv
        self.net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, 24))

    def forward(self, x):
        return self.net((x - 0.449) / 0.226)

    def first_maps(self, x):
        """Feature maps after the first convolution and ReLU."""
        return self.net.relu(self.net.bn1(self.net.conv1((x - 0.449) / 0.226)))


def save(model, path):
    torch.save({"config": model.config, "state": {k: v.cpu() for k, v in model.state_dict().items()}}, Path(path))


def load(path, device="cpu"):
    saved = torch.load(Path(path), map_location=device, weights_only=True)
    config = dict(saved["config"])
    model = ResNet(**config) if config.pop("arch", None) == "resnet18" else DemoCNN(**config)
    model.load_state_dict(saved["state"])
    return model.to(device).eval()
