"""PSPNet-50 adapted from the supplied Caffe prototxt and Zhao et al., CVPR 2017."""

import timm
import torch
from torch import nn
from torch.nn import functional as F

from .comparison_backbone import PRETRAIN_DIR


class PyramidPooling(nn.Module):
    def __init__(self, channels, bins):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.AdaptiveAvgPool2d(size),
                nn.Conv2d(channels, channels // len(bins), 1, bias=False),
                nn.BatchNorm2d(channels // len(bins)),
                nn.ReLU(inplace=True),
            )
            for size in bins
        )

    def forward(self, x):
        features = [x]
        for branch in self.branches:
            features.append(F.interpolate(branch(x), size=x.shape[-2:], mode="bilinear", align_corners=True))
        return torch.cat(features, dim=1)


def _head(channels, width, num_classes, dropout):
    return nn.Sequential(
        nn.Conv2d(channels, width, 3, padding=1, bias=False),
        nn.BatchNorm2d(width),
        nn.ReLU(inplace=True),
        nn.Dropout2d(dropout),
        nn.Conv2d(width, num_classes, 1),
    )


class PSPNet(nn.Module):
    def __init__(self, num_classes=6, bins=(1, 2, 3, 6), dropout=0.1):
        super().__init__()
        # Three 3x3 stem convolutions with 64, 64, 128 channels.
        self.backbone = timm.create_model(
            "resnet50s", pretrained=False, features_only=True, out_indices=(3, 4), output_stride=8
        )
        state = torch.load(PRETRAIN_DIR / "gluon_resnet50_v1s-1762acc0.pth",
                           map_location="cpu", weights_only=True)
        state.pop("fc.weight")
        state.pop("fc.bias")
        self.backbone.load_state_dict(state, strict=True)
        # Apply the full stage dilation to the first bottleneck too.
        for stage, rate in ((self.backbone.layer3, 2), (self.backbone.layer4, 4)):
            for block in stage:
                block.conv2.dilation = block.conv2.padding = (rate, rate)
        self.ppm = PyramidPooling(2048, bins)
        self.classifier = _head(2048 + len(bins) * (2048 // len(bins)), 512, num_classes, dropout)
        self.aux = _head(1024, 256, num_classes, dropout)

    def forward(self, x):
        res4, res5 = self.backbone(x)
        logits = self.classifier(self.ppm(res5))
        main = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=True)
        if self.training:
            aux = F.interpolate(self.aux(res4), size=x.shape[-2:], mode="bilinear", align_corners=True)
            return main, aux
        return main
