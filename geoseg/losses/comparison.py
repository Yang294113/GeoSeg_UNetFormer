"""ISPRS-compatible cross entropy and EaNet's differentiable edge-aware loss."""

import torch
from torch import nn
from torch.nn import functional as F


class SegmentationCE(nn.CrossEntropyLoss):
    """Unweighted pixel mean, returning a differentiable zero on all-padding batches."""

    def __init__(self, ignore_index):
        super().__init__(ignore_index=ignore_index, reduction="sum")

    def forward(self, logits, target):
        count = (target != self.ignore_index).sum().clamp_min(1)
        return super().forward(logits, target) / count


class EaNetLoss(nn.Module):
    """EaNet equations 7–10, using the radius-one Laplacian from EaNet-master/loss.py."""

    def __init__(self, ignore_index, alpha=1.0, beta=0.5):
        super().__init__()
        self.ce = SegmentationCE(ignore_index)
        self.alpha = alpha
        self.beta = beta
        kernel = torch.ones(1, 1, 3, 3)
        kernel[0, 0, 1, 1] = -8
        self.register_buffer("laplacian", kernel, persistent=False)

    def forward(self, logits, target):
        semantic = self.ce(logits, target)
        channels = logits.shape[1]
        probs = logits.float().softmax(dim=1)
        gradient = F.conv2d(
            probs, self.laplacian.expand(channels, 1, 3, 3), padding=1, groups=channels
        )
        energy = gradient.square().sum(dim=1, keepdim=True)
        pred = energy / (energy + self.alpha)

        # Do not create artificial boundaries or gradients around GeoSeg padding.
        labels = target.unsqueeze(1)
        invalid = (labels == self.ce.ignore_index).float()
        valid = F.max_pool2d(invalid, 3, stride=1, padding=1) == 0
        edges = F.conv2d(labels.float(), self.laplacian, padding=1) != 0
        truth = (edges & valid).float()
        pred = pred * valid

        # The released BinaryDiceLoss sums per-image losses with smoothing 1.
        dims = (1, 2, 3)
        numerator = 2 * (pred * truth).sum(dims) + 1
        denominator = (pred.square() + truth.square()).sum(dims) + 1
        return semantic + self.beta * (1 - numerator / denominator).sum()


class PSPNetLoss(nn.Module):
    """PSPNet deep supervision during training and main CE during evaluation."""

    def __init__(self, ignore_index, aux_weight=0.4):
        super().__init__()
        self.ce = SegmentationCE(ignore_index)
        self.aux_weight = aux_weight

    def forward(self, logits, target):
        if isinstance(logits, tuple):
            main, aux = logits
            return self.ce(main, target) + self.aux_weight * self.ce(aux, target)
        return self.ce(logits, target)
