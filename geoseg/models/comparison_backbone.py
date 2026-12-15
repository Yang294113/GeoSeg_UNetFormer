"""Load local ImageNet weights without contacting a model registry."""

from pathlib import Path

import timm
import torch


PRETRAIN_DIR = Path(__file__).resolve().parents[2] / "pretrain_weights"
RESNET_WEIGHTS = {
    18: "resnet18_imagenet.pth",
    50: "resnet50-0676ba61.pth",
    101: "resnet101-63fe2227.pth",
}


def load_resnet(backbone, depth):
    path = PRETRAIN_DIR / RESNET_WEIGHTS[depth]
    state = torch.load(path, map_location="cpu", weights_only=True)
    state.pop("fc.weight")
    state.pop("fc.bias")
    backbone.load_state_dict(state, strict=True)
    return backbone


def resnet_encoder(depth):
    backbone = timm.create_model(
        f"resnet{depth}", features_only=True, out_indices=(1, 2, 3, 4),
        output_stride=32, pretrained=False,
    )
    return load_resnet(backbone, depth)
