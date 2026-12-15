"""Potsdam 上的 PyramidMamba-R18，沿用 UNetFormer 的训练与评估设置。"""

import torch
from torch.utils.data import DataLoader

from geoseg.datasets.potsdam_dataset import CLASSES, PotsdamDataset, train_aug, val_aug
from geoseg.losses import UnetFormerLoss
from geoseg.models.PyramidMamba import EfficientPyramidMamba
from tools.utils import Lookahead, process_model_params


max_epoch = 45
classes = CLASSES
num_classes = len(classes)
ignore_index = num_classes
train_batch_size = 8
val_batch_size = 8
lr = 6e-4
weight_decay = 0.01
backbone_lr = 6e-5
backbone_weight_decay = 0.01

weights_name = "pyramidmamba-r18-768crop-e45"
weights_path = f"model_weights/potsdam/{weights_name}"
test_weights_name = weights_name
log_name = f"potsdam/{weights_name}"
monitor = "val_F1"
monitor_mode = "max"
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
pretrained_ckpt_path = None
resume_ckpt_path = None
gpus = "auto"

# train_aug 将 1024 切片裁到 768。验证和测试沿用训练时的池化尺度。
net = EfficientPyramidMamba(
    backbone_name="swsl_resnet18",
    pretrained=False,
    num_classes=num_classes,
    decoder_channels=128,
    last_feat_size=768 // 32,
)

# 使用与基线相同的本地权重。features_only 编码器没有分类头。
state_dict = torch.load(
    "pretrain_weights/resnet18_imagenet.pth", map_location="cpu", weights_only=True
)
state_dict.pop("fc.weight")
state_dict.pop("fc.bias")
net.backbone.load_state_dict(state_dict, strict=True)
del state_dict

loss = UnetFormerLoss(ignore_index=ignore_index).main_loss
use_aux_loss = False

train_dataset = PotsdamDataset(
    data_root="data/potsdam/train", mode="train", mosaic_ratio=0.25, transform=train_aug
)
val_dataset = PotsdamDataset(data_root="data/potsdam/val", transform=val_aug)
test_dataset = PotsdamDataset(data_root="data/potsdam/test", transform=val_aug)

train_loader = DataLoader(
    train_dataset, batch_size=train_batch_size, num_workers=4,
    pin_memory=True, shuffle=True, drop_last=True,
)
val_loader = DataLoader(
    val_dataset, batch_size=val_batch_size, num_workers=4,
    pin_memory=True, shuffle=False, drop_last=False,
)

layerwise_params = {
    "backbone.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay)
}
net_params = process_model_params(net, layerwise_params=layerwise_params)
base_optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
optimizer = Lookahead(base_optimizer)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=15, T_mult=2
)
