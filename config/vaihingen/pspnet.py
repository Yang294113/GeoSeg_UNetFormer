"""Vaihingen 上的 PSPNet 对比实验。"""

from functools import partial

import torch
from torch.utils.data import DataLoader

from geoseg.datasets.vaihingen_dataset import CLASSES, VaihingenDataset, train_aug, val_aug
from geoseg.losses.comparison import PSPNetLoss
from geoseg.models.PSPNet import PSPNet


# 训练参数
dataset_name = "vaihingen"
classes = CLASSES
num_classes = len(classes)
ignore_index = num_classes
max_epoch = 45
crop_size = 768
train_batch_size = 8
val_batch_size = 8
num_workers = 4
mosaic_ratio = 0.25
lr = 0.1
weight_decay = 1e-4
backbone_lr = 0.1 * lr
backbone_weight_decay = weight_decay
momentum = 0.9
power = 0.9
aux_weight = 0.4
scheduler_interval = "step"

# 权重和日志
weights_name = f"pspnet-r50s-os8-{crop_size}crop-e{max_epoch}"
weights_path = f"model_weights/vaihingen/{weights_name}"
test_weights_name = weights_name
log_name = f"vaihingen/{weights_name}"
monitor = "val_F1"
monitor_mode = "max"
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
pretrained_ckpt_path = None
resume_ckpt_path = None
gpus = "auto"

# 模型内部从 pretrain_weights 加载本地预训练权重。
net = PSPNet(
    num_classes=num_classes, bins=(1, 2, 3, 6), dropout=0.1,
)
loss = PSPNetLoss(ignore_index=ignore_index, aux_weight=aux_weight)
use_aux_loss = True

# 数据划分和增强
train_dataset = VaihingenDataset(
    data_root="data/vaihingen/train", mode="train", mosaic_ratio=mosaic_ratio,
    transform=partial(train_aug, crop_size=crop_size),
)
# 沿用 Vaihingen 基线，使用 test 划分验证。
val_dataset = VaihingenDataset(data_root="data/vaihingen/test", transform=val_aug)
test_dataset = VaihingenDataset(data_root="data/vaihingen/test", transform=val_aug)

train_loader = DataLoader(
    train_dataset, batch_size=train_batch_size, num_workers=num_workers,
    pin_memory=True, shuffle=True, drop_last=True,
)
val_loader = DataLoader(
    val_dataset, batch_size=val_batch_size, num_workers=num_workers,
    pin_memory=True, shuffle=False, drop_last=False,
)

# 主干和分割头使用不同学习率。
net_params = [
    dict(params=net.backbone.parameters(), lr=backbone_lr, weight_decay=backbone_weight_decay),
    dict(params=net.classifier.parameters(), lr=lr),
    dict(params=net.ppm.parameters(), lr=lr),
    dict(params=net.aux.parameters(), lr=lr),
]

optimizer = torch.optim.SGD(
    net_params, lr=lr, momentum=momentum, weight_decay=weight_decay,
)
# 单卡步数估计，训练入口会根据 Lightning 实际优化步数更新。
total_steps = max_epoch * max(1, len(train_loader))
lr_scheduler = torch.optim.lr_scheduler.PolynomialLR(
    optimizer, total_iters=total_steps, power=power,
)
