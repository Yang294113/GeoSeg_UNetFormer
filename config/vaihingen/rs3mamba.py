"""Vaihingen 上的 RS3Mamba 对比实验。"""

from functools import partial

import torch
from torch.utils.data import DataLoader

from geoseg.datasets.vaihingen_dataset import CLASSES, VaihingenDataset, train_aug, val_aug
from geoseg.losses.comparison import SegmentationCE
from geoseg.models.RS3Mamba import RS3Mamba


# 训练参数
dataset_name = "vaihingen"
classes = CLASSES
num_classes = len(classes)
ignore_index = num_classes
max_epoch = 45
crop_size = 768
train_batch_size = 10
val_batch_size = 8
num_workers = 4
mosaic_ratio = 0.25
lr = 0.01
weight_decay = 5e-4
backbone_lr = lr
backbone_weight_decay = weight_decay
momentum = 0.9
milestones = [25, 35, 45]
gamma = 0.1
scheduler_interval = "epoch"

# 权重和日志
weights_name = f"rs3mamba-r18-v2-{crop_size}crop-e{max_epoch}"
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
net = RS3Mamba(
    num_classes=num_classes, decode_channels=64, dropout=0.1, window_size=8, use_checkpoint=True,
)
loss = SegmentationCE(ignore_index=ignore_index)
use_aux_loss = False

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

# 默认保持原有单参数组，单独调整主干学习率或衰减时再分组。
net_params = list(net.parameters())
if backbone_lr != lr or backbone_weight_decay != weight_decay:
    prefixes = ("backbone.", "vssm_encoder.")
    net_params = [
        dict(params=[p for n, p in net.named_parameters() if n.startswith(prefixes)],
             lr=backbone_lr, weight_decay=backbone_weight_decay),
        dict(params=[p for n, p in net.named_parameters() if not n.startswith(prefixes)]),
    ]

optimizer = torch.optim.SGD(
    net_params, lr=lr, momentum=momentum, weight_decay=weight_decay,
)
# 原训练脚本在轮初调度，Lightning 在轮末调度，初始化到第 1 轮以对齐。
for group in optimizer.param_groups:
    group["initial_lr"] = group["lr"]
lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
    optimizer, milestones=milestones, gamma=gamma, last_epoch=0,
)
