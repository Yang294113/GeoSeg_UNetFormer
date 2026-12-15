"""Vaihingen 上的 EaNet 对比实验。"""

from functools import partial

import torch
from torch.utils.data import DataLoader

from geoseg.datasets.vaihingen_dataset import CLASSES, VaihingenDataset, train_aug, val_aug
from geoseg.losses.comparison import EaNetLoss
from geoseg.models.EaNet import EaNet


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
power = 0.9
alpha = 1.0
beta = 0.5
scheduler_interval = "step"

# 权重和日志
weights_name = f"eanet-r101-v2-{crop_size}crop-e{max_epoch}"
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
net = EaNet(
    num_classes=num_classes, backbone_depth=101,
)
loss = EaNetLoss(ignore_index=ignore_index, alpha=alpha, beta=beta)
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
    prefixes = ("backbone.",)
    net_params = [
        dict(params=[p for n, p in net.named_parameters() if n.startswith(prefixes)],
             lr=backbone_lr, weight_decay=backbone_weight_decay),
        dict(params=[p for n, p in net.named_parameters() if not n.startswith(prefixes)]),
    ]

optimizer = torch.optim.SGD(
    net_params, lr=lr, momentum=momentum, weight_decay=weight_decay,
)
# 单卡步数估计，训练入口会根据 Lightning 实际优化步数更新。
total_steps = max_epoch * max(1, len(train_loader))
lr_scheduler = torch.optim.lr_scheduler.PolynomialLR(
    optimizer, total_iters=total_steps, power=power,
)
