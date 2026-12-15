"""Vaihingen 上的 PyramidMamba-R18，前 5 轮线性预热，随后按 Poly 衰减。"""

from functools import partial

import torch
from torch.utils.data import DataLoader
from geoseg.losses import UnetFormerLoss
from geoseg.datasets.vaihingen_dataset import CLASSES, VaihingenDataset, train_aug, val_aug
from geoseg.models.PyramidMamba import EfficientPyramidMamba
from tools.utils import process_model_params


max_epoch = 45
warmup_epochs = 5
power = 0.9
crop_size = 768
ignore_index = len(CLASSES)
train_batch_size = 8
val_batch_size = 8
lr = 6e-4
weight_decay = 0.01
backbone_lr = 6e-5
backbone_weight_decay = 0.01
num_classes = len(CLASSES)
classes = CLASSES

weights_name = f"pyramidmamba-r18-{crop_size}crop-poly-e{max_epoch}"
weights_path = "model_weights/vaihingen/{}".format(weights_name)
test_weights_name = weights_name
log_name = 'vaihingen/{}'.format(weights_name)
monitor = 'val_F1'
monitor_mode = 'max'
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
pretrained_ckpt_path = None # the path for the pretrained model weight
gpus = 'auto'  # default or gpu ids:[0] or gpu nums: 2, more setting can refer to pytorch_lightning
resume_ckpt_path = None  # whether continue training with the checkpoint, default None


# ResNet18 最深层特征的下采样倍数为 32。
net = EfficientPyramidMamba(
    backbone_name="swsl_resnet18",
    pretrained=False,
    num_classes=num_classes,
    decoder_channels=128,
    last_feat_size=crop_size // 32,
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

# define the dataloader

train_dataset = VaihingenDataset(data_root='data/vaihingen/train', mode='train',
                                 mosaic_ratio=0.25, transform=partial(train_aug, crop_size=crop_size))

val_dataset = VaihingenDataset(transform=val_aug)
test_dataset = VaihingenDataset(data_root='data/vaihingen/test',
                                transform=val_aug)

train_loader = DataLoader(dataset=train_dataset,
                          batch_size=train_batch_size,
                          num_workers=4,
                          pin_memory=True,
                          shuffle=True,
                          drop_last=True)

val_loader = DataLoader(dataset=val_dataset,
                        batch_size=val_batch_size,
                        num_workers=4,
                        shuffle=False,
                        pin_memory=True,
                        drop_last=False)

# define the optimizer
layerwise_params = {"backbone.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay)}
net_params = process_model_params(net, layerwise_params=layerwise_params)
optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
scheduler_interval = "step"


def lr_multiplier(step):
    # LambdaLR 初始化时先调用一次。随后训练脚本会按实际优化步数设置 total_iters。
    total_steps = getattr(globals().get("lr_scheduler"), "total_iters", max_epoch * len(train_loader))
    warmup_steps = max(1, round(total_steps * warmup_epochs / max_epoch))
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return max(0.0, 1.0 - progress) ** power


lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
