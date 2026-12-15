"""Model-specific training settings with GeoSeg's existing ISPRS data pipelines."""

from functools import partial

import torch
from torch.utils.data import DataLoader

from geoseg.losses.comparison import EaNetLoss, SegmentationCE


def cmtfnet_training(net, ignore_index, max_epoch):
    # CMTFNet paper, p. 6. No separate backbone rate is reported.
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=max_epoch, power=0.9)
    return dict(
        train_batch_size=8, optimizer=optimizer,
        lr_scheduler=scheduler, loss=SegmentationCE(ignore_index=ignore_index),
    )


def eanet_training(net, ignore_index, max_epoch):
    # EaNet paper, sections 3.3, 4.1 and 4.3. The released configs target Cityscapes.
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=max_epoch, power=0.9)
    return dict(
        train_batch_size=10, optimizer=optimizer,
        lr_scheduler=scheduler, scheduler_interval="step",
        loss=EaNetLoss(ignore_index=ignore_index, alpha=1.0, beta=0.5),
    )


def rs3mamba_training(net, ignore_index, max_epoch):
    # train_Mamba.py passes net.parameters() directly to SGD, ignoring its unused
    # half-rate parameter list. It steps MultiStepLR at the START of each epoch.
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    # Lightning steps at epoch end. Initialize at epoch 1 so epoch 25 starts at 1e-3.
    optimizer.param_groups[0]["initial_lr"] = optimizer.defaults["lr"]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[25, 35, 45], gamma=0.1, last_epoch=0,
    )
    return dict(
        train_batch_size=10, optimizer=optimizer,
        lr_scheduler=scheduler, loss=SegmentationCE(ignore_index=ignore_index),
    )


def build_config(dataset, model_class, training, *, max_epoch, crop_size):
    if dataset == "potsdam":
        from geoseg.datasets.potsdam_dataset import CLASSES, PotsdamDataset as Dataset, train_aug, val_aug
        val_split = "val"
    elif dataset == "vaihingen":
        from geoseg.datasets.vaihingen_dataset import CLASSES, VaihingenDataset as Dataset, train_aug, val_aug
        # Match the actual train_aug and default validation root of VaihingenDataset.
        val_split = "test"
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    num_classes = ignore_index = len(CLASSES)
    net = model_class(num_classes=num_classes)
    settings = training(net, ignore_index, max_epoch)
    group = settings["optimizer"].param_groups[0]
    lr, weight_decay = group["lr"], group["weight_decay"]
    val_batch_size = 8

    root = f"data/{dataset}"
    train_dataset = Dataset(
        data_root=f"{root}/train", mode="train", mosaic_ratio=0.25,
        transform=partial(train_aug, crop_size=crop_size),
    )
    val_dataset = Dataset(data_root=f"{root}/{val_split}", transform=val_aug)
    test_dataset = Dataset(data_root=f"{root}/test", transform=val_aug)
    train_loader = DataLoader(
        train_dataset, batch_size=settings["train_batch_size"], num_workers=4,
        pin_memory=True, shuffle=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=val_batch_size, num_workers=4,
        pin_memory=True, shuffle=False, drop_last=False,
    )

    if settings.get("scheduler_interval") == "step":
        # Single-device estimate. Lightning uses the actual update count under DDP.
        settings["lr_scheduler"].total_iters = max_epoch * max(1, len(train_loader))

    return dict(
        max_epoch=max_epoch, crop_size=crop_size,
        **settings, classes=CLASSES, num_classes=num_classes, ignore_index=ignore_index,
        val_batch_size=val_batch_size, lr=lr, backbone_lr=lr,
        weight_decay=weight_decay, backbone_weight_decay=weight_decay,
        dataset_name=dataset,
        monitor="val_F1", monitor_mode="max", save_top_k=1, save_last=True,
        check_val_every_n_epoch=1, pretrained_ckpt_path=None, resume_ckpt_path=None, gpus="auto",
        net=net, use_aux_loss=False,
        train_dataset=train_dataset, val_dataset=val_dataset, test_dataset=test_dataset,
        train_loader=train_loader, val_loader=val_loader,
    )
