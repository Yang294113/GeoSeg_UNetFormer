"""Run one small training and validation step per comparison config, without saving."""

import argparse
import gc

import torch
from torch.utils.data import default_collate

from tools.cfg import py2cfg


def _batch(dataset, count, device):
    data = default_collate([dataset[i] for i in range(count)])
    images, masks = data["img"], data["gt_semantic_seg"]
    # Keep the data pipeline unchanged and limit memory only for this check.
    h, w = masks.shape[-2:]
    y, x = (h - 64) // 2, (w - 64) // 2
    return (images[..., y:y+64, x:x+64].contiguous().to(device),
            masks[..., y:y+64, x:x+64].contiguous().to(device))


def check(dataset, model, device):
    cfg = py2cfg(f"config/{dataset}/{model}.py")
    assert cfg.dataset_name == dataset and type(cfg.net).__name__.lower() == model
    net = cfg.net.to(device).train()
    criterion = cfg.loss.to(device)
    images, masks = _batch(cfg.train_dataset, 2, device)
    logits = net(images)
    outputs = logits if cfg.use_aux_loss else (logits,)
    assert all(t.shape == (2, cfg.num_classes, 64, 64) for t in outputs)
    loss = criterion(logits, masks)
    assert torch.isfinite(loss), cfg.log_name
    loss.backward()
    cfg.optimizer.step()
    cfg.optimizer.zero_grad()
    cfg.lr_scheduler.step()
    net.eval()
    with torch.no_grad():
        images, masks = _batch(cfg.val_dataset, 1, device)
        logits = net(images)
        assert logits.shape == (1, cfg.num_classes, 64, 64)
        assert torch.isfinite(logits).all(), cfg.log_name
        assert torch.isfinite(criterion(logits, masks)), cfg.log_name
    print(f"OK  {cfg.log_name}  ({device})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dataset", choices=["potsdam", "vaihingen"])
    models = ("cmtfnet", "eanet", "rs3mamba", "deeplabv3plus", "pspnet")
    parser.add_argument("--models", nargs="+", choices=models, default=models)
    args = parser.parse_args()
    for dataset in ([args.dataset] if args.dataset else ["potsdam", "vaihingen"]):
        for model in args.models:
            check(dataset, model, args.device)
            gc.collect()
