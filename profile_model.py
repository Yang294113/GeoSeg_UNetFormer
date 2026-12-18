"""Estimate single-image inference FLOPs. Run from the GeoSeg project root.

Count convolution and matrix products at 2 FLOPs per MAC. Add an estimate
for selective scan. Exclude bias, normalization, pooling, interpolation,
activations and general elementwise operations.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from math import prod
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tools.cfg import py2cfg


class ForwardCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.counts = Counter()
        self.inside_mamba = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if self.inside_mamba:
            return out
        op = func.overloadpacket
        aten = torch.ops.aten
        if op == aten.convolution:
            x, weight = args[:2]
            # Transposed convolution distributes each input over the kernel.
            elements = x.numel() if args[6] else out.numel()
            self.counts["conv"] += 2 * elements * prod(weight.shape[1:])
        elif op in (aten.mm, aten.bmm, aten.addmm, aten.baddbmm):
            left = args[1] if op in (aten.addmm, aten.baddbmm) else args[0]
            self.counts["matmul"] += 2 * out.numel() * left.shape[-1]
        return out

    def begin_mamba(self, module, inputs):
        # Count the entire Mamba v1 block analytically so the fused CUDA
        # kernel and the unfused implementation are counted identically.
        self.inside_mamba = True
        tokens = prod(inputs[0].shape[:2])
        layers = (module.in_proj, module.x_proj, module.dt_proj, module.out_proj)
        self.counts["matmul"] += 2 * tokens * sum(m.weight.numel() for m in layers)
        self.counts["conv"] += 2 * tokens * module.conv1d.weight.numel()
        self.add_scan(tokens * module.d_inner, module.d_state)

    def end_mamba(self, module, inputs, output):
        self.inside_mamba = False

    def add_scan(self, elements, states):
        # Per state: delta*A, exp, delta*B*u, state update, readout
        # (1 + 1 + 2 + 2 + 2). Add D*u to the result once per channel.
        self.counts["scan"] += elements * (8 * states + 2)

    def ss2d(self, module, inputs):
        # RS3Mamba: projections and convolution are already visible to aten.
        b, h, w, _ = inputs[0].shape
        self.add_scan(b * h * w * module.A_logs.shape[0], module.d_state)


@torch.no_grad()
def measure(net, image):
    counter = ForwardCounter()
    with ExitStack() as hooks:
        for module in net.modules():
            if type(module).__name__ == "Mamba":
                hooks.enter_context(module.register_forward_pre_hook(counter.begin_mamba))
                hooks.enter_context(module.register_forward_hook(counter.end_mamba))
            elif type(module).__name__ == "SS2D":
                hooks.enter_context(module.register_forward_pre_hook(counter.ss2d))
        with counter:
            net(image)
    return counter.counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config_path", type=Path, required=True)
    parser.add_argument("--size", type=int, default=768, help="Square image side")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    net = py2cfg(args.config_path).net.eval()
    params = sum(p.numel() for p in net.parameters())
    print(f"{args.config_path} | {type(net).__name__} | 1x3x{args.size}x{args.size}")
    print(f"Params: {params / 1e6:.4f} M ({params:,})", flush=True)
    image = torch.zeros(1, 3, args.size, args.size, device=args.device)
    counts = measure(net.to(args.device), image)
    for key in ("conv", "matmul", "scan"):
        print(f"  {key}: {counts[key] / 1e9:.4f} GFLOPs")
    print(f"Estimated GFLOPs: {sum(counts.values()) / 1e9:.4f} (1 MAC = 2 FLOPs)")


if __name__ == "__main__":
    main()
