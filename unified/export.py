"""One export for the Mac: BatchNorm folded into the convs, plus reference outputs.

    python export.py runs/x/final.pt export

unigen.safetensors  folded weights, PyTorch layout (conv: out, in, H, W), names core.* and cond.*
unigen.npz          the same weights
config.json         classes, styles, size, sampler settings, guidance per style
golden.npz          fixed inputs with PyTorch fp32 outputs for CondEncoder, UNetCore and a full sample
"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import save_file

from core import SIZES
from data import CLASSES, STYLE_CLASSES, STYLES
from evaluate import GUIDE
from flow import UniGen, sample

torch.set_grad_enabled(False)


def fold(conv, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    shape = (1, -1, 1, 1) if isinstance(conv, nn.ConvTranspose2d) else (-1, 1, 1, 1)
    conv.weight.copy_(conv.weight * s.reshape(shape))
    conv.bias.copy_((conv.bias - bn.running_mean) * s + bn.bias)


def fold_all(core):
    n = 0
    for m in list(core.modules()):
        for c, b in (("conv1", "norm1"), ("conv2", "norm2"), ("skip", "skipnorm"), ("conv", "norm"), ("stem", "norm")):
            if isinstance(getattr(m, b, None), nn.BatchNorm2d) and isinstance(
                getattr(m, c, None), (nn.Conv2d, nn.ConvTranspose2d)
            ):
                fold(getattr(m, c), getattr(m, b))
                setattr(m, b, nn.Identity())
                n += 1
    assert n and not any(isinstance(m, nn.BatchNorm2d) for m in core.modules())
    return n


if __name__ == "__main__":
    ckpt, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    net = UniGen(**{**ck["arch"], "drop": 0.0}).eval()
    net.load_state_dict(ck["ema_eval"])
    n, g = 16, torch.Generator().manual_seed(3)
    ri = lambda hi: torch.randint(hi, (n,), generator=g)
    style, a, b = ri(len(STYLES) + 1), ri(len(CLASSES) + 1), ri(len(CLASSES) + 1)
    mix, t = torch.rand(n, generator=g), torch.rand(n, generator=g)
    r = t * torch.rand(n, generator=g)
    x = torch.randn(n, 3, 32, 32, generator=g)
    c = net.cond(style, a, b, mix, t, r)
    before = net.core(x, c)
    k = fold_all(net.core)
    v = net.core(x, c)
    print(f"folded {k} BatchNorms, max output difference {(v - before).abs().max():.2e} (gate 1e-4)")
    assert (v - before).abs().max() < 1e-4
    rows = [(s, STYLE_CLASSES[s][i]) for s in STYLES for i in (0, 3)]
    ss, sa = torch.tensor([STYLES.index(s) for s, _ in rows]), torch.tensor([CLASSES.index(q) for _, q in rows])
    w = torch.tensor([GUIDE[s] for s, _ in rows])
    z = torch.randn(len(rows), 3, 32, 32, generator=g)
    img = sample(net, ss, sa, noise=z, w=w[:, None, None, None])
    sd = {k: q.contiguous().clone() for k, q in net.state_dict().items()}
    save_file(sd, f"{out}/unigen.safetensors")
    np.savez(f"{out}/unigen.npz", **{k: q.numpy() for k, q in sd.items()})
    json.dump(
        dict(
            styles=STYLES,
            classes=CLASSES,
            style_classes=STYLE_CLASSES,
            channels=SIZES[ck["arch"]["size"]],
            no_style=len(STYLES),
            no_class=len(CLASSES),
            steps=20,
            guidance=GUIDE,
            image=[32, 32, 3],
            grey_styles=[s for s in STYLES if s != "cifar10"],
            step=ck["step"],
        ),
        open(f"{out}/config.json", "w"),
        indent=1,
    )
    np.savez(
        f"{out}/golden.npz",
        style=style,
        a=a,
        b=b,
        mix=mix,
        t=t,
        r=r,
        x=x,
        c=c,
        v=v,
        s_style=ss,
        s_a=sa,
        s_w=w,
        s_noise=z,
        s_img=img,
    )
    print("exported", len(sd), "tensors,", sum(q.numel() for q in sd.values()), "values")
