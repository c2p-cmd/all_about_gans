"""Flow matching: x_t = (1 - t) * image + t * noise, and the network predicts v = noise - image.

t = 1 is pure noise and t = 0 is the image (MeanFlow's convention, so phase 7 can reuse it).
"""
import torch
import torch.nn as nn

from cond import CondEncoder
from core import SIZES, UNetCore
from data import CLASSES, NO_CLASS, NO_STYLE, STYLES


class UniGen(nn.Module):
    def __init__(self, size="M", norm="bn", hswish=False, drop=0.0):
        super().__init__()
        self.cond = CondEncoder(len(STYLES), len(CLASSES))
        self.core = UNetCore(SIZES[size], norm=norm, hswish=hswish, drop=drop)

    def forward(self, x, style, a, b, mix, t, r):
        return self.core(x, self.cond(style, a, b, mix, t, r))


def make_training_input(x, style, cls, drop=0.1):
    """Noise the images and drop the class / the style, independently, for `drop` of the rows each."""
    n, d = len(x), x.device
    t = torch.sigmoid(torch.randn(n, device=d))
    e = torch.randn_like(x)
    tt = t[:, None, None, None]
    cls = torch.where(torch.rand(n, device=d) < drop, NO_CLASS, cls)
    style = torch.where(torch.rand(n, device=d) < drop, NO_STYLE, style)
    return (1 - tt) * x + tt * e, e - x, style, cls, t


@torch.no_grad()
def sample(model, style, a, b=None, steps=20, w=2.0, w2=None, noise=None, generator=None):
    """Euler sampler with guidance on the class. w: a number, or a tensor (N, 1, 1, 1).
    One class:   v = v_none + w  * (v_A - v_none)
    Two classes: v = v_none + w  * (v_A - v_none) + w2 * (v_B - v_none)
    v_none keeps the style and drops only the class.
    """
    n, d = len(style), style.device
    x = noise if noise is not None else torch.randn(n, 3, 32, 32, device=d, generator=generator)
    none, zero = torch.full_like(a, NO_CLASS), torch.zeros(n, device=d)
    labels = [none, a] + ([b] if b is not None else [])
    weights = [w] + ([w if w2 is None else w2] if b is not None else [])
    k = len(labels)
    ts = torch.linspace(1, 0, steps + 1, device=d)
    lab = torch.cat(labels)
    for i in range(steps):
        t = ts[i].expand(n * k)
        v = model(x.repeat(k, 1, 1, 1), style.repeat(k), lab, lab, zero.repeat(k), t, t).float().chunk(k)
        g = v[0] + sum(wi * (vi - v[0]) for wi, vi in zip(weights, v[1:]))
        x = x + (ts[i + 1] - ts[i]) * g
    return x.clamp(-1, 1)
