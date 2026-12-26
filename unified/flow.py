"""Flow matching: x_t = (1 - t) * image + t * noise, and the network predicts v = noise - image.

t = 1 is pure noise and t = 0 is the image (MeanFlow's convention, so phase 7 can reuse it).

Shapes in the comments: N = batch size.
"""

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from cond import CondEncoder
from core import SIZES, UNetCore
from data import CLASSES, NO_CLASS, NO_STYLE, STYLES


class UniGen(nn.Module):
    def __init__(self, size: str = "M", norm: str = "bn", hswish: bool = False, drop: float = 0.0) -> None:
        super().__init__()
        self.cond = CondEncoder(len(STYLES), len(CLASSES))
        self.core = UNetCore(SIZES[size], norm=norm, hswish=hswish, drop=drop)

    def forward(
        self,
        x: Tensor,
        style: Tensor,
        a: Tensor,
        b: Tensor,
        mix: Tensor,
        t: Tensor,
        r: Tensor,
    ) -> Tensor:
        """x: (N, 3, 32, 32) noisy image; the rest are (N,), see CondEncoder.forward -> velocity (N, 3, 32, 32)"""
        return self.core(x, self.cond(style, a, b, mix, t, r))


def make_training_input(
    x: Tensor, style: Tensor, cls: Tensor, drop: float = 0.1
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Noise the images and drop the class / the style, independently, for `drop` of the rows each.

    x: (N, 3, 32, 32) images in [-1, 1], style and cls: (N,) int64 ids
    returns (x_t, target velocity, style, cls, t): two (N, 3, 32, 32) tensors, then three (N,) ones
    """
    n, d = len(x), x.device
    t: Tensor = torch.sigmoid(torch.randn(n, device=d))  # (N,) in (0, 1), mostly near 0.5
    e: Tensor = torch.randn_like(x)  # the noise, same shape as x
    tt: Tensor = t[:, None, None, None]  # (N, 1, 1, 1), to multiply whole images
    cls = torch.where(torch.rand(n, device=d) < drop, NO_CLASS, cls)
    style = torch.where(torch.rand(n, device=d) < drop, NO_STYLE, style)
    return (1 - tt) * x + tt * e, e - x, style, cls, t


@torch.no_grad()
def sample(
    model: nn.Module,
    style: Tensor,
    a: Tensor,
    b: Optional[Tensor] = None,
    steps: int = 20,
    w: Union[float, Tensor] = 2.0,
    w2: Union[float, Tensor, None] = None,
    noise: Optional[Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Euler sampler with guidance on the class. w: a number, or a tensor (N, 1, 1, 1).
    One class:   v = v_none + w  * (v_A - v_none)
    Two classes: v = v_none + w  * (v_A - v_none) + w2 * (v_B - v_none)
    v_none keeps the style and drops only the class.

    style, a, b: (N,) int64 ids. noise: (N, 3, 32, 32) to start from, or None for random.
    returns (N, 3, 32, 32) images in [-1, 1]
    """
    n, d = len(style), style.device
    x = noise if noise is not None else torch.randn(n, 3, 32, 32, device=d, generator=generator)
    none, zero = torch.full_like(a, NO_CLASS), torch.zeros(n, device=d)
    labels: List[Tensor] = [none, a] + ([b] if b is not None else [])
    weights: List[Union[float, Tensor]] = [w] + ([w if w2 is None else w2] if b is not None else [])
    k: int = len(labels)  # network passes per step, run as one batch of N * k
    ts: Tensor = torch.linspace(1, 0, steps + 1, device=d)  # (steps + 1,) times from noise to image
    lab: Tensor = torch.cat(labels)  # (N * k,)
    for i in range(steps):
        t: Tensor = ts[i].expand(n * k)
        # k velocities, each (N, 3, 32, 32)
        v: Tuple[Tensor, ...] = (
            model(x.repeat(k, 1, 1, 1), style.repeat(k), lab, lab, zero.repeat(k), t, t).float().chunk(k)
        )
        g: Tensor = v[0] + sum(wi * (vi - v[0]) for wi, vi in zip(weights, v[1:]))
        x = x + (ts[i + 1] - ts[i]) * g
    return x.clamp(-1, 1)
