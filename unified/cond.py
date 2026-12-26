"""CondEncoder: style, class A, class B, mix, t, r -> c (N, 128, 1, 1).

Always runs in float: on the KR260's ARM CPU and in MLX on the Mac. The last tanh keeps c in
[-1, 1], so its INT8 scale at the DPU input is fixed and never clips.

Shapes in the comments: N = batch size, D = embedding width (dim, 256).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from core import CDIM

N_FREQ: int = 64  # sine/cosine pairs per time value


def time_features(t: Tensor) -> Tensor:
    """Turn each time into waves of many frequencies, so the network can tell nearby times apart.

    t: (N,) float in [0, 1]  ->  (N, 2 * N_FREQ) float in [-1, 1]
    """
    # (N_FREQ,) frequencies, falling evenly on a log scale from 1 to 1/1000
    f: Tensor = torch.exp(-math.log(1000.0) * torch.arange(N_FREQ, device=t.device, dtype=torch.float32) / (N_FREQ - 1))
    a: Tensor = 1000.0 * t.float()[:, None] * f[None]  # (N, 1) * (1, N_FREQ) -> (N, N_FREQ) angles
    return torch.cat([torch.cos(a), torch.sin(a)], 1)


class CondEncoder(nn.Module):
    """The last row of each embedding means "none" (label dropped, for guidance)."""

    def __init__(self, n_style: int, n_class: int, dim: int = 256, cdim: int = CDIM) -> None:
        super().__init__()
        self.style = nn.Embedding(n_style + 1, dim)
        self.cls = nn.Embedding(n_class + 1, dim)
        self.time_t = nn.Linear(2 * N_FREQ, dim)
        self.time_dt = nn.Linear(2 * N_FREQ, dim)  # sees t - r; always 0 until the few-step stage
        self.fc1 = nn.Linear(4 * dim, 2 * dim)
        self.fc2 = nn.Linear(2 * dim, 2 * dim)
        self.fc3 = nn.Linear(2 * dim, cdim)
        nn.init.normal_(self.style.weight, std=0.5)
        nn.init.normal_(self.cls.weight, std=0.5)

    def forward(self, style: Tensor, a: Tensor, b: Tensor, mix: Tensor, t: Tensor, r: Tensor) -> Tensor:
        """
        style: (N,) int64    style id, or n_style for "none"
        a, b:  (N,) int64    class ids, or n_class for "none"
        mix:   (N,) float    0 = only class a, 1 = only class b
        t:     (N,) float    time: 1 = pure noise, 0 = finished image
        r:     (N,) float    second time for the few-step stage; equal to t until then
        returns (N, cdim, 1, 1) float in [-1, 1], shaped like a 1x1 image so convs can use it
        """
        k: Tensor = torch.lerp(self.cls(a), self.cls(b), mix.float()[:, None])  # (N, D) blended class
        # four (N, D) parts side by side -> (N, 4D)
        h: Tensor = torch.cat(
            [self.style(style), k, self.time_t(time_features(t)), self.time_dt(time_features(t - r))], 1
        )
        h = F.silu(self.fc1(h))  # (N, 2D)
        h = F.silu(self.fc2(h))  # (N, 2D)
        return torch.tanh(self.fc3(h))[:, :, None, None]  # (N, cdim) -> (N, cdim, 1, 1)
