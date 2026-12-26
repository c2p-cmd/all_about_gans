"""CondEncoder: style, class A, class B, mix, t, r -> c (N, 128, 1, 1).

Always runs in float: on the KR260's ARM CPU and in MLX on the Mac. The last tanh keeps c in
[-1, 1], so its INT8 scale at the DPU input is fixed and never clips.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from core import CDIM

N_FREQ = 64


def time_features(t):
    f = torch.exp(-math.log(1000.0) * torch.arange(N_FREQ, device=t.device, dtype=torch.float32) / (N_FREQ - 1))
    a = 1000.0 * t.float()[:, None] * f[None]
    return torch.cat([torch.cos(a), torch.sin(a)], 1)


class CondEncoder(nn.Module):
    """The last row of each embedding means "none" (label dropped, for guidance)."""

    def __init__(self, n_style, n_class, dim=256, cdim=CDIM):
        super().__init__()
        self.style = nn.Embedding(n_style + 1, dim)
        self.cls = nn.Embedding(n_class + 1, dim)
        self.time_t = nn.Linear(2 * N_FREQ, dim)
        self.time_dt = nn.Linear(2 * N_FREQ, dim)   # sees t - r; always 0 until the few-step stage
        self.fc1 = nn.Linear(4 * dim, 2 * dim)
        self.fc2 = nn.Linear(2 * dim, 2 * dim)
        self.fc3 = nn.Linear(2 * dim, cdim)
        nn.init.normal_(self.style.weight, std=0.5)
        nn.init.normal_(self.cls.weight, std=0.5)

    def forward(self, style, a, b, mix, t, r):
        k = torch.lerp(self.cls(a), self.cls(b), mix.float()[:, None])
        h = torch.cat([self.style(style), k, self.time_t(time_features(t)), self.time_dt(time_features(t - r))], 1)
        h = F.silu(self.fc1(h))
        h = F.silu(self.fc2(h))
        return torch.tanh(self.fc3(h))[:, :, None, None]
