"""UNetCore: the part of the model that runs on the KR260's DPU (and in MLX on the Mac).

Only uses torch.nn layers that exist in PyTorch 1.10, because the Vitis AI 2.5 container and the
training machine import this same file. Every layer choice follows kr260/SUPPORTED_OPS.md:
conv -> BN -> ReLU order, gates only after a ReLU, no slicing, no added constants, no groups.

    core = UNetCore(SIZES["M"])
    v = core(x_t, c)        # x_t (N, 3, 32, 32), c (N, 128, 1, 1) -> v (N, 3, 32, 32)

Shapes in the comments: N = batch size, R = resolution (32, 16, 8 or 4), images are (N, channels, R, R).
Type hints use `typing` (Dict, Tuple) because the container runs Python 3.7.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# channels at resolution 32, 16, 8, 4
SIZES: Dict[str, Tuple[int, int, int, int]] = {
    "S": (64, 128, 192, 256),
    "M": (96, 192, 288, 384),
    "L": (128, 256, 384, 512),
}
RES: Tuple[int, ...] = (32, 16, 8, 4)
CDIM: int = 128  # condition vector from CondEncoder
MAPCH: int = 64  # channels of the condition map


def make_norm(kind: str, ch: int) -> nn.Module:
    """ "bn" is what gets deployed; "gn" is only the control run of phase 3 (not DPU-compatible)."""
    if kind == "bn":
        return nn.BatchNorm2d(ch)
    if kind == "gn":
        return nn.GroupNorm(32, ch)
    raise ValueError(kind)


class GatedBlock(nn.Module):
    """h = act(norm(conv(x))) * hardsigmoid(gate(c));  out = act(norm(conv(h)) + skip(x))"""

    def __init__(
        self, cin: int, cout: int, cdim: int = CDIM, norm: str = "bn", hswish: bool = False, drop: float = 0.0
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm1 = make_norm(norm, cout)
        self.gate = nn.Conv2d(cdim, cout, 1)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.norm2 = make_norm(norm, cout)
        self.has_skip: bool = cin != cout  # x needs a 1x1 conv before it can be added to the output
        if self.has_skip:
            self.skip = nn.Conv2d(cin, cout, 1)
            self.skipnorm = make_norm(norm, cout)
        self.hswish = hswish
        # training only: with drop=0 there is no layer, so the exported graph is unchanged
        self.drop: Optional[nn.Dropout] = nn.Dropout(drop) if drop else None
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        nn.init.normal_(self.gate.weight, std=0.02)
        nn.init.constant_(self.gate.bias, 3.0)  # hardsigmoid(3) = 1: gates begin open

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        """x: (N, cin, R, R), c: (N, cdim, 1, 1) -> (N, cout, R, R)"""
        h: Tensor = self.norm1(self.conv1(x))  # (N, cout, R, R)
        h = h * F.hardsigmoid(h) if self.hswish else self.relu1(h)
        h = h * F.hardsigmoid(self.gate(c))  # gate (N, cout, 1, 1): one factor in [0, 1] per channel
        if self.drop is not None:
            h = self.drop(h)
        h = self.norm2(self.conv2(h))
        s: Tensor = self.skipnorm(self.skip(x)) if self.has_skip else x
        y: Tensor = h + s  # (N, cout, R, R)
        return y * F.hardsigmoid(y) if self.hswish else self.relu2(y)


class ConvNormReLU(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, norm: str = "bn") -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
        self.norm = make_norm(norm, cout)
        self.relu = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        """(N, cin, R, R) -> (N, cout, R / stride, R / stride)"""
        return self.relu(self.norm(self.conv(x)))


class CondMap(nn.Module):
    """c -> a 4x4 map (ConvTranspose2d), then nearest x2 up to 8, 16 and 32."""

    def __init__(self, cdim: int = CDIM, ch: int = MAPCH, norm: str = "bn") -> None:
        super().__init__()
        self.stem = nn.ConvTranspose2d(cdim, ch, 4)
        self.norm = make_norm(norm, ch)
        self.relu = nn.ReLU()
        self.up8 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up16 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up32 = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, c: Tensor) -> Dict[int, Tensor]:
        """c: (N, cdim, 1, 1) -> {resolution R: map (N, ch, R, R)}"""
        m4: Tensor = self.relu(self.norm(self.stem(c)))  # (N, ch, 4, 4)
        m8: Tensor = self.up8(m4)  # (N, ch, 8, 8)
        m16: Tensor = self.up16(m8)  # (N, ch, 16, 16)
        return {4: m4, 8: m8, 16: m16, 32: self.up32(m16)}


class UNetCore(nn.Module):
    """Attribute names are flat on purpose (enc32_a, dec16_b, ...): the Swift loader builds
    dictionaries, not arrays."""

    def __init__(
        self,
        ch: Tuple[int, int, int, int] = SIZES["M"],
        cdim: int = CDIM,
        mapch: int = MAPCH,
        norm: str = "bn",
        hswish: bool = False,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        kw = dict(cdim=cdim, norm=norm, hswish=hswish, drop=drop)
        self.condmap = CondMap(cdim, mapch, norm)
        self.stem = ConvNormReLU(3, ch[0], norm=norm)
        for i, r in enumerate(RES):
            self.add_module("enc%d_a" % r, GatedBlock(ch[i] + mapch, ch[i], **kw))
            self.add_module("enc%d_b" % r, GatedBlock(ch[i], ch[i], **kw))
            if i + 1 < len(RES):
                self.add_module("down%d" % r, ConvNormReLU(ch[i], ch[i + 1], stride=2, norm=norm))
                self.add_module("upsample%d" % r, nn.Upsample(scale_factor=2, mode="nearest"))
                self.add_module("up%d" % r, ConvNormReLU(ch[i + 1], ch[i], norm=norm))
                self.add_module("dec%d_a" % r, GatedBlock(2 * ch[i] + mapch, ch[i], **kw))
                self.add_module("dec%d_b" % r, GatedBlock(ch[i], ch[i], **kw))
        self.out = nn.Conv2d(ch[0], 3, 3, padding=1)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        """
        x: (N, 3, 32, 32)    noisy image x_t
        c: (N, cdim, 1, 1)   condition vector from CondEncoder
        returns (N, 3, 32, 32) velocity: the predicted direction from image to noise
        """
        m: Dict[int, Tensor] = self.condmap(c)  # condition map for each resolution
        h: Tensor = self.stem(x)  # (N, ch[0], 32, 32)
        skips: Dict[int, Tensor] = {}  # encoder output at 32, 16 and 8, reused by the decoder
        # encoder: 32 -> 16 -> 8 -> 4
        for r in RES:
            h = getattr(self, "enc%d_a" % r)(torch.cat([h, m[r]], 1), c)
            h = getattr(self, "enc%d_b" % r)(h, c)
            if r != RES[-1]:
                skips[r] = h
                h = getattr(self, "down%d" % r)(h)
        # decoder: 8 -> 16 -> 32
        for r in RES[-2::-1]:
            h = getattr(self, "up%d" % r)(getattr(self, "upsample%d" % r)(h))
            h = getattr(self, "dec%d_a" % r)(torch.cat([h, skips[r], m[r]], 1), c)
            h = getattr(self, "dec%d_b" % r)(h, c)
        return self.out(h)


def count(ch: Tuple[int, int, int, int]) -> Tuple[int, int]:
    """(params, FLOPs per pass) for a size, counted with forward hooks.

    Convolutions only, which is nearly all of the work. One multiply plus one add = 2 FLOPs, so FLOPs = 2 x MACs.
    """
    core = UNetCore(ch).eval()
    flops = [0]

    def hook(m, i, o):
        k = m.kernel_size[0] * m.kernel_size[1] * m.in_channels * m.out_channels // m.groups
        side = i[0] if isinstance(m, nn.ConvTranspose2d) else o
        flops[0] += 2 * k * side.shape[2] * side.shape[3]

    for m in core.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            m.register_forward_hook(hook)
    with torch.no_grad():
        y = core(torch.randn(1, 3, 32, 32), torch.randn(1, CDIM, 1, 1))
    assert y.shape == (1, 3, 32, 32)
    return sum(p.numel() for p in core.parameters()), flops[0]


if __name__ == "__main__":
    for name, ch in SIZES.items():
        p, f = count(ch)
        print("%s %-22s %.1fM params  %.2f GFLOPs" % (name, ch, p / 1e6, f / 1e9))
