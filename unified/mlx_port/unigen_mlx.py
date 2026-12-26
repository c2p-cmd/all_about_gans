"""UniGen in MLX, for the Mac: same weights, same outputs as PyTorch.

    from unigen_mlx import UniGen
    g = UniGen("export_final")                      # folder written by export.py
    img = g.generate("cifar10", "horse", n=4)       # (4, 32, 32, 3) in [0, 1]
    img = g.generate("quickdraw", "cat", "bird")    # two classes mixed

BatchNorm is already folded into the convs. Images are NHWC here (PyTorch: NCHW).
"""

import json
import math
import os

import mlx.core as mx

RES = (32, 16, 8, 4)


def hsig(x):
    return mx.clip(x / 6 + 0.5, 0, 1)  # PyTorch's hardsigmoid


def up2(x):
    return mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)


def time_features(t, n=64):
    f = mx.exp(-math.log(1000.0) * mx.arange(n, dtype=mx.float32) / (n - 1))
    a = 1000.0 * t[:, None] * f[None]
    return mx.concatenate([mx.cos(a), mx.sin(a)], axis=1)


class UniGen:
    def __init__(self, folder, dtype=mx.float32):
        self.cfg = json.load(open(os.path.join(folder, "config.json")))
        p = mx.load(os.path.join(folder, "unigen.safetensors"))
        for k, v in p.items():
            if (
                v.ndim == 4
            ):  # conv: (out, in, H, W) -> (out, H, W, in); transposed conv: (in, out, H, W) -> (out, H, W, in)
                v = v.transpose(1, 2, 3, 0) if k == "core.condmap.stem.weight" else v.transpose(0, 2, 3, 1)
            p[k] = v.astype(dtype if k.startswith("core.") else mx.float32)
        mx.eval(p)
        self.p, self.dtype = p, dtype

    # --- network ---
    def conv(self, name, x, stride=1):
        w = self.p[f"core.{name}.weight"]
        return mx.conv2d(x, w, stride=stride, padding=w.shape[1] // 2) + self.p[f"core.{name}.bias"]

    def block(self, name, x, c):
        h = mx.maximum(self.conv(f"{name}.conv1", x), 0) * hsig(self.conv(f"{name}.gate", c))
        s = self.conv(f"{name}.skip", x) if f"core.{name}.skip.weight" in self.p else x
        return mx.maximum(self.conv(f"{name}.conv2", h) + s, 0)

    def core(self, x, c):
        """x (N, 32, 32, 3), c (N, 128) -> velocity (N, 32, 32, 3)"""
        x, c = x.astype(self.dtype), c.astype(self.dtype)[:, None, None, :]
        m = mx.conv_transpose2d(c, self.p["core.condmap.stem.weight"]) + self.p["core.condmap.stem.bias"]
        maps = {4: mx.maximum(m, 0)}
        for r in (8, 16, 32):
            maps[r] = up2(maps[r // 2])
        h = mx.maximum(self.conv("stem.conv", x), 0)
        skips = {}
        for r in RES:
            h = self.block(f"enc{r}_a", mx.concatenate([h, maps[r]], axis=-1), c)
            h = self.block(f"enc{r}_b", h, c)
            if r != 4:
                skips[r] = h
                h = mx.maximum(self.conv(f"down{r}.conv", h, stride=2), 0)
        for r in (8, 16, 32):
            h = mx.maximum(self.conv(f"up{r}.conv", up2(h)), 0)
            h = self.block(f"dec{r}_a", mx.concatenate([h, skips[r], maps[r]], axis=-1), c)
            h = self.block(f"dec{r}_b", h, c)
        return self.conv("out", h).astype(mx.float32)

    def linear(self, name, x):
        return x @ self.p[f"cond.{name}.weight"].T + self.p[f"cond.{name}.bias"]

    def cond(self, style, a, b, mix, t, r):
        p, mix = self.p, mix[:, None]
        ea, eb = p["cond.cls.weight"][a], p["cond.cls.weight"][b]
        h = mx.concatenate(
            [
                p["cond.style.weight"][style],
                ea + mix * (eb - ea),
                self.linear("time_t", time_features(t)),
                self.linear("time_dt", time_features(t - r)),
            ],
            axis=1,
        )
        for f in ("fc1", "fc2"):
            h = self.linear(f, h)
            h = h * mx.sigmoid(h)
        return mx.tanh(self.linear("fc3", h))

    # --- sampler ---
    def sample(self, style, a, w, b=None, noise=None, steps=None):
        """style, a, b: (N,) label ids. w: (N,) guidance; where all are 1 and there is no b, one pass per step."""
        n, steps = style.shape[0], steps or self.cfg["steps"]
        x = noise if noise is not None else mx.random.normal((n, 32, 32, 3))
        none, zero = mx.full((n,), self.cfg["no_class"], dtype=a.dtype), mx.zeros((n,))
        guided = b is not None or bool(mx.any(w != 1).item())
        labels = ([none, a] if guided else [a]) + ([b] if b is not None else [])
        k, wb = len(labels), w[:, None, None, None]
        lab = mx.concatenate(labels)
        for i in range(steps):
            t = mx.full((n * k,), 1 - i / steps)
            c = self.cond(mx.concatenate([style] * k), lab, lab, mx.zeros((n * k,)), t, t)
            v = mx.split(self.core(mx.concatenate([x] * k), c), k)
            g = v[0] if not guided else v[0] + sum(wb * (vi - v[0]) for vi in v[1:])
            x = x - g / steps
            mx.eval(x)
        return mx.clip(x, -1, 1)

    def generate(self, style, cls, cls2=None, n=1, w=None, steps=None):
        c = self.cfg
        ids = lambda i: mx.full((n,), i, dtype=mx.int32)
        w = mx.full((n,), c["guidance"][style] if w is None else w)
        x = self.sample(
            ids(c["styles"].index(style)),
            ids(c["classes"].index(cls)),
            w,
            None if cls2 is None else ids(c["classes"].index(cls2)),
            steps=steps,
        )
        if style in c["grey_styles"]:
            x = mx.repeat(x.mean(axis=-1, keepdims=True), 3, axis=-1)
        return (x + 1) / 2
