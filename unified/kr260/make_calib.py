"""On the GPU machine: everything the Vitis container and the board need, as plain .npz.

    python make_calib.py runs/m_bn/last.pt deploy

deploy/weights.npz  UNetCore weights (EMA, with matching BatchNorm statistics)
deploy/calib.npz    x, c: real sampler inputs from all timesteps, styles and classes
deploy/board.npz    fixed noise, condition vectors per step, and the float model's images
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.environ.get("UNIFIED", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from data import CID, NO_CLASS, STYLE_CLASSES, STYLES  # noqa: E402
from evaluate import GUIDE  # noqa: E402
from flow import UniGen  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("out")
p.add_argument("--steps", type=int, default=20)
p.add_argument("--per", type=int, default=8, help="images per (style, class)")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
ck = torch.load(a.ckpt, map_location="cuda", weights_only=True)
net = UniGen(**ck["arch"]).cuda().eval()
net.load_state_dict(ck["ema_eval"])
np.savez(f"{a.out}/weights.npz", **{k: v.cpu().numpy() for k, v in net.core.state_dict().items()})

rows = [(s, c) for s in STYLES for c in STYLE_CLASSES[s]]
R, S = len(rows), a.steps
style = torch.tensor([STYLES.index(s) for s, _ in rows], device="cuda")
cls = torch.tensor([CID[c] for _, c in rows], device="cuda")
ts = torch.linspace(1, 0, S + 1, device="cuda")
W = torch.tensor([GUIDE[s] for s, _ in rows], device="cuda")     # 1.0 = no guidance, one pass per step


@torch.no_grad()
def run(noise, idx):
    """Float sampler in fp32. idx: which row each image belongs to. Returns images and every core input."""
    x, seen = noise, []
    for i in range(S):
        xs, cs = x.repeat(2, 1, 1, 1), torch.cat([c_none[i][idx], c_cls[i][idx]])
        seen.append((xs, cs))
        v0, v1 = net.core(xs, cs[:, :, None, None]).chunk(2)
        x = x + (ts[i + 1] - ts[i]) * (v0 + W[idx][:, None, None, None] * (v1 - v0))
    return x.clamp(-1, 1), seen


with torch.no_grad():
    enc = lambda y, t: net.cond(style, y, y, torch.zeros(R, device="cuda"), t.expand(R), t.expand(R))[:, :, 0, 0]
    c_cls = torch.stack([enc(cls, ts[i]) for i in range(S)])                          # S, R, 128
    c_none = torch.stack([enc(torch.full_like(cls, NO_CLASS), ts[i]) for i in range(S)])

g = torch.Generator("cuda").manual_seed(7)
idx = torch.arange(R, device="cuda").repeat_interleave(2)                             # calibration: 2 per row
_, seen = run(torch.randn(len(idx), 3, 32, 32, device="cuda", generator=g), idx)
X, C = torch.cat([s[0] for s in seen]), torch.cat([s[1] for s in seen])
k = torch.randperm(len(X), generator=g, device="cuda")
X, C = X[k].cpu().numpy(), C[k].cpu().numpy()
np.savez(f"{a.out}/calib.npz", x=X[:1536], c=C[:1536], x_test=X[-256:], c_test=C[-256:])

g = torch.Generator("cuda").manual_seed(99)                                           # different noise for the board
idx = torch.arange(R, device="cuda").repeat_interleave(a.per)
noise = torch.randn(len(idx), 3, 32, 32, device="cuda", generator=g)
img, _ = run(noise, idx)
np.savez(f"{a.out}/board.npz", noise=noise.cpu().numpy(), idx=idx.cpu().numpy(), c_cls=c_cls.cpu().numpy(),
         c_none=c_none.cpu().numpy(), ts=ts.cpu().numpy(), w=W.cpu().numpy(), float_img=img.cpu().numpy(),
         rows=np.array([f"{s}/{c}" for s, c in rows]))
print("calib pool", X.shape, "x range", X.min(), X.max(), "| images", tuple(img.shape))
