"""Is the model overfitting or copying its training images?

    python memcheck.py out.png runs/a/last.pt runs/b/last.pt ...

1. Flow loss on training images vs held-out images, same noise and times.
2. For each generated CIFAR image: is its nearest neighbour among 10k training images or among the 10k
   held-out images? Without copying it is 50/50. Measured in pixels and in Inception features.
"""

import sys

import numpy as np
import torch
from PIL import Image

from data import CID, CIFAR, STYLES, to_model
from evaluate import FID, as_uint8
from flow import UniGen, sample

torch.set_grad_enabled(False)
D = "cuda"
fid = FID("data")
N = 10_000


def load(s, part, n=N, seed=0):
    with np.load(f"data/{s}.npz") as z:
        x, y = z[part + "_x"], z[part + "_y"]
    k = np.random.default_rng(seed).permutation(len(x))[:n]
    return torch.from_numpy(x[k]).to(D), torch.from_numpy(y[k]).to(D)


def feats(x):
    return torch.cat([fid.net(as_uint8(b, "cifar10").float() / 255)[0].flatten(1) for b in x.split(500)])


def nearest(q, ref, chunk=1000):
    v, i = zip(*[torch.cdist(b, ref).min(1) for b in q.split(chunk)])
    return torch.cat(v), torch.cat(i)


def loss(net, s, part, ts):
    x, y = load(s, part)
    x = to_model(x)
    st = torch.full_like(y, STYLES.index(s))
    g = torch.Generator(D).manual_seed(5)
    out = []
    for t in ts:
        e = torch.randn(x.shape, device=D, generator=g)
        tt = torch.full((len(x),), t, device=D)
        acc = []
        for i in range(0, len(x), 2000):
            k = slice(i, i + 2000)
            with torch.autocast(D, torch.bfloat16):
                v = net((1 - t) * x[k] + t * e[k], st[k], y[k], y[k], tt[k] * 0, tt[k], tt[k])
            acc.append((v.float() - (e[k] - x[k])).square().mean((1, 2, 3)))
        out.append(torch.cat(acc).mean().item())
    return np.array(out)


xtr, _ = load("cifar10", "train", 50_000)
xte, _ = load("cifar10", "test")
xtr, xte = to_model(xtr), to_model(xte)
spaces = {"pixels": lambda x: x.flatten(1), "inception": feats}
ref = {n: (f(xtr), f(xte), f(xtr.flip(3)), f(xte.flip(3))) for n, f in spaces.items()}
ts = (0.1, 0.3, 0.5, 0.7, 0.9)
tiles = []
for path in sys.argv[2:]:
    ck = torch.load(path, map_location=D, weights_only=True)
    net = UniGen(**ck["arch"]).to(D).eval()
    net.load_state_dict(ck["ema_eval"])
    print(f"\n=== {path} (step {ck['step']})")
    for s in STYLES:
        a, b = loss(net, s, "train", ts), loss(net, s, "test", ts)
        print(
            f"loss {s:10s} train {a.mean():.4f}  held-out {b.mean():.4f}  gap {100 * (b.mean() / a.mean() - 1):+.1f}%"
            f"   by t {dict(zip(ts, (100 * (b / a - 1)).round(1).tolist()))}"
        )
    y = torch.tensor([CID[c] for c in CIFAR], device=D).repeat(N // 10)
    for w in (1.0, 2.0):
        g = torch.Generator(D).manual_seed(11)
        with torch.autocast(D, torch.bfloat16):
            x = torch.cat(
                [sample(net, torch.full_like(k, STYLES.index("cifar10")), k, w=w, generator=g) for k in y.split(2000)]
            )
        for n, f in spaces.items():
            q = f(x)
            tr, te, trf, tef = ref[n]
            d10 = torch.minimum(nearest(q, tr[:N])[0], nearest(q, trf[:N])[0])
            dte = torch.minimum(nearest(q, te)[0], nearest(q, tef)[0])
            (d, i), (df, jf) = nearest(q, tr), nearest(q, trf)
            full, idx = torch.minimum(d, df), torch.where(d <= df, i, jf)
            # yardstick: how close unseen real photos are to the training set
            real = torch.minimum(nearest(te, tr)[0], nearest(te, trf)[0])
            cut = torch.quantile(real, 0.01)
            print(
                f"copy w={w} {n:9s} closer to training than held-out: {100 * (d10 < dte).float().mean():.1f}% (50 = no copying)"
                f" | nearer to a training photo than 99% of real unseen photos are: {100 * (full < cut).float().mean():.2f}% (1 expected)"
            )
            if n == "inception" and w == 2.0:
                k = full.argsort()[:12]
                near = torch.where((d <= df)[k][:, None, None, None], xtr[idx[k]], xtr[idx[k]].flip(3))
                tiles += [x[k], near]
im = ((torch.cat(tiles) + 1) * 127.5).round().clamp(0, 255).byte().reshape(len(tiles), 12, 3, 32, 32)
im = im.permute(0, 3, 1, 4, 2).reshape(len(tiles) * 32, 12 * 32, 3).cpu().numpy()
Image.fromarray(im).resize((12 * 96, len(tiles) * 96), Image.LANCZOS).save(sys.argv[1])
