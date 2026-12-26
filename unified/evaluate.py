"""Scores per style.

- FID (pytorch-fid's Inception weights) for every style: generated images against the training images.
- QuickDraw's original 8 classes also get the repo's gradient-free judge (kNN and FD), with the same
  rows and sample counts as quick_draw/vae/hand_tuned/run.py, so the numbers compare directly.

    python evaluate.py --floor              # real held-out images: the best any model can score
    python evaluate.py --ckpt runs/x/last.pt
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

from data import QD, STYLE_CLASSES, STYLES, CID, to_model

# best guidance per style, from the sweeps of the two 8-hour runs
GUIDE = {"quickdraw": 1.1, "cifar10": 2.0, "mnist": 1.0, "fashion": 1.0}
HERE = os.path.dirname(os.path.abspath(__file__))


def grey28(x):
    """model output (N,3,32,32) in [-1,1] -> (N,28,28,1) in [0,1], as metrics.py expects."""
    return ((x.mean(1)[:, 2:30, 2:30] + 1) / 2).clamp(0, 1).cpu().numpy()[..., None].astype(np.float32)


def as_uint8(x, style):
    """What a viewer would see: grey styles are averaged over the 3 channels first."""
    if style != "cifar10":
        x = x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
    return ((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)


class FID:
    def __init__(self, data_root, device="cuda", n_ref=50_000):
        from pytorch_fid.inception import InceptionV3

        self.net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
        self.device, self.root, self.ref = device, data_root, {}
        for s in STYLES:
            cache = f"{data_root}/fidref_{s}_{n_ref}.npz"
            if not os.path.exists(cache):
                with np.load(f"{data_root}/{s}.npz") as z:
                    x = z["train_x"]
                    k = np.random.default_rng(0).permutation(len(x))[:n_ref]
                    m, c = self.stats(to_model(torch.from_numpy(x[np.sort(k)]).to(device)), s)
                np.savez(cache, m=m.cpu(), c=c.cpu())
            with np.load(cache) as z:
                self.ref[s] = [torch.from_numpy(z[k]).to(device) for k in "mc"]

    @torch.no_grad()
    def stats(self, x, style, bs=500):
        f = []
        for i in range(0, len(x), bs):
            f.append(self.net(as_uint8(x[i : i + bs], style).float() / 255)[0].flatten(1).double())
        f = torch.cat(f)
        return f.mean(0), torch.cov(f.T)

    def __call__(self, x, style):
        m, c = self.stats(x, style)
        mr, cr = self.ref[style]
        l, q = torch.linalg.eigh(cr)
        h = (q * l.clamp(min=0).sqrt()) @ q.T
        tr = torch.linalg.eigvalsh(h @ c @ h).clamp(min=0).sqrt().sum()
        return float(((m - mr) ** 2).sum() + c.trace() + cr.trace() - 2 * tr)


class Scorer:
    def __init__(self, data_root, raw_root, device="cuda"):
        os.environ["QUICKDRAW_DIR"] = os.path.join(raw_root, "quickdraw")
        sys.path.insert(0, os.environ.get("QD_METRICS", os.path.join(HERE, "..", "quick_draw", "vae", "hand_tuned")))
        import metrics

        assert metrics.CATS == QD[:8]
        self.metrics, self.device = metrics, device
        self.fid = FID(data_root, device)
        self.judge = metrics.Judge()
        self.real = metrics.load_split(110_000, 1000)

    def __call__(self, generate, n_fid=10_000):
        """generate(style_name, class_ids) -> images (N,3,32,32) in [-1,1]"""
        out = {}
        for s in STYLES:
            ids = [CID[c] for c in STYLE_CLASSES[s]]
            y = torch.tensor(ids, device=self.device).repeat(n_fid // len(ids) + 1)[:n_fid]
            out[f"fid/{s}"] = self.fid(generate(s, y), s)
        y = torch.arange(8, device=self.device).repeat_interleave(1000)
        x, yn = grey28(generate("quickdraw", y)), y.cpu().numpy()
        out["quickdraw8/knn"] = self.judge.knn(x, yn)
        out["quickdraw8/fd"] = self.judge.fd(x, yn, *self.real)
        out["quickdraw8/grey"], out["quickdraw8/ink"] = self.metrics.grey_ink(x)
        return out


def real_generator(data_root, device="cuda"):
    """Held-out real images posing as a model."""
    d = {}
    for s in STYLES:
        with np.load(f"{data_root}/{s}.npz") as z:
            d[s] = z["test_x"], z["test_y"]

    def gen(s, y):
        x, ty = d[s]
        y, idx = y.cpu().numpy(), np.zeros(len(y), np.int64)
        for c in np.unique(y):
            pool, w = np.where(ty == c)[0], np.where(y == c)[0]
            if s == "quickdraw":
                pool = pool[2000:] if len(w) == 1000 else pool  # rows 112k+, as in hand_tuned/run.py
            # MNIST's test set has under 1000 of some digits: those few repeat
            idx[w] = pool[np.arange(len(w)) % len(pool)]
        return to_model(torch.from_numpy(x[idx]).to(device))

    return gen


def model_generator(model, steps=20, w=None, seed=0, bs=2000):
    """w: one guidance for every style, or None for GUIDE."""
    from flow import sample

    g = torch.Generator("cuda").manual_seed(seed)

    def gen(s, y):
        out = []
        for i in range(0, len(y), bs):
            yy = y[i : i + bs]
            with torch.autocast("cuda", torch.bfloat16):
                out.append(
                    sample(
                        model,
                        torch.full_like(yy, STYLES.index(s)),
                        yy,
                        steps=steps,
                        w=GUIDE[s] if w is None else w,
                        generator=g,
                    )
                )
        return torch.cat(out)

    return gen


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--raw", default="raw")
    p.add_argument("--floor", action="store_true")
    p.add_argument("--ckpt")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--w", type=float, nargs="+", default=[2.0])
    a = p.parse_args()
    scorer = Scorer(a.data, a.raw)
    if a.floor:
        print(json.dumps(scorer(real_generator(a.data)), indent=1))
    else:
        from flow import UniGen

        ck = torch.load(a.ckpt, map_location="cuda", weights_only=True)
        model = UniGen(**ck["arch"]).cuda().eval()
        model.load_state_dict(ck["ema_eval"])
        for w in a.w:
            print(json.dumps({"w": w, **scorer(model_generator(model, a.steps, w))}, indent=1), flush=True)
