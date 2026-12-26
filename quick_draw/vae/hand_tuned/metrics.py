"""Gradient-free sample-quality metrics (no trained judge network).

- knn:  class fidelity. A 10-NN classifier on PCA-64 features of real drawings labels each sample;
        the score is how often that label is the class we asked for.
- fd:   realism plus diversity. Per-class Frechet distance between generated and real drawings
        in PCA-64 space, averaged over classes (like FID, but with PCA features instead of Inception).
- grey: fraction of pixels in (0.15, 0.85). Real QuickDraw is crisp, so it has few grey pixels.
- ink:  mean pixel value (should match real drawings).
"""
import os

import numpy as np
from scipy import linalg

CATS = ["cat", "basketball", "bird", "sword", "ice cream", "mug", "fish", "stop sign"]
DATA = os.environ.get("QUICKDRAW_DIR", os.path.join(os.path.dirname(__file__), "..", "quick_draw_data"))


def load_split(start, n):
    """Rows [start, start+n) of every class. The CVAE was trained on rows [0, 10000)."""
    xs, ys = [], []
    for i, c in enumerate(CATS):
        d = np.load(os.path.join(DATA, f"{c}.npy"), mmap_mode="r")[start:start + n]
        xs.append(np.asarray(d, dtype=np.float32).reshape(-1, 28, 28, 1) / 255.0)
        ys.append(np.full(len(d), i, np.int32))
    return np.concatenate(xs), np.concatenate(ys)


class Judge:
    def __init__(self, ref_start=50_000, ref_n=4000, dims=64, seed=0):
        Xref, self.Yref = load_split(ref_start, ref_n)
        flat = Xref.reshape(len(Xref), -1)
        self.mean = flat.mean(0)
        rng = np.random.default_rng(seed)
        sub = flat[rng.choice(len(flat), 12000, replace=False)] - self.mean
        self.P = np.linalg.svd(sub, full_matrices=False)[2][:dims].T
        ref = self.feats(Xref)
        self.ref_n = ref / np.linalg.norm(ref, axis=1, keepdims=True)

    def feats(self, imgs):
        return (imgs.reshape(len(imgs), -1) - self.mean) @ self.P

    def knn(self, imgs, labels, k=10):
        f = self.feats(imgs)
        f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-8
        preds = []
        for i in range(0, len(f), 1000):
            idx = np.argpartition(-(f[i:i + 1000] @ self.ref_n.T), k, axis=1)[:, :k]
            preds += [np.bincount(v, minlength=8).argmax() for v in self.Yref[idx]]
        return float((np.array(preds) == labels).mean())

    def fd(self, imgs, labels, real, real_y):
        fg, fr = self.feats(imgs), self.feats(real)
        return float(np.mean([frechet(fg[labels == c], fr[real_y == c]) for c in range(8)]))


def frechet(a, b):
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs = linalg.sqrtm(s1 @ s2).real
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(s1 + s2 - 2 * cs))


def grey_ink(imgs):
    return float(((imgs > 0.15) & (imgs < 0.85)).mean()), float(imgs.mean())


def nn_train_dist(imgs, labels, Xtr, Ytr):
    """Median pixel-L2 distance to the nearest training drawing of the same class (copy check)."""
    d = []
    for c in range(8):
        A, B = imgs[labels == c].reshape(-1, 784), Xtr[Ytr == c].reshape(-1, 784)
        D = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
        d.append(np.sqrt(np.maximum(D.min(1), 0)))
    return float(np.median(np.concatenate(d)))
