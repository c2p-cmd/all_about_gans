"""Four datasets in one format, held on the GPU as uint8.

    python data.py raw data        # build data/<style>.npz once

Classes are shared across styles: "cat" is the same label in QuickDraw and CIFAR-10.
"""

import gzip
import os
import pickle
import sys
import tarfile

import numpy as np

STYLES = ["quickdraw", "cifar10", "mnist", "fashion"]
QD = [
    "cat",
    "basketball",
    "bird",
    "sword",
    "ice cream",
    "mug",
    "fish",
    "stop sign",  # the original 8, same order
    "airplane",
    "car",
    "truck",
    "dog",
    "frog",
    "horse",
    "ship",
    "t-shirt",
    "pants",
    "sweater",
    "shoe",
    "bag",
]
QD_FILE = {"ship": "cruise ship", "bag": "purse"}
CIFAR = ["airplane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
FASHION = ["t-shirt", "pants", "sweater", "dress", "coat", "sandal", "shirt", "shoe", "bag", "ankle boot"]
DIGITS = [str(i) for i in range(10)]
CLASSES = QD + ["deer", "dress", "coat", "sandal", "shirt", "ankle boot"] + DIGITS
CID = {c: i for i, c in enumerate(CLASSES)}
STYLE_CLASSES = {"quickdraw": QD, "cifar10": CIFAR, "mnist": DIGITS, "fashion": FASHION}
NO_STYLE, NO_CLASS = len(STYLES), len(CLASSES)
SHARE = {"quickdraw": 0.25, "cifar10": 0.50, "mnist": 0.10, "fashion": 0.15}
QD_TRAIN = 100_000  # rows 100k+ are held out
assert len(CLASSES) == 36


def _idx(path):
    b = gzip.open(path).read()
    n = b[3]
    dims = [int.from_bytes(b[4 + 4 * i : 8 + 4 * i], "big") for i in range(n)]
    return np.frombuffer(b, np.uint8, offset=4 + 4 * n).reshape(dims)


def _ids(names, y):
    return np.array([CID[c] for c in names], np.int64)[y]


def build(raw, out):
    os.makedirs(out, exist_ok=True)
    qd = [np.load(f"{raw}/quickdraw/{QD_FILE.get(c, c)}.npy", mmap_mode="r") for c in QD]
    assert min(map(len, qd)) >= 113_000, "scoring uses rows 110k-113k"
    parts = {
        "quickdraw": dict(
            train_x=np.concatenate([np.asarray(d[:QD_TRAIN]).reshape(-1, 28, 28) for d in qd]),
            train_y=np.repeat(np.arange(len(QD)), QD_TRAIN).astype(np.int64),
            test_x=np.concatenate([np.asarray(d[110_000:113_000]).reshape(-1, 28, 28) for d in qd]),
            test_y=np.repeat(np.arange(len(QD)), 3000).astype(np.int64),
        )
    }
    for name, names in (("mnist", DIGITS), ("fashion", FASHION)):
        r = f"{raw}/{name}/"
        parts[name] = dict(
            train_x=_idx(r + "train-images-idx3-ubyte.gz"),
            train_y=_ids(names, _idx(r + "train-labels-idx1-ubyte.gz")),
            test_x=_idx(r + "t10k-images-idx3-ubyte.gz"),
            test_y=_ids(names, _idx(r + "t10k-labels-idx1-ubyte.gz")),
        )
    x, y = {}, {}
    with tarfile.open(f"{raw}/cifar-10-python.tar.gz") as t:  # checksum verified by download.sh
        for m in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
            d = pickle.load(t.extractfile(f"cifar-10-batches-py/{m}"), encoding="bytes")
            s = "test" if m == "test_batch" else "train"
            x.setdefault(s, []).append(d[b"data"].reshape(-1, 3, 32, 32))
            y.setdefault(s, []).append(np.array(d[b"labels"]))
    parts["cifar10"] = {f"{s}_x": np.concatenate(x[s]) for s in x} | {
        f"{s}_y": _ids(CIFAR, np.concatenate(y[s])) for s in y
    }
    for k, v in parts.items():
        np.savez(f"{out}/{k}.npz", **v)
        print(k, {n: (a.shape, str(a.dtype)) for n, a in v.items()}, flush=True)


def to_model(x):
    """uint8 (N,28,28) or (N,3,32,32) -> float (N,3,32,32) in [-1, 1]."""
    import torch.nn.functional as F

    x = x.float() / 127.5 - 1
    if x.ndim == 3:
        x = F.pad(x[:, None], (2, 2, 2, 2), value=-1.0).expand(-1, 3, -1, -1)
    return x


class GPUData:
    """batch(n) -> images, style, class. Rows are ordered by style; .slices says which rows are whose."""

    def __init__(self, root, device="cuda", overfit=0):
        import torch

        self.torch, self.device, self.x, self.y = torch, device, {}, {}
        for s in STYLES:
            with np.load(f"{root}/{s}.npz") as z:
                x, y = z["train_x"], z["train_y"]
                if overfit:
                    k = np.random.default_rng(0).choice(len(x), overfit // len(STYLES), replace=False)
                    x, y = x[k], y[k]
                self.x[s], self.y[s] = (
                    torch.from_numpy(np.array(x)).to(device),
                    torch.from_numpy(np.array(y)).to(device),
                )
        self.flip = not overfit
        self.held = {}
        for s in STYLES:  # 5000 held-out images per style, for the overfitting check
            with np.load(f"{root}/{s}.npz") as z:
                k = np.random.default_rng(0).permutation(len(z["test_x"]))[:5000]
                self.held[s] = tuple(torch.from_numpy(z[n][k]).to(device) for n in ("test_x", "test_y"))

    def split(self, n):
        c = {s: int(round(n * SHARE[s])) for s in STYLES}
        c["cifar10"] += n - sum(c.values())
        out, i = {}, 0
        for s in STYLES:
            out[s] = slice(i, i + c[s])
            i += c[s]
        return out

    def batch(self, n):
        torch = self.torch
        xs, ys, ss = [], [], []
        self.slices = self.split(n)
        for i, s in enumerate(STYLES):
            m = self.slices[s].stop - self.slices[s].start
            j = torch.randint(len(self.x[s]), (m,), device=self.device)
            x = to_model(self.x[s][j])
            if s == "cifar10" and self.flip:
                x = torch.where(torch.rand(m, 1, 1, 1, device=self.device) < 0.5, x.flip(3), x)
            xs.append(x)
            ys.append(self.y[s][j])
            ss.append(torch.full((m,), i, device=self.device))
        return torch.cat(xs), torch.cat(ss), torch.cat(ys)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
