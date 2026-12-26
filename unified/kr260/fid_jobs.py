"""Which images are generated for scoring. Shared by the board and the GPU machine, so that both start from
the same noise. Same classes and counts as evaluate.py: 10k per style, plus 1000 per original QuickDraw class."""
import zlib

import numpy as np

CHUNK = 250


def jobs(rows):
    """yields (set name, chunk number, row index of every image)"""
    sets = {}
    for s in ("cifar10", "quickdraw", "mnist", "fashion"):
        own = [i for i, r in enumerate(rows) if r.split("/")[0] == s]
        sets[s] = np.tile(own, 10_000 // len(own) + 1)[:10_000]
    sets["qd8"] = np.repeat([i for i, r in enumerate(rows) if r.startswith("quickdraw/")][:8], 1000)
    for k in range(40):         # interleaved, so a partial run already covers every set
        for name, y in sets.items():
            if k * CHUNK < len(y):
                yield name, k, y[k * CHUNK:(k + 1) * CHUNK]


def noise_for(name, k):
    r = np.random.RandomState(zlib.crc32(("%s-%d" % (name, k)).encode()))
    return r.randn(CHUNK, 3, 32, 32).astype(np.float32)
