"""Speed on this machine, and a picture of every style.   python make_grid.py ../export_final out.png [fp16]"""

import sys
import time

import mlx.core as mx
import numpy as np
from PIL import Image

from unigen_mlx import UniGen

g = UniGen(sys.argv[1], mx.float16 if "fp16" in sys.argv else mx.float32)
mx.random.seed(0)
g.generate("cifar10", "cat")  # warm-up
for style, cls in (("cifar10", "horse"), ("mnist", "7")):
    for n in (1, 16):
        ts = []
        for _ in range(3):
            t0 = time.time()
            mx.eval(g.generate(style, cls, n=n))
            ts.append((time.time() - t0) / n)
        print(f"{style:8s} batch {n:2d}: {np.median(ts):.3f} s per image")
want = [
    ("quickdraw", "cat"),
    ("quickdraw", "mug"),
    ("quickdraw", "frog"),
    ("cifar10", "horse"),
    ("cifar10", "car"),
    ("cifar10", "ship"),
    ("cifar10", "frog"),
    ("mnist", "3"),
    ("fashion", "dress"),
    ("fashion", "sandal"),
]
rows = [np.concatenate(list(np.array(g.generate(s, c, n=10))), axis=1) for s, c in want]
im = Image.fromarray((np.concatenate(rows) * 255).round().clip(0, 255).astype(np.uint8))
im.resize((im.width * 3, im.height * 3), Image.LANCZOS).save(sys.argv[2])
