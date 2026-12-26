"""MLX against PyTorch's reference outputs.   python test_parity.py ../export_final [cpu]"""
import sys
import time

import mlx.core as mx
import numpy as np

from unigen_mlx import UniGen

if "cpu" in sys.argv:
    mx.set_default_device(mx.cpu)
folder = sys.argv[1]
z = np.load(f"{folder}/golden.npz")
i = lambda k: mx.array(z[k].astype(np.int32))
f = lambda k: mx.array(z[k])
nhwc = lambda k: mx.array(np.ascontiguousarray(z[k].transpose(0, 2, 3, 1)))
ok = True


def check(name, y, ref, limit):
    global ok
    d = float(np.abs(np.array(y) - np.array(ref)).max())
    ok &= d < limit
    print(f"{'PASS' if d < limit else 'FAIL'}  {name:34s} max difference {d:.2e} (limit {limit:g})")


print("device:", mx.default_device())
g = UniGen(folder)
c = f("c").reshape(-1, 128)
check("CondEncoder fp32", g.cond(i("style"), i("a"), i("b"), f("mix"), f("t"), f("r")), c, 1e-3)
check("UNetCore fp32", g.core(nhwc("x"), c), nhwc("v"), 1e-3)
t0 = time.time()
img = g.sample(i("s_style"), i("s_a"), f("s_w"), noise=nhwc("s_noise"))
check("full sample, 20 steps, fp32", img, nhwc("s_img"), 1e-2)
print(f"      {(time.time() - t0) / img.shape[0]:.3f} s per image")
if "cpu" not in sys.argv:       # half precision is for the Mac's GPU
    h = UniGen(folder, mx.float16)
    check("UNetCore fp16", h.core(nhwc("x"), c), nhwc("v"), 5e-2)
sys.exit(not ok)
