"""Check the demo engine against the reference outputs.

python check.py model                  # CondEncoder only, no DPU needed
python check.py model <deploy folder>  # on the board: also full images against run_board.py's scoring images
"""

import os
import sys

import numpy as np

from engine import CondEncoder, Engine

model = sys.argv[1]
g = np.load(os.path.join(model, "cond_golden.npz"))
c = CondEncoder(os.path.join(model, "cond.npz"))(*(g[k] for k in ("style", "a", "b", "mix", "t", "r")))
d = np.abs(c - g["c"][:, :, 0, 0]).max()
print("CondEncoder vs PyTorch: max difference %.2e (limit 1e-4)" % d)
ok = d < 1e-4
if len(sys.argv) > 2:
    # The scoring images: made on the DPU by run_board.py from known noise.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[2]))))
    from fid_jobs import jobs, noise_for

    e, seen = Engine(model), set()
    names = np.load(os.path.join(sys.argv[2], "board.npz"))["rows"]
    for name, k, rows in jobs([str(r) for r in names]):
        path = os.path.join(sys.argv[2], "fid", "%s_%03d.npy" % (name, k))
        if name in seen or not os.path.exists(path):
            continue
        seen.add(name)
        style, cls = str(names[rows[0]]).split("/")
        for _, x, s in e.sample(style, cls, noise=noise_for(name, k)[:1].transpose(0, 2, 3, 1)):
            pass
        diff = np.abs(np.round((np.clip(x[0], -1, 1) + 1) * 127.5) - np.load(path)[0])
        print("%-20s difference: mean %.3f, max %d of 255; %.3f s" % (style + "/" + cls, diff.mean(), diff.max(), s))
        ok &= bool(diff.mean() < 1)
    ok &= bool(seen)
print("PASS" if ok else "FAIL")
sys.exit(not ok)
