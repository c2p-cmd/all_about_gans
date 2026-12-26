"""On the GPU machine: INT8 images from the KR260 against float images from the same noise.

    python score_board.py runs/x/final.pt deploy_final     # reads deploy_final/fid/*.npy
"""
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.environ.get("UNIFIED", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kr260")))
from data import CID, STYLES  # noqa: E402
from evaluate import GUIDE, Scorer, grey28  # noqa: E402
from fid_jobs import jobs, noise_for  # noqa: E402
from flow import UniGen, sample  # noqa: E402

ckpt, d = sys.argv[1:3]
ck = torch.load(ckpt, map_location="cuda", weights_only=True)
net = UniGen(**ck["arch"]).cuda().eval()
net.load_state_dict(ck["ema_eval"])
rows = [str(r) for r in np.load(f"{d}/board.npz")["rows"]]
have = {os.path.basename(p)[:-4] for p in glob.glob(f"{d}/fid/*.npy")}
F, B, Y = {}, {}, {}
for name, k, y in jobs(rows):
    if f"{name}_{k:03d}" not in have:
        continue
    s = torch.tensor([STYLES.index(rows[i].split("/")[0]) for i in y], device="cuda")
    c = torch.tensor([CID[rows[i].split("/")[1]] for i in y], device="cuda")
    w = GUIDE[rows[y[0]].split("/")[0]]
    img = sample(net, s, c, noise=torch.from_numpy(noise_for(name, k)).cuda(), w=w)
    F.setdefault(name, []).append(((img + 1) * 127.5).round().byte().cpu())
    B.setdefault(name, []).append(torch.from_numpy(np.load(f"{d}/fid/{name}_{k:03d}.npy")).permute(0, 3, 1, 2))
    Y.setdefault(name, []).append(c.cpu().numpy())
sc = Scorer("data", "raw")
res = {}
for name in F:
    f, b, y = torch.cat(F[name]), torch.cat(B[name]), np.concatenate(Y[name])
    r = {"images": len(f), "pixel_diff": float((f.float() - b.float()).abs().mean())}
    for tag, x in (("float", f), ("int8", b)):
        x = x.cuda().float() / 127.5 - 1
        if name == "qd8":
            g = grey28(x)
            r[tag] = {"knn": sc.judge.knn(g, y), "fd": sc.judge.fd(g, y, *sc.real)}
        else:
            r[tag] = {"fid": sc.fid(x, name)}
    m = "fd" if name == "qd8" else "fid"
    r["change_percent"] = 100 * (r["int8"][m] / r["float"][m] - 1)
    res[name] = r
    print(name, json.dumps(r), flush=True)
json.dump(res, open(f"{d}/int8_scores.json", "w"), indent=1)
