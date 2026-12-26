"""Build the hand-tuned QuickDraw CVAE weights and compare them with the shipped ones.

    QUICKDRAW_DIR=../quick_draw_data python run.py

Needs numpy, scipy, safetensors and matplotlib only. There is no training step.
"""
import json
from pathlib import Path

import numpy as np

import edits
import npnet
from metrics import CATS, Judge, grey_ink, load_split, nn_train_dist

OUT = Path(__file__).parent

# 1. Closed-form statistics of the trained encoder on the rows it was trained on.
base = npnet.load()
Xtr, Ytr = load_split(0, 10_000)
mu, lv = npnet.batched(lambda x, y: npnet.encode(base, x, y), Xtr, Ytr)

# 2. Hand-written variants.
variants = {
    "shipped weights (cvae_epoch_120)": base,
    "sharpen x2 (drop-in)": edits.sharpen(base, 2),
    "truncate 0.9 + sharpen x2 (drop-in)": edits.sharpen(edits.truncate(base, 0.9), 2),
    "class Gaussian prior": edits.prior_layer(base, mu, lv, Ytr, M=1),
    "class Gaussian prior + sharpen x2": edits.sharpen(edits.prior_layer(base, mu, lv, Ytr, M=1), 2),
    "8-mixture prior + sharpen x2": edits.sharpen(edits.prior_layer(base, mu, lv, Ytr, M=8), 2),
    "16-mixture prior + sharpen x2": edits.sharpen(edits.prior_layer(base, mu, lv, Ytr, M=16), 2),
}

# 3. Evaluate on rows the CVAE never saw (row 50k+ for the judge, 110k+ for the real reference).
judge = Judge()
Xr, Yr = load_split(110_000, 1000)
Xho, Yho = load_split(112_000, 1000)
first = lambda Y, n: np.concatenate([np.where(Y == c)[0][:n] for c in range(8)])

rows = []
g, ink = grey_ink(Xho)
s = first(Yho, 250)
rows.append(dict(name="real drawings (unseen)", knn=judge.knn(Xho, Yho), fd=judge.fd(Xho, Yho, Xr, Yr),
                 grey=g, ink=ink, nn_train=nn_train_dist(Xho[s], Yho[s], Xtr, Ytr)))
Y = np.repeat(np.arange(8), 1000).astype(np.int32)
grids = {"Real drawings (unseen)": Xho[first(Yho, 12)]}
for name, w in variants.items():
    x = npnet.sample(w, Y, seed=2026)
    g, ink = grey_ink(x)
    s = first(Y, 250)
    rows.append(dict(name=name, knn=judge.knn(x, Y), fd=judge.fd(x, Y, Xr, Yr), grey=g, ink=ink,
                     nn_train=nn_train_dist(x[s], Y[s], Xtr, Ytr)))
    grids[name] = x[first(Y, 12)]
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()}), flush=True)

# Likelihood side effect: sharpening makes the decoder over-confident.
nll = {k: npnet.nelbo(edits.sharpen(base, k), Xr[::4], Yr[::4])["nelbo"] for k in (1, 1.5, 2)}
print("held-out -ELBO (nats) by sharpen factor:", {k: round(v, 1) for k, v in nll.items()})
json.dump(dict(results=rows, heldout_nelbo_by_sharpen=nll), open(OUT / "results.json", "w"), indent=1)

# 4. Save the recommended weights (16-mixture prior + sharpen x2) as two files:
#    the decoder/encoder (same keys and shapes as the shipped file, so it loads as-is) and the prior layer.
best = variants["16-mixture prior + sharpen x2"]
npnet.save({k: v for k, v in best.items() if not k.startswith("prior.")}, OUT / "cvae_handtuned.safetensors")
npnet.save({k: v for k, v in best.items() if k.startswith("prior.")}, OUT / "cvae_handtuned_prior16.safetensors")

# 5. Comparison figure.
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

show = ["Real drawings (unseen)", "shipped weights (cvae_epoch_120)", "class Gaussian prior + sharpen x2",
        "16-mixture prior + sharpen x2"]
fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
for ax, t in zip(axes, show):
    im = grids[t].reshape(8, 12, 28, 28).transpose(0, 2, 1, 3).reshape(8 * 28, 12 * 28)
    ax.imshow(1 - im, cmap="gray", vmin=0, vmax=1)
    ax.set_title(t, fontsize=13)
    ax.set_xticks([])
    ax.set_yticks(np.arange(8) * 28 + 14)
    ax.set_yticklabels(CATS if ax is axes[0] else [""] * 8, fontsize=11)
    for sp in ax.spines.values():
        sp.set_visible(False)
plt.tight_layout()
plt.savefig(OUT / "comparison.png", dpi=110)
