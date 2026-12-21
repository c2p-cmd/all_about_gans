"""Gradient-free 'CGAN' experiment on QuickDraw: compare the hand-tuned CVAE with a closed-form linear
generator (MPPCA), with and without a hand-written discriminator. Nothing here uses gradient descent.

    QUICKDRAW_DIR=../vae/quick_draw_data python run.py

Writes results.json and comparison.png. Takes about 8 minutes on a 4-core CPU.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HT = HERE.parent / "vae" / "hand_tuned"
sys.path.insert(0, str(HT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402

import npnet  # noqa: E402
from gan_parts import (MPPCA, GaussianDiscriminator, RandomCNNJudge, disc_features,  # noqa: E402
                       precision_recall)
from metrics import CATS, Judge, frechet, grey_ink, load_split  # noqa: E402

EVAL_REAL, SEED, N = 110_000, 2026, 1000

Xtr, Ytr = load_split(0, 10_000)
Xref, Yref = load_split(50_000, 2000)
J1 = Judge(); J2 = RandomCNNJudge(Xref, Yref)
f2ref = J2.ref; P2 = np.linalg.svd(f2ref - f2ref.mean(0), full_matrices=False)[2][:64].T
Xe, Ye = load_split(EVAL_REAL, N)
fe1, fe2 = J1.feats(Xe), J2.feats(Xe) @ P2
Y = np.repeat(np.arange(8), N).astype(np.int32)

def score(name, x, y=Y):
    f1, f2 = J1.feats(x), J2.feats(x) @ P2
    pr1 = np.mean([precision_recall(f1[y == c], fe1[Ye == c]) for c in range(8)], 0)
    pr2 = np.mean([precision_recall(f2[y == c], fe2[Ye == c]) for c in range(8)], 0)
    r = dict(name=name,
             knn_pix=J1.knn(x, y), fd_pix=np.mean([frechet(f1[y == c], fe1[Ye == c]) for c in range(8)]),
             knn_rnd=J2.knn(x, y), fd_rnd=np.mean([frechet(f2[y == c], fe2[Ye == c]) for c in range(8)]),
             prec_pix=pr1[0], rec_pix=pr1[1], prec_rnd=pr2[0], rec_rnd=pr2[1], grey=grey_ink(x)[0])
    print(json.dumps({k: round(float(v), 3) if k != "name" else v for k, v in r.items()}), flush=True)
    return r

# ---- generators
cvae_w = {**load_file(str(HT / "cvae_handtuned.safetensors")), **load_file(str(HT / "cvae_handtuned_prior16.safetensors"))}
def cvae_sample(y, seed, pi=None):
    w = dict(cvae_w); w["prior.pi"] = cvae_w["prior.pi"] if pi is None else pi
    rng = np.random.default_rng(seed); M = w["prior.pi"].shape[1]
    comp = np.array([c * M + rng.choice(M, p=w["prior.pi"][c] / w["prior.pi"][c].sum()) for c in y])
    z = rng.standard_normal((len(y), 32)).astype(np.float32)
    z = w["prior.mean"][comp] + np.einsum("nij,nj->ni", w["prior.chol"][comp], z)
    return npnet.sigmoid(npnet.batched(lambda z, y: npnet.decode_logits(w, z, y), z, y)), comp

mp = MPPCA(Xtr, Ytr, 16, 32)
def mppca_sample(y, seed, pi=None):
    return mp.sample(y, seed=seed, k=12.0, return_comp=True, pi=pi)


# ---- final comparison on untouched rows (tuning used rows 100k+, seed 123)
Xreal, Yreal = load_split(115_000, N)
res = [score("real drawings (unseen)", Xreal, Yreal)]
Xdr, Ydr = load_split(20_000, 4000); fdr = disc_features(Xdr); YD = np.repeat(np.arange(8), 4000).astype(np.int32)
xcv, _ = cvae_sample(Y, SEED); res.append(score("hand-tuned CVAE (16-mix prior + sharpen)", xcv))
xm, _ = mppca_sample(Y, SEED); res.append(score("linear generator (MPPCA)", xm))
D = GaussianDiscriminator(fdr, Ydr, disc_features(mppca_sample(YD, 1)[0]), YD, dims=16, ridge=0.1)
Y2 = np.repeat(np.arange(8), 2 * N).astype(np.int32); xc, _ = mppca_sample(Y2, SEED + 1); lg = D.logit(disc_features(xc), Y2)
keep = np.concatenate([np.where(Y2 == c)[0][np.argsort(-lg[Y2 == c])[:N]] for c in range(8)])
xmd = xc[keep]; res.append(score("MPPCA + hand-built discriminator filter (top 50%)", xmd, Y2[keep]))
Dc = GaussianDiscriminator(fdr, Ydr, disc_features(cvae_sample(YD, 1)[0]), YD, dims=16, ridge=0.1)
xc2, _ = cvae_sample(Y2, SEED + 1); lg2 = Dc.logit(disc_features(xc2), Y2)
keep2 = np.concatenate([np.where(Y2 == c)[0][np.argsort(-lg2[Y2 == c])[:N]] for c in range(8)])
res.append(score("hand-tuned CVAE + discriminator filter (top 50%)", xc2[keep2], Y2[keep2]))
json.dump(res, open(HERE / "results.json", "w"), indent=1, default=float)
first = lambda Yv: np.concatenate([np.where(Yv == c)[0][:12] for c in range(8)])
panels = [("Real drawings (unseen)", Xreal[first(Yreal)]), ("Hand-tuned CVAE", xcv[first(Y)]),
          ("Linear generator (MPPCA)", xm[first(Y)]), ("MPPCA + hand-built D filter", xmd[first(Y2[keep])])]
fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
for ax, (t, s) in zip(axes, panels):
    g = s.reshape(8, 12, 28, 28).transpose(0, 2, 1, 3).reshape(224, 336)
    ax.imshow(1 - g, cmap="gray", vmin=0, vmax=1); ax.set_title(t, fontsize=13); ax.set_xticks([])
    ax.set_yticks(np.arange(8) * 28 + 14); ax.set_yticklabels(CATS if ax is axes[0] else [""] * 8, fontsize=11)
    for sp in ax.spines.values(): sp.set_visible(False)
plt.tight_layout(); plt.savefig(HERE / "comparison.png", dpi=110)
