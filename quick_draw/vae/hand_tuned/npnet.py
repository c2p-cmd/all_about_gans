"""Pure-NumPy forward pass of the QuickDraw CVAE in ../cvae.py (NHWC, MLX weight layout (O, kh, kw, I)).

There is no autograd here: weights are only ever loaded, edited by hand, and run forward.
Outputs match the MLX model to within 1e-4.
"""
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from safetensors.numpy import load_file, save_file

REPO = Path(__file__).resolve().parents[3]
BASELINE_W = REPO / "GANs/GANs/Weights/cvae_epoch_120.safetensors"
LAT, K = 32, 8


def load(path=BASELINE_W):
    return {k: v.astype(np.float32).copy() for k, v in load_file(str(path)).items()}


def save(w, path):
    save_file({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in w.items()}, str(path))


def conv(x, w, b, stride=1):
    """'same'-padded conv as an im2col matmul (fast, multithreaded BLAS)."""
    kh = w.shape[1]
    p = kh // 2
    if p:
        x = np.pad(x, ((0, 0), (p, p), (p, p), (0, 0)))
    win = sliding_window_view(x, (kh, kh), axis=(1, 2))[:, ::stride, ::stride]  # N,H,W,C,kh,kw
    N, H, W, C = win.shape[:4]
    cols = np.ascontiguousarray(win).reshape(N * H * W, C * kh * kh)
    wm = w.transpose(3, 1, 2, 0).reshape(C * kh * kh, -1)
    return (cols @ wm).reshape(N, H, W, -1) + b


def relu(x):
    return np.maximum(x, 0)


def up2(x):
    return x.repeat(2, 1).repeat(2, 2)


def sigmoid(x):
    return 0.5 * (1 + np.tanh(0.5 * x))


def onehot(y):
    return np.eye(K, dtype=np.float32)[y]


def encode(w, x, y):
    h = relu(conv(x, w["encoder.conv1.weight"], w["encoder.conv1.bias"], 2))
    h = relu(conv(h, w["encoder.conv2.weight"], w["encoder.conv2.bias"], 2))
    h = relu(conv(h, w["encoder.conv3.weight"], w["encoder.conv3.bias"]))
    h = relu(conv(h, w["encoder.cond_conv.weight"], w["encoder.cond_conv.bias"]))
    h = np.concatenate([h.reshape(len(h), -1), onehot(y)], 1)
    mu = h @ w["encoder.fc_mu.weight"].T + w["encoder.fc_mu.bias"]
    logvar = h @ w["encoder.fc_logvar.weight"].T + w["encoder.fc_logvar.bias"]
    return mu, logvar


def decode_logits(w, z, y):
    f = w["decoder.conv1.weight"].shape[-1]
    h = np.concatenate([z, onehot(y)], 1) @ w["decoder.fc.weight"].T + w["decoder.fc.bias"]
    h = h.reshape(len(z), 7, 7, f)
    h = relu(conv(up2(h), w["decoder.conv1.weight"], w["decoder.conv1.bias"]))
    h = relu(conv(up2(h), w["decoder.conv2.weight"], w["decoder.conv2.bias"]))
    return conv(h, w["decoder.conv3.weight"], w["decoder.conv3.bias"])


def batched(fn, *arrs, bs=2000):
    outs = [fn(*[a[i:i + bs] for a in arrs]) for i in range(0, len(arrs[0]), bs)]
    if isinstance(outs[0], tuple):
        return tuple(np.concatenate(o) for o in zip(*outs))
    return np.concatenate(outs)


def prior_draw(w, y, rng):
    """Latent codes for labels y. Without a prior layer this is N(0, I), as in the app.
    With one (prior.mean / prior.chol / prior.pi), pick a component of the requested class and map
    z' = mean_k + chol_k @ z."""
    z = rng.standard_normal((len(y), LAT)).astype(np.float32)
    if "prior.pi" not in w:
        return z
    pi = w["prior.pi"]
    M = pi.shape[1]
    comp = np.array([c * M + rng.choice(M, p=pi[c] / pi[c].sum()) for c in y])
    return w["prior.mean"][comp] + np.einsum("nij,nj->ni", w["prior.chol"][comp], z)


def sample(w, y, seed=0):
    z = prior_draw(w, y, np.random.default_rng(seed))
    return sigmoid(batched(lambda z, y: decode_logits(w, z, y), z, y))


def bce(logits, x):
    l = logits.reshape(len(logits), -1)
    t = x.reshape(len(x), -1)
    return (np.logaddexp(0, l) - t * l).sum(1)


def nelbo(w, x, y, seed=0):
    """Held-out negative ELBO in nats (single-sample estimate)."""
    rng = np.random.default_rng(seed)
    mu, lv = batched(lambda x, y: encode(w, x, y), x, y)
    z = mu + np.exp(0.5 * lv) * rng.standard_normal(mu.shape).astype(np.float32)
    rec = batched(lambda z, y, x: bce(decode_logits(w, z, y), x), z, y, x)
    kl = -0.5 * (1 + lv - mu ** 2 - np.exp(lv)).sum(1)
    return dict(nelbo=float((rec + kl).mean()), recon=float(rec.mean()), kl=float(kl.mean()))
