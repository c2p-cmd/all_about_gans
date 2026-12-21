"""Gradient-free 'CGAN' parts: a closed-form generator, a hand-written discriminator, and the
adversarial step done by reweighting/rejection instead of gradient descent."""
import numpy as np
from npnet import conv

K = 8

# ---------------------------------------------------------------- hand-written discriminator features
# Oriented edge detectors written by hand (Sobel-style, 4 orientations), split into +/- polarity
# so a stroke's two sides are distinguished, plus a plain 'ink' channel and a 3x3 'corner/end' filter.
_s = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32) / 4
_d = np.array([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]], np.float32) / 4
_lap = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], np.float32) / 8
FILTERS = np.stack([_s, _s.T, _d, _d[:, ::-1], _lap])           # 5 x 3 x 3
W_EDGE = FILTERS[:, :, :, None]                                     # (O, kh, kw, I=1) MLX layout


def disc_features(x):
    """x: [N,28,28,1] in [0,1] -> [N, 11*7*7] hand-crafted features (fixed conv + rectify + 4x4 avg pool)."""
    e = conv(x, W_EDGE, np.zeros(5, np.float32))                   # N,28,28,5
    h = np.concatenate([np.maximum(e, 0), np.maximum(-e, 0), x], -1)   # 11 channels
    N = len(x)
    return h.reshape(N, 7, 4, 7, 4, 11).mean((2, 4)).reshape(N, -1)


class GaussianDiscriminator:
    """Closed-form quadratic discriminant per class: log D/(1-D) = log N(f; real) - log N(f; fake),
    in a PCA subspace of the hand-written features. 'Training' = means and covariances."""

    def __init__(self, f_real, y_real, f_fake, y_fake, dims=48, ridge=1e-3):
        mu = f_real.mean(0)
        self.mu = mu
        self.P = np.linalg.svd(f_real[::4] - mu, full_matrices=False)[2][:dims].T
        self.cls = []
        for c in range(K):
            parts = []
            for f in (f_real[y_real == c], f_fake[y_fake == c]):
                g = (f - mu) @ self.P
                m = g.mean(0)
                S = np.cov(g, rowvar=False)
                S += ridge * np.trace(S) / dims * np.eye(dims)
                L = np.linalg.cholesky(S)
                parts.append((m, L, 2 * np.log(np.diag(L)).sum()))
            self.cls.append(parts)

    @staticmethod
    def _logpdf(g, m, L, logdet):
        u = np.linalg.solve(L, (g - m).T)
        return -0.5 * ((u ** 2).sum(0) + logdet)

    def logit(self, f, y):
        g = (f - self.mu) @ self.P
        out = np.zeros(len(f))
        for c in range(K):
            i = y == c
            if i.any():
                (mr, Lr, dr), (mf, Lf, df) = self.cls[c]
                out[i] = self._logpdf(g[i], mr, Lr, dr) - self._logpdf(g[i], mf, Lf, df)
        return out


# ---------------------------------------------------------------- the adversarial step, gradient-free
def reweight_components(pi, comp_of_sample, logits, alpha=1.0):
    """Generator weight edit driven by the discriminator: pi_k <- pi_k * E_k[(D/(1-D))^alpha], renormalised
    per class. comp_of_sample indexes the flat component list (class*M + j)."""
    M = pi.shape[1]
    r = np.exp(alpha * np.clip(logits - np.median(logits), -20, 20))
    num = np.bincount(comp_of_sample, weights=r, minlength=pi.size)
    cnt = np.bincount(comp_of_sample, minlength=pi.size)
    mean_r = np.where(cnt > 0, num / np.maximum(cnt, 1), 0).reshape(K, M)
    new = pi * mean_r
    return (new / new.sum(1, keepdims=True)).astype(np.float32)


def rejection_select(logits, y, keep_frac, alpha=1.0, seed=0):
    """Discriminator rejection sampling (Azadi et al. 2019), as importance resampling without replacement:
    within each class keep `keep_frac` of the candidates, drawn with weight (D/(1-D))^alpha."""
    rng = np.random.default_rng(seed)
    keep = []
    for c in range(K):
        idx = np.where(y == c)[0]
        l = alpha * logits[idx]
        w = np.exp(l - l.max()) + 1e-12
        n = int(round(keep_frac * len(idx)))
        keep.append(rng.choice(idx, n, replace=False, p=w / w.sum()))
    return np.concatenate(keep)


# ---------------------------------------------------------------- a different generator: mixture of PPCA
class MPPCA:
    """Per-class mixture of probabilistic PCA in pixel space, fitted in closed form
    (k-means split, then eigendecomposition per cluster; Tipping & Bishop's ML solution).
    Generator architecture: x = sharpen(mu_k + W_k z), z ~ N(0, I_q). A one-layer linear generator per component."""

    def __init__(self, X, Y, M=16, q=24, seed=0):
        self.M, self.q = M, q
        self.mu, self.W, pis = [], [], []
        for c in range(K):
            Xc = X[Y == c].reshape(-1, 784)
            a = kmeans_fast(Xc, M, seed=seed + c)
            pis.append(np.bincount(a, minlength=M) / len(a))
            for j in range(M):
                Z = Xc[a == j]
                m = Z.mean(0)
                lam, U = np.linalg.eigh(np.cov(Z, rowvar=False))
                lam, U = lam[::-1], U[:, ::-1]
                s2 = lam[q:].mean()
                self.mu.append(m)
                self.W.append(U[:, :q] * np.sqrt(np.maximum(lam[:q] - s2, 0)))
        self.mu, self.W = np.array(self.mu, np.float32), np.array(self.W, np.float32)
        self.pi = np.array(pis, np.float32)

    def sample(self, y, seed=0, k=1.0, thr=0.5, t=1.0, return_comp=False, pi=None):
        rng = np.random.default_rng(seed)
        pi = self.pi if pi is None else pi
        comp = np.array([c * self.M + rng.choice(self.M, p=pi[c]) for c in y])
        z = rng.standard_normal((len(y), self.q)).astype(np.float32) * t
        x = self.mu[comp] + np.einsum("npq,nq->np", self.W[comp], z)
        x = np.clip(x, 0, 1) if k == 1.0 else 1 / (1 + np.exp(-k * (x - thr)))  # hand-picked output nonlinearity
        x = x.reshape(-1, 28, 28, 1).astype(np.float32)
        return (x, comp) if return_comp else x


def kmeans_fast(X, M, iters=30, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), M, replace=False)]
    x2 = (X ** 2).sum(1)
    for _ in range(iters):
        a = (x2[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]).argmin(1)
        C = np.stack([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(M)])
    return a


# ---------------------------------------------------------------- extra metric: precision / recall
def precision_recall(fake, real, k=5):
    """Kynkaanniemi et al. 2019 improved precision/recall on given feature vectors.
    precision: share of fakes inside the real manifold (quality); recall: share of reals inside the fake
    manifold (diversity / coverage). Catches the mode-dropping that resampling could cause."""
    def radii(A):
        D = sqd(A, A)
        return np.sqrt(np.sort(D, 1)[:, k])

    def sqd(A, B):
        return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0)

    rr, rf = radii(real), radii(fake)
    prec = (np.sqrt(sqd(fake, real)) <= rr[None]).any(1).mean()
    rec = (np.sqrt(sqd(real, fake)) <= rf[None]).any(1).mean()
    return float(prec), float(rec)


# ---------------------------------------------------------------- second, independent judge: random CNN
class RandomCNNJudge:
    """Features from a CNN with fixed random (He-init) weights - nothing learned. Random conv features are a
    known, weaker-but-unbiased stand-in for Inception features, and they are neither the pixel-PCA space of
    the first judge nor the hand-written edge space the discriminator uses."""

    def __init__(self, ref_X, ref_Y, seed=1234):
        rng = np.random.default_rng(seed)
        he = lambda o, i: (rng.standard_normal((o, 3, 3, i)) * np.sqrt(2 / (9 * i))).astype(np.float32)
        self.w = [he(32, 1), he(64, 32), he(128, 64)]
        f = self.raw(ref_X)
        self.m, self.s = f.mean(0), f.std(0) + 1e-6
        self.ref = self._norm(f)
        self.ref_n = self.ref / np.linalg.norm(self.ref, axis=1, keepdims=True)
        self.Yref = ref_Y

    def raw(self, x, bs=2000):
        out = []
        for i in range(0, len(x), bs):
            h = x[i:i + bs] * 2 - 1
            feats = []
            for j, w in enumerate(self.w):
                h = np.maximum(conv(h, w, np.zeros(w.shape[0], np.float32), stride=2 if j else 1), 0)
                feats.append(h.mean((1, 2)))
            n = len(h)
            feats.append(h[:, :6, :6].reshape(n, 2, 3, 2, 3, -1).mean((2, 4)).reshape(n, -1))
            out.append(np.concatenate(feats, 1))
        return np.concatenate(out)

    def _norm(self, f):
        return (f - self.m) / self.s

    def feats(self, x):
        return self._norm(self.raw(x))

    def knn(self, x, y, k=10):
        f = self.feats(x)
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        idx = np.argpartition(-(f @ self.ref_n.T), k, axis=1)[:, :k]
        return float((np.array([np.bincount(v, minlength=8).argmax() for v in self.Yref[idx]]) == y).mean())
