"""Hand-written weight edits for the QuickDraw CVAE. No gradient descent anywhere.

Every edit is either a number picked by hand or a closed-form statistic (a mean, a covariance,
a Cholesky factor, a k-means split) of what the trained encoder already outputs.
"""
import numpy as np

LAT, K = 32, 8


def _copy(w):
    return {k: v.copy() for k, v in w.items()}


def sharpen(w, k=2.0, d=0.0):
    """logit -> k * (logit + d). Scaling the last conv's weights and bias makes the sigmoid steeper,
    so strokes come out crisp instead of grey and smudged. d would move the ink threshold (d=0 was best)."""
    w = _copy(w)
    w["decoder.conv3.weight"] *= k
    w["decoder.conv3.bias"] = k * (w["decoder.conv3.bias"] + d)
    return w


def truncate(w, t):
    """Truncation trick folded into the weights: z -> t*z, i.e. scale decoder.fc's latent columns."""
    w = _copy(w)
    w["decoder.fc.weight"][:, :LAT] *= t
    return w


def kmeans(X, M, iters=50, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), M, replace=False)]
    for _ in range(iters):
        a = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.stack([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(M)])
    return a


def prior_layer(w, mu, logvar, y, M=16, t=1.0):
    """Architecture tweak: a hand-built 'prior layer' in front of the unchanged decoder.

    The app samples z ~ N(0, I) for every class, but the decoder was only ever fed codes from the
    encoder, and each class's codes sit in their own region (per-class variances range 0.4 to 3.6).
    This replaces N(0, I) with M Gaussians per class, fitted in closed form to the encoder's aggregate
    posterior: split the class's codes with k-means, then for each cluster take
        mean_k = mean(mu),   cov_k = cov(mu) + mean(exp(logvar)),   chol_k = cholesky(cov_k)
    Sampling becomes z' = mean_k + t * chol_k @ z with z ~ N(0, I), so the app still draws N(0, I) noise.
    M=1 is a single Gaussian per class.
    """
    w = _copy(w)
    means, chols, pis = [], [], []
    for c in range(K):
        Mu, Lv = mu[y == c], logvar[y == c]
        a = kmeans(Mu, M, seed=c) if M > 1 else np.zeros(len(Mu), int)
        pis.append(np.bincount(a, minlength=M) / len(a))
        for j in range(M):
            S = np.cov(Mu[a == j], rowvar=False) + np.diag(np.exp(Lv[a == j]).mean(0))
            means.append(Mu[a == j].mean(0))
            chols.append(t * np.linalg.cholesky(S))
    w["prior.mean"] = np.array(means, np.float32)  # [8*M, 32]
    w["prior.chol"] = np.array(chols, np.float32)  # [8*M, 32, 32] lower-triangular
    w["prior.pi"] = np.array(pis, np.float32)      # [8, M] mixing weights per class
    return w
