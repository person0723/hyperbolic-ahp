"""Random rank-k sketches in the eigenbasis of the Klein second moment."""
import numpy as np


def spectrum(U, r):
    # r in curvature-normalized units
    X = U * np.tanh(r)[:, None]
    lam, V = np.linalg.eigh(X.T @ X / len(X))
    return lam[::-1].clip(0), V[:, ::-1]


def allocation(lam, k, beta):
    """Return exact head size, middle frame diagonal and middle level."""
    if not 0 < k < len(lam) or not beta >= 0:
        raise ValueError('Require 0<k<d and beta>=0')
    if beta == 0 or lam[k] == 0:
        return k, np.empty(0), 0.
    inv = 1. / beta
    lo, hi = 0., 2 * lam.sum()
    for _ in range(80):
        tau = (lo + hi) / 2
        f = ((1 + inv) * lam / tau - inv).clip(0, 1)
        if f.sum() > k:
            lo = tau
        else:
            hi = tau
    tau = hi
    h = min(k, int((lam >= tau).sum()))
    if h == k:
        return k, np.empty(0), 0.
    f = ((1 + inv) * lam[h:] / tau - inv).clip(0, 1)
    f = f[f > 1.e-13]
    assert abs(f.sum() - (k-h)) < 1.e-9
    return h, f, tau


def frame(f, rng):
    """Construct F F^T = I and diag(F^T F) = f via planar rotations."""
    a = f.copy()
    active = list(rng.permutation(len(a)))
    undo = []
    while len(active) > 1:
        i, j = active.pop(), active.pop()
        x, y = a[i], a[j]
        if x+y <= 1:
            a[i], a[j] = x+y, 0.
            active.append(i)
        else:
            a[i], a[j] = 1., x+y-1
            active.append(j)
        gap = a[i] - a[j]
        c2 = np.clip((x-a[j])/gap, 0., 1.) if gap > 1.e-15 else 1.
        undo.append((i, j, np.sqrt(c2), np.sqrt(1-c2)))
    ones = np.flatnonzero(a > .5)
    F = np.zeros((len(a), len(ones)))
    F[ones, np.arange(len(ones))] = 1.
    for i, j, c, s in reversed(undo):
        F[i], F[j] = c*F[i]+s*F[j], -s*F[i]+c*F[j]
    F *= rng.choice([-1., 1.], len(a))[:, None]
    return F.T


def sketch(lam, V, k, beta, rng, style='frame'):
    h, f, tau = allocation(lam, k, beta)
    m = len(f)
    head = V[:, :h].T
    if not m:
        return head, h, 0
    if style == 'frame':
        F = frame(f, rng)
    elif style == 'sample':
        # Systematic sampling with marginals f_i; at most one pick per bin.
        idx = np.searchsorted(f.cumsum(), np.arange(k-h) + rng.random())
        F = np.zeros((k-h, m))
        F[np.arange(k-h), idx] = 1.
    else:
        raise ValueError(style)
    assert F.shape == (k-h, m)
    tail = (F * np.sqrt(tau / lam[h:h+m])) @ V[:, h:h+m].T
    return np.vstack((head, tail)), h, m


def fit(U, r, k, beta=1., seed=0):
    """Input rows normalized, r=sqrt(c) times geodesic radii."""
    return sketch(*spectrum(U, r), k, beta, np.random.default_rng(seed))[0]


def project(U, A):
    Y = U @ A.T
    s = np.linalg.norm(Y, axis=1, keepdims=True)
    if not np.isfinite(s).all() or np.any(s < 1.e-12):
        raise ValueError("Degenerate image; change draw or model and validate again")
    return Y/s


def keep_head(U, A, h):
    """A[:h] is an orthonormal block, A[h:] annihilates that span."""
    Y = U @ A.T
    T = Y[:, h:]
    radius = np.sqrt(np.maximum(0., 1.-np.sum(Y[:, :h]**2, axis=1)))
    norm = np.linalg.norm(T, axis=1)
    if np.any((norm < 1.e-12) & (radius > 1.e-7)):
        raise ValueError('Degenerate tail')
    T *= (radius / np.maximum(norm, 1.e-100))[:, None]
    return Y


def gaussian_tail(V, h, G, orthogonal=False):
    P = V[:, :h].T
    W = G[h:] - (G[h:] @ P.T) @ P
    if orthogonal:
        W = np.linalg.qr(W.T, mode='reduced')[0].T
    return np.vstack([P, W])
