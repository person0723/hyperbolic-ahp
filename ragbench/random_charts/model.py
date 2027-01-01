"""All dictionary learning and support selection use only the document bank."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.sparse import csr_matrix


def select(A, s):
    # stable for equal magnitudes
    return np.sort(np.argsort(-np.abs(A), axis=1, kind="stable")[:, :s], axis=1)


def truncate(A, s):
    ix = select(A, s)
    H = np.zeros_like(A)
    np.put_along_axis(H, ix, np.take_along_axis(A, ix, 1), axis=1)
    return H


def polar(A):
    u, _, vt = np.linalg.svd(A, full_matrices=False)
    return u @ vt


def fit(K, B, s=13, steps=10):
    # ||K-HB.T||^2, B.T B=I. Closed-form minimization of each block.
    history = []
    for i in range(steps + 1):
        H = truncate(K @ B, s)
        history.append(np.sum(H * H))
        if i < steps:
            B = polar(K.T @ H)
    assert np.min(np.diff(history)) >= -1e-9 * max(1, history[0])
    return B, np.asarray(history)


def sketch(K, seed, r=64):
    # Gaussian sample covariance of the Klein cloud, no full eigendecomposition.
    W = np.random.default_rng(seed).standard_normal((len(K), r))
    Y = K.T @ W
    return np.linalg.svd(Y, full_matrices=False)[0]


def retained(K, B, s):
    return (truncate(K @ B, s) ** 2).sum() / (K * K).sum()


def strict(K, P, B):
    # Fixed dictionary, sorted by captured sparse energy. Prefixes in steps of four.
    n, d = K.shape
    limit = 16 * n + 15 * d
    H = truncate(K @ B, 13)
    B = B[:, np.argsort(-(H * H).sum(0), kind="stable")]
    Z = K @ B
    denom = (K * K).sum()
    best = (retained(K, P, 15), P, 15)
    for r in range(16, 65, 4):
        s = min(15, (limit - r * d) // n - 1 - (r + 31) // 32)
        if s < 1:
            continue
        score = (truncate(Z[:, :r], s) ** 2).sum() / denom
        if score > best[0]:
            best = (score, B[:, :r], s)
    return best[1:]


def pack(X, B, s):
    """Float32 basis/time/components and optional 32- or 64-bit mask, no per-row metadata."""
    n = len(X)
    r = B.shape[1]
    assert s <= r <= 64
    ix = select(X @ B, s)
    values = np.take_along_axis(X @ B, ix, 1)
    time = np.sqrt(1 + (X * X).sum(1, keepdims=True))
    payload = np.column_stack((time, values)).astype("<f4")
    masks = None
    if r > s:
        mask = np.bitwise_or.reduce(
            np.left_shift(np.uint64(1), ix.astype(np.uint64)), axis=1
        )
        masks = mask.astype("<u4" if r <= 32 else "<u8")
    return B.astype("<f4"), payload, masks


def unpack(bundle):
    B, payload, masks = bundle
    n = payload.shape[0]
    r = B.shape[1]
    s = payload.shape[1] - 1
    if masks is None:
        assert s == r
        A = payload[:, 1:].astype(float)
    else:
        cols = np.nonzero(
            ((masks[:, None].astype(np.uint64) >> np.arange(r, dtype=np.uint64)) & 1)
        )[1]
        assert len(cols) == n * s
        A = csr_matrix(
            (payload[:, 1:].astype(float).ravel(), cols, np.arange(n + 1) * s),
            shape=(n, r),
        )
    return B.astype(float), payload[:, 0].astype(float), A


def size(bundle):
    return sum(a.nbytes for a in bundle if a is not None)


def quantize(B):
    # One symmetric scale per column. No zero point.
    scale = (np.max(abs(B), axis=0) / 127).astype("<f4")
    q = np.rint(B / scale).clip(-127, 127).astype("i1")
    return q, scale


def expand(obj):
    q, scale = obj
    return q.astype(float) * scale


def strict8(K, P, B):
    n, d = K.shape
    limit = 64 * n + 15 * (d + 4)
    H = truncate(K @ B, 13)
    B = B[:, np.argsort(-(H * H).sum(0), kind="stable")]
    Z = K @ B
    denom = (K * K).sum()
    best = (retained(K, P, 15), P, 15)
    for r in [*range(16, 57, 4), 58]:
        s = min(15, (limit - r * (d + 4)) // (4 * n) - 1 - (r + 31) // 32)
        if s < 1:
            continue
        score = (truncate(Z[:, :r], s) ** 2).sum() / denom
        if score > best[0]:
            best = (score, B[:, :r], s)
    return best[1:]
