"""Continuous compensation on a fixed subspace. Smaller scores are better."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from dataclasses import dataclass


def length_parts(Y, full):
    """u(a)=Y+a*dY; assume nonzero projected vectors."""
    n = np.linalg.norm(Y, axis=1, keepdims=True)
    if np.any(n < 1e-13):
        raise ValueError("zero projection: direction undefined")
    return Y, Y * (np.linalg.norm(full, axis=1, keepdims=True) / n - 1)


def coefficients(X, Q, P):
    Y, dY = length_parts(X @ P, X)
    Z, dZ = length_parts(Q @ P, Q)
    t = np.sqrt(1 + (X * X).sum(1))
    s = np.sqrt(1 + (Q * Q).sum(1))
    base = np.outer(s, t)
    return base - Q @ X.T, base - Z @ Y.T, -(Z @ dY.T + dZ @ Y.T), -(dZ @ dY.T)


def changes(c, b, a, i, k=10):
    """For item i return its top-k flag just right of zero, then (root, jump).
    Isolated ties use one-sided limits. Permanent ties use input order.
    """
    c = c - c[i]
    b = b - b[i]
    a = a - a[i]
    before = (c < 0) | (
        (c == 0)
        & ((b < 0) | ((b == 0) & ((a < 0) | ((a == 0) & (np.arange(len(a)) < i)))))
    )
    count = int(before.sum())
    # Bernstein hull on [0,1]. A strict sign throughout means no crossing.
    end = a + b + c
    mid = c + 0.5 * b
    if count >= k and np.count_nonzero((c < 0) & (mid < 0) & (end < 0)) >= k:
        return 0, ()
    use = (np.minimum(np.minimum(c, mid), end) <= 0) & (
        np.maximum(np.maximum(c, mid), end) >= 0
    )
    aa, bb, cc = a[use], b[use], c[use]
    disc = bb * bb - 4 * aa * cc
    quad = (aa != 0) & (disc > 0)
    lin = (aa == 0) & (bb != 0)
    # q/a and c/q avoid subtracting nearly equal numbers.
    q = -0.5 * (bb[quad] + np.copysign(np.sqrt(disc[quad]), bb[quad]))
    root = np.concatenate([q / aa[quad], cc[quad] / q, -cc[lin] / bb[lin]])
    # Δ #better competitors is minus the sign of the derivative at the root.
    sign = np.where(np.signbit(bb[quad]), -1, 1)
    jump = np.concatenate([sign, -sign, np.where(bb[lin] > 0, -1, 1)])
    ok = (root > 0) & (root < 1)
    if not ok.any():
        return int(count < k), ()
    order = np.argsort(root[ok])
    x = root[ok][order]
    j = jump[ok][order]
    ends = np.r_[np.flatnonzero(np.diff(x)), len(x) - 1]
    r = count + np.cumsum(j)[ends]
    flag = np.r_[count < k, r < k].astype(int)
    dh = np.diff(flag)
    take = dh != 0
    return int(flag[0]), list(zip(x[ends][take], dh[take]))


def sweep(truth, c, b, a, positive, k=10):
    """Sufficient events for overlap and known-positive recall, per question."""
    gold = np.argsort(truth, kind="stable")[:k]
    targets = np.flatnonzero(positive)
    weight = {int(i): [1 / k, 0.0] for i in gold}
    for i in targets:
        weight.setdefault(int(i), [0.0, 0.0])[1] = 1 / len(targets)
    initial = np.zeros(2)
    moves = []
    for i, (wo, wr) in weight.items():
        flag, events = changes(c, b, a, i, k)
        if flag:
            initial += [wo, wr]
        moves.extend((x, wo * jump, wr * jump) for x, jump in events)
    return initial, moves


@dataclass
class Curve:
    x: np.ndarray  # interval starts, including zero
    y: np.ndarray  # columns are overlap and marked recall

    def value(self, t):
        return self.y[np.searchsorted(self.x, t, side="right") - 1]

    def best(self, w):
        # Join adjacent constant-value intervals. Equal scores up to floating noise.
        v = self.y @ np.asarray(w)
        good = v >= v.max() - 1e-12
        edges = np.flatnonzero(np.diff(np.r_[False, good, False].astype(int)))
        l, r = np.r_[self.x, 1.0][edges].reshape(-1, 2).T
        j = np.argmax(r - l)
        return float((l[j] + r[j]) / 2), float(l[j]), float(r[j]), float(v.max())


def curve(initial, moves):
    z = np.asarray(moves, dtype=float).reshape(-1, 3)
    if not len(z):
        return Curve(np.array([0.0]), np.asarray(initial).reshape(1, 2))
    z = z[np.argsort(z[:, 0])]
    starts = np.r_[0, np.flatnonzero(np.diff(z[:, 0])) + 1]
    dy = np.add.reduceat(z[:, 1:], starts, axis=0)
    return Curve(
        np.r_[0.0, z[starts, 0]], np.vstack([initial, initial + np.cumsum(dy, axis=0)])
    )


def average(curves):
    initial = np.mean([c.y[0] for c in curves], axis=0)
    events = np.vstack(
        [np.column_stack((c.x[1:], np.diff(c.y, axis=0) / len(curves))) for c in curves]
    )
    return curve(initial, events)


def local_loss(truth, c, b, a, k=10):
    """Quartic coefficients of mean squared margin error, ranks 1:k vs k+1:2k."""
    ix = np.argsort(truth, axis=1, kind="stable")[:, : 2 * k]
    co = np.stack(
        [np.take_along_axis(v, ix, axis=1) for v in (c - truth, b, a)], axis=-1
    )
    err = co[:, :k, None, :] - co[:, None, k:, :]
    e = err.reshape(-1, 3)
    gram = e.T @ e / (k * k)
    return np.array(
        [
            gram[0, 0],
            2 * gram[0, 1],
            gram[1, 1] + 2 * gram[0, 2],
            2 * gram[1, 2],
            gram[2, 2],
        ]
    )


def ls_best(poly):
    g = np.polynomial.Polynomial(poly)
    roots = g.deriv().roots()
    choices = [0.0, 1.0] + [
        float(z.real) for z in roots if abs(z.imag) < 1e-9 and 0 < z.real < 1
    ]
    return min(choices, key=g)
