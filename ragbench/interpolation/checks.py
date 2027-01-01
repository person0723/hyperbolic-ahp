"""Small exhaustive verification, independent of the large retrieval runs."""

from solver import (
    coefficients,
    length_parts,
    changes,
    sweep,
    curve,
    local_loss,
    ls_best,
    np,
)


def check():
    rng = np.random.default_rng(146)
    # Competitor (x-.2)(x-.8) moves ahead, then drops behind again.
    f, events = changes(
        np.array([0.0, 0.16]), np.array([0.0, -1.0]), np.array([0.0, 1.0]), 0, 1
    )
    assert f == 1 and np.allclose(events, [[0.2, -1], [0.8, 1]])
    # A double root does not change ordering on neighboring intervals.
    assert changes(
        np.array([0.0, 0.25]), np.array([0.0, -1.0]), np.array([0.0, 1.0]), 0, 1
    ) == (1, ())
    # Permanent tie, broken by index. Linear crossing with a third document.
    assert changes(
        np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -2.0]), np.zeros(3), 1, 2
    ) == (1, [(0.5, -1)])
    assert ls_best(np.zeros(5)) == 0
    for _ in range(25):
        X, Q = rng.normal(size=(24, 9)), rng.normal(size=(3, 9))
        P = np.linalg.qr(rng.normal(size=(9, 4)))[0]
        truth, c, b, a = coefficients(X, Q, P)
        Y, dY = length_parts(X @ P, X)
        Z, dZ = length_parts(Q @ P, Q)
        s = np.sqrt(1 + (Q * Q).sum(1))
        t = np.sqrt(1 + (X * X).sum(1))
        L = local_loss(truth, c, b, a)
        best = ls_best(L)
        poly = np.polynomial.Polynomial(L)
        assert poly(best) <= np.min(poly(np.linspace(0, 1, 1001))) + 1e-9
        for alpha in (0, 0.1, 0.47, 0.83, 1):
            y, z = Y + alpha * dY, Z + alpha * dZ
            rho = np.sqrt(np.maximum(t * t - 1 - (y * y).sum(1), 0))
            scale = np.sqrt(s * s - (z * z).sum(1))
            F = np.column_stack([t, y, rho])
            G = np.column_stack([s, z, np.zeros(len(s))]) / scale[:, None]
            lorentz = (G[:, :1] @ F[:, :1].T - G[:, 1:] @ F[:, 1:].T) * scale[:, None]
            h = c + alpha * b + alpha**2 * a
            assert np.allclose(lorentz, h, atol=1e-12)
            for A in (F, G):
                assert np.allclose(A[:, 0] ** 2 - (A[:, 1:] ** 2).sum(1), 1.0)
            error = np.take_along_axis(h - truth, np.argsort(truth, axis=1), 1)
            assert np.isclose(
                poly(alpha),
                ((error[:, :10, None] - error[:, None, 10:20]) ** 2).sum() / 100,
            )
        marked = rng.random(len(X)) < 0.3
        marked[0] = True
        C = curve(*sweep(truth[0], c[0], b[0], a[0], marked, 5))
        # Brute force all pairs on a small bank, not just watched documents.
        roots = [0.0, 1.0]
        for i in range(len(X)):
            for j in range(i):
                r = np.roots([v[0, i] - v[0, j] for v in (a, b, c)])
                roots.extend(
                    x.real for x in r if abs(x.imag) < 1e-12 and 0 < x.real < 1
                )
        roots = np.unique(roots)
        m = (roots[:-1] + roots[1:]) / 2
        H = c[0] + m[:, None] * b[0] + m[:, None] ** 2 * a[0]
        ix = H.argsort(axis=1)[:, :5]
        gold = truth[0].argsort()[:5]
        vals = np.column_stack(
            [np.isin(ix, gold).mean(1), marked[ix].sum(1) / marked.sum()]
        )
        assert np.allclose(C.value(m), vals)
        for w in ([1, 0], [0, 1], [0.5, 0.5]):
            assert np.isclose(C.best(w)[3], (vals @ w).max())
    print("Passed all-pair, tie, quartic and Lorentz checks.")


if __name__ == "__main__":
    check()
