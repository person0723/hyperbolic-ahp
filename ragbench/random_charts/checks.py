from model import (
    np,
    quantize,
    expand,
    strict8,
    fit,
    sketch,
    select,
    pack,
    unpack,
    size,
    retained,
    strict,
)
from itertools import combinations


def verify():
    rng = np.random.default_rng(902)
    for scale in (0.1, 1.0, 8.0):
        X = scale * rng.normal(size=(109, 70))
        Q = scale * rng.normal(size=(8, 70))
        t = np.sqrt(1 + (X**2).sum(1))
        v = np.sqrt(1 + (Q**2).sum(1))
        K = X / t[:, None]
        D, trace = fit(K, sketch(K, 42))
        assert np.allclose(D.T @ D, np.eye(64))
        assert trace[-1] >= trace[0] - 1e-10
        exact = np.linalg.svd(K, full_matrices=False)[2].T[:, :15]
        B, s = strict(K, exact, D)
        assert retained(K, B, s) >= retained(K, exact, 15) - 1e-12
        assert size(pack(X, B, s)) <= 4 * (16 * len(X) + 15 * X.shape[1])
        D8 = fit(K, sketch(K, 42, 58))[0]
        short, h = strict8(K, exact, D8)
        assert size(pack(X, short, h)[1:]) + size(quantize(short)) <= 64 * len(
            X
        ) + 15 * (X.shape[1] + 4)
        for r, s in [(58, 13), (15, 15), (32, 14), (64, 13), (64, 15)]:
            B = D[:, :r]
            raw = X @ B
            ix = select(raw, s)
            z = np.take_along_axis(raw, ix, 1)
            A = np.zeros_like(raw)
            np.put_along_axis(A, ix, z, 1)
            bundle = pack(X, B, s)
            assert size(bundle) == 4 * (
                70 * r + len(X) * (s + 1 + ((r + 31) // 32 if s != r else 0))
            )
            D32, t32, H = unpack(bundle)
            assert np.array_equal(H if s == r else H.toarray(), A.astype("f"))
            agg = np.outer(v, t) - (Q @ B) @ A.T
            packed = np.outer(v, t32) - (H @ (Q @ D32).T).T
            assert np.max(abs(agg - packed) / np.outer(v, t)) < 3e-7
            approx = expand(quantize(B))
            assert size(quantize(B)) == r * (X.shape[1] + 4)
            g8 = np.outer(v, t32) - (H @ (Q @ approx).T).T
            truth = np.outer(v, t) - Q @ X.T
            for i, I in enumerate(ix):
                U = B[:, I]
                y = Q @ U
                c = np.sqrt(v**2 - (y * y).sum(1))
                rho = np.linalg.norm(X[i] - U @ z[i])
                drift = np.linalg.norm(approx[:, I] - U, 2)
                bound = (
                    np.linalg.norm(Q - y @ U.T, axis=1) * rho
                    + v * abs(t[i] - t32[i])
                    + np.linalg.norm(Q, axis=1)
                    * (
                        drift * np.linalg.norm(z[i])
                        + (1 + drift) * np.linalg.norm(z[i] - bundle[1][i, 1:])
                    )
                )
                assert np.all(abs(g8[:, i] - truth[:, i]) <= bound + 1e-9)
                low = v / c * t[i] - (y / c[:, None]) @ z[i]
                assert np.allclose(c * low, agg[:, i])
                assert np.allclose(t[i] ** 2 - z[i] @ z[i] - rho**2, 1)
                assert np.allclose((v**2 - (y * y).sum(1)) / c**2, 1)
                assert np.all(
                    abs(agg[:, i] - truth[:, i])
                    <= np.linalg.norm(Q - y @ U.T, axis=1) * rho + 1e-9
                )
        Y = X @ D[:, :7]
        opt = np.sum(np.take_along_axis(Y, select(Y, 3), 1) ** 2, axis=1)
        brute = np.max(
            [(Y[:, j] ** 2).sum(1) for j in combinations(range(7), 3)], axis=0
        )
        assert np.allclose(brute, opt)
    print(
        "Passed support, orthogonality, monotonicity, geometry, error and byte-budget checks."
    )


if __name__ == "__main__":
    verify()
