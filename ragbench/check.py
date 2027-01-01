"""Check tie handling, the original AHP implementation, and published aggregates."""

from evaluate import top, measure, np, Path, SPLITS, FIVE
from summarize import read, METRICS
import sys


def sanity():
    rng = np.random.default_rng(998)
    test = rng.integers(0, 6, size=(32, 240))
    assert np.array_equal(top(test), np.argsort(test, kind="stable")[:, :11])
    X, Q = rng.standard_normal((52, 32)), rng.standard_normal((9, 32))
    labels = rng.integers(0, 3, size=(9, 52))
    # Independent reference, using the original synthetic experiment implementation.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
    from order import lift, projection, scores

    def hyperboloid(V):
        return np.column_stack((np.sqrt(1 + (V * V).sum(1)), V))

    Xh, Qh = hyperboloid(X), hyperboloid(Q)
    P = projection(Xh, 16, 0, 0.0, 0.0)[0]
    Y, Z, _ = lift(Xh, Qh, P)
    full = np.argsort(scores(Xh, Qh), axis=1)
    ahp = np.argsort(scores(Y, Z), axis=1)
    stats = list(measure(X, Q, labels, 16, 1))[1]
    assert stats["method"] == "AHP"
    expected = np.mean([len(set(a[:10]) & set(b[:10])) / 10 for a, b in zip(full, ahp)])
    assert np.isclose(expected, stats["overlap10"])
    rel = [set(np.where(l == 2)[0]) for l in labels]
    assert np.isclose(
        np.mean([len(set(a[:10]) & r) / len(r) for a, r in zip(ahp, rel)]),
        stats["rel_recall10"],
    )


def check():
    data = read("results/per_seed.csv")
    agg = read("results/summary.csv")
    meta = read("results/counts.csv")
    assert len(data) == 90 * len(meta)
    for row in agg:
        enc = row["encoder"]
        domains = SPLITS if enc == "potion" else FIVE
        if row["scope"] == "five":
            domains = FIVE
        if row["scope"] == "no_cuad":
            domains = [d for d in domains if d != "cuad"]
        rows = [
            r
            for r in data
            if r["domain"] in domains
            and all(r[k] == row[k] for k in ("encoder", "method", "k", "mode"))
        ]
        assert len(rows) == len(domains) * (10 if row["method"] == "RAP" else 1)
        for metric in METRICS:
            assert (
                abs(
                    sum(float(r[metric]) for r in rows) / len(rows) - float(row[metric])
                )
                < 1.1e-8
            )
    for enc in set(r["encoder"] for r in meta):
        diag = read("results/" + enc + "_diagnosis.csv")
        raw = {
            (r["domain"], r["method"], r["seed"]): r
            for r in data
            if r["encoder"] == enc and r["mode"] == "OEM" and r["k"] == "16"
        }
        assert len(diag) == 13 * sum(r["encoder"] == enc for r in meta)
        for r in diag:
            v = raw[r["domain"], r["method"], r["seed"]]
            assert abs(float(r["overlap10"]) - float(v["overlap10"])) < 1e-8
            assert (
                abs(
                    float(r["retained_positive_recall"])
                    + float(r["new_positive_recall"])
                    - float(v["rel_recall10"])
                )
                < 1e-8
            )
    print("Verified", len(data), "rows and", len(agg), "aggregate rows.")


if __name__ == "__main__":
    sanity()
    if "--sanity-only" not in sys.argv:
        check()
