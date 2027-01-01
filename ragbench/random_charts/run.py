"""Run from ragbench/. Embedding caches are the same ones as the original experiment."""

from model import (
    quantize,
    expand,
    strict8,
    np,
    sketch,
    fit,
    pack,
    unpack,
    size,
    retained,
    strict,
)
from pathlib import Path
import sys, csv
from concurrent.futures import ProcessPoolExecutor

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from evaluate import (
    basis,
    unit,
    timepart,
    norm,
    top,
    texts,
    digest,
    annotate,
    SPLITS,
    FIVE,
    save,
)

out = here / "results"


def methods(X, P, seed):
    K = X / timepart(X)
    if seed == 0:
        yield "AHP32bit", P[:, :15], 15
        yield "Dense8", P[:, :15], 15
        yield "Spectral", P[:, :64], 13
        yield "Spectral15", P[:, :64], 15
        yield "SpectralFit", fit(K, P[:, :64])[0], 13
    R = np.linalg.qr(np.random.default_rng(seed).normal(size=(X.shape[1], 64)))[0]
    yield "Haar", R, 13
    B = sketch(K, seed)
    yield "SketchFixed", B[:, :15], 15
    yield "Sketch", B, 13
    D, _ = fit(K, B)
    yield "Fit", D, 13
    yield "Budget", *strict(K, P[:, :15], D)
    E, _ = fit(K, sketch(K, seed, 58))
    yield "Fit58", E, 13
    yield "Fit8", E, 13
    yield "Budget8", *strict8(K, P[:, :15], E)


def evaluate(X, Q, L, enc, d, mode):
    P = basis(X)
    if mode == "OEM128":
        X, Q = (unit(A @ P[:, :128]) * norm(A) for A in (X, Q))
        P = basis(X)
    n, dim = X.shape
    K = X / timepart(X)
    g = timepart(Q) @ timepart(X).T - Q @ X.T
    ref = top(g)[:, :10]
    m = L.sum(1)
    ok = m > 0
    w = 1 / np.log2(np.arange(2, 12))
    ideal = np.r_[0, w.cumsum()][np.minimum(m[ok], 10)]
    for seed in range(5):
        for tag, B, s in methods(X, P, seed):
            r = B.shape[1]
            bundle = pack(X, B, s)
            D, t, H = unpack(bundle)
            quant = tag in ("Fit8", "Budget8", "Dense8")
            if quant:
                D = expand(quantize(B))
            h = timepart(Q) * t - (H @ (Q @ D).T).T
            ix = top(h)[:, :10]
            nz = np.take_along_axis(L, ix, 1)[ok]
            bank = r * (dim + 4) if quant else r * dim * 4
            mem = size(bundle) - 4 * r * dim + bank
            if tag == "Budget8":
                assert mem <= 64 * n + 15 * (dim + 4)
            if tag == "Fit8":
                assert mem <= 4 * (16 * n + 15 * dim)
            if tag == "Budget":
                assert mem <= 4 * (16 * n + 15 * dim)
            yield dict(
                encoder=enc,
                mode=mode,
                domain=d,
                seed=seed,
                method=tag,
                n=n,
                d=dim,
                r=r,
                s=s,
                doc_bytes=(mem - bank) // n,
                total_bytes=mem,
                ratio=mem / (4 * (16 * n + 15 * dim)),
                energy=retained(K, B, s),
                overlap10=(ix[:, :, None] == ref[:, None, :]).any(2).mean(),
                recall10=(nz.sum(1) / m[ok]).mean(),
                ndcg10=((nz * w).sum(1) / ideal).mean(),
                top1=(ix[:, 0] == ref[:, 0]).mean(),
            )


def run(job):
    enc, d = job
    p = Path("raw") / (d + ".parquet")
    docs, qs = texts(p)
    label = annotate(p, docs, qs)[0] == 2
    z = np.load(Path("potion" if enc == "potion" else "cached") / (d + ".npz"))
    assert z["digest"].item() == digest(docs + qs)
    X, Q = np.split(z["feat"][:, 2], [len(docs)])
    rows = []
    for mode in (["OEM", "OEM128"] if enc == "potion" else ["OEM"]):
        rows.extend(evaluate(X, Q, label, enc, d, mode))
        print(enc, d, mode, flush=True)
    return rows


if __name__ == "__main__":
    jobs = [("potion", d) for d in SPLITS] + [("minilm", d) for d in FIVE]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for batch in pool.map(run, jobs) for r in batch]
    save(out / "seeds.csv", rows)
