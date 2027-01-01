"""Do the items retained from the original top ten include its relevant items?"""

from evaluate import (
    SPLITS,
    FIVE,
    annotate,
    texts,
    top,
    basis,
    norm,
    timepart,
    unit,
    save,
    Path,
    np,
)


def breakdown(enc, d):
    p = Path("raw") / (d + ".parquet")
    docs, qs = texts(p)
    labels = annotate(p, docs, qs)[0]
    cache = np.load(Path("potion" if enc == "potion" else "cached") / (d + ".npz"))
    X, Q = np.split(cache["feat"][:, 2], [len(docs)])
    U, D = norm(Q), norm(X)
    s, t = timepart(Q), timepart(X)
    base = s @ t.T
    ref = top(base - Q @ X.T)[:, :10]
    positive = (labels == 2).sum(1)
    valid = positive > 0
    order = np.argsort(D.ravel(), kind="stable")
    small = D.ravel() <= D[order[int(np.ceil(len(docs) / 10)) - 1], 0]

    def score(m, seed, ix):
        marked = np.take_along_axis(labels, ix, 1) == 2
        same = (ix[:, :, None] == ref[:, None, :]).any(2)

        def rate(mask):
            return np.mean(mask[valid].sum(1) / positive[valid])

        return dict(
            encoder=enc,
            domain=d,
            method=m,
            seed=seed,
            overlap10=same.mean(),
            retained_positive_recall=rate(marked & same),
            new_positive_recall=rate(marked & ~same),
            small_radius_share=small[ix].mean(),
            max_doc_frequency=np.bincount(ix.ravel()).max() / len(qs),
            unique_doc_fraction=len(np.unique(ix)) / len(docs),
        )

    yield score("Full", -1, ref)
    P = basis(X)[:, :15]
    yield score("AHP", -1, top(base - (Q @ P) @ (X @ P).T)[:, :10])
    yield score(
        "SameP_norm", -1, top(base - (U * unit(Q @ P)) @ (D * unit(X @ P)).T)[:, :10]
    )
    for seed in range(10):
        A = np.random.default_rng(seed).standard_normal((16, X.shape[1])).T
        yield score(
            "RAP", seed, top(base - (U * unit(Q @ A)) @ (D * unit(X @ A)).T)[:, :10]
        )


if __name__ == "__main__":
    import sys

    modes = [("potion", SPLITS)]
    if "--potion-only" not in sys.argv:
        modes.append(("minilm", FIVE))
    for enc, ds in modes:
        out = []
        for d in ds:
            print(enc, d, flush=True)
            out.extend(breakdown(enc, d))
        Path("results").mkdir(exist_ok=True)
        save(Path("results") / (enc + "_diagnosis.csv"), out)
