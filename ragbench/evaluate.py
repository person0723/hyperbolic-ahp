"""Exact domain-level RAGBench retrieval. Run from the ragbench directory."""

from encode import Path, np, rows, texts, digest, time
import csv, sys

SPLITS = (
    "covidqa",
    "cuad",
    "delucionqa",
    "emanual",
    "expertqa",
    "finqa",
    "hagrid",
    "hotpotqa",
    "msmarco",
    "pubmedqa",
    "tatqa",
    "techqa",
)
FIVE = SPLITS[:5]


def annotate(path, docs, qs):
    di = {d: i for i, d in enumerate(docs)}
    qi = {q: i for i, q in enumerate(qs)}
    labels = np.zeros(
        (len(qs), len(docs)), dtype=np.int8
    )  # 0 unseen, 1 provided, 2 marked
    data = rows(path)
    unmatched = total = 0
    for r in data:
        a = qi[r["question"]]
        wanted = {
            k.strip().rstrip(".") for k in (r["all_relevant_sentence_keys"] or [])
        }
        found = set()
        # A PubMedQA validation row has no sentence annotation. Keep the
        # candidates, but never infer labels from an absent sentence map.
        if r["documents_sentences"] is None:
            assert not wanted
            r["documents_sentences"] = [[] for _ in r["documents"]]
        assert len(r["documents"]) == len(r["documents_sentences"])
        for d, s in zip(r["documents"], r["documents_sentences"]):
            b = di[d]
            hits = {k for k, _ in s} & wanted
            found.update(hits)
            labels[a, b] = max(labels[a, b], 2 if hits else 1)
        total += len(wanted)
        unmatched += len(wanted - found)
    return labels, len(data), total, unmatched


def norm(X):
    return np.linalg.norm(X, axis=1, keepdims=True)


def unit(X):
    return X / np.maximum(norm(X), 1e-30)


def timepart(X):
    return np.sqrt(1 + norm(X) ** 2)


def basis(X):
    T = X / timepart(X)
    return np.linalg.eigh(T.T @ T)[1][:, ::-1].copy()


def top(scores):
    # Smallest 11; break any cutoff ties by document index.
    ii = np.argpartition(scores, 10, axis=1)[:, :11]
    v = np.take_along_axis(scores, ii, axis=1)
    order = np.lexsort((ii, v), axis=1)
    res = np.take_along_axis(ii, order, axis=1)
    cutoff = v.max(axis=1)
    ties = np.where((scores == cutoff[:, None]).sum(1) > (v == cutoff[:, None]).sum(1))[
        0
    ]
    if len(ties):
        res[ties] = np.argsort(scores[ties], kind="stable", axis=1)[:, :11]
    return res


def measure(X, Q, labels, k, seeds, check=True):
    D = norm(X)
    U = norm(Q)
    t = timepart(X)
    s = timepart(Q)
    base = s @ t.T
    truth = base - Q @ X.T
    ref = top(truth)
    n = len(Q)
    idx = np.arange(n)
    npos = (labels == 2).sum(1)
    valid = npos > 0
    neg = (labels == 1).sum(1)
    both = valid & (neg > 0)
    # Compare only marked vs unmarked candidates explicitly present with each question.
    ia, ib, ic = [], [], []
    for i in idx[both]:
        p = np.flatnonzero(labels[i] == 2)
        z = np.flatnonzero(labels[i] == 1)
        ia.extend([i] * (len(p) * len(z)))
        ib.extend(np.repeat(p, len(z)))
        ic.extend(np.tile(z, len(p)))
    ia, ib, ic = [np.asarray(v, dtype=int) for v in (ia, ib, ic)]
    y, x = ref[:, 9], ref[:, 10]
    strict = truth[idx, y] < truth[idx, x]
    discount = 1 / np.log2(np.arange(2, 12))
    idcg = np.r_[0, discount.cumsum()][np.minimum(npos, 10)]

    def record(tag, seed, H):
        a = top(H)
        rel = np.take_along_axis(labels, a[:, :10], 1) == 2
        z = H[ia, ic] - H[ia, ib]
        auc = (
            np.bincount(ia, weights=(z > 0) + 0.5 * (z == 0), minlength=n)[both]
            / (npos * neg)[both]
        )

        def overlap(j):
            return (a[:, :j, None] == ref[:, None, :j]).any(2).mean()

        def recall(j):
            return np.mean(rel[valid, :j].sum(1) / npos[valid])

        diff = H[idx, x] - H[idx, y]
        return dict(
            method=tag,
            seed=seed,
            overlap5=overlap(5),
            overlap10=overlap(10),
            top1=(ref[:, 0] == a[:, 0]).mean(),
            boundary10=((diff > 0) + 0.5 * (diff == 0))[strict].mean(),
            rel_recall5=recall(5),
            rel_recall10=recall(10),
            hit10=rel[valid].any(1).mean(),
            ndcg10=np.mean((rel[valid] * discount).sum(1) / idcg[valid]),
            candidate_auc=auc.mean() if len(auc) else "",
        )

    yield record("Full", -1, truth)
    P = basis(X)
    B = P[:, : k - 1]
    Y = X @ B
    Z = Q @ B
    ahp = base - Z @ Y.T
    if check:
        # Verify the actual Lorentz embedding and rank-equivalent score formula.
        m = min(12, len(Q))
        rho = norm(X - Y @ B.T)
        eta = norm(Q[:m] - Z[:m] @ B.T)
        c = np.sqrt(1 + eta**2)
        L = np.hstack([t, Y, rho])
        W = np.hstack([s[:m], Z[:m], np.zeros((m, 1))]) / c
        for A in (L, W):
            assert np.allclose(A[:, 0] ** 2 - np.sum(A[:, 1:] ** 2, axis=1), 1)
        direct = c * (W[:, :1] @ L[:, :1].T - W[:, 1:] @ L[:, 1:].T)
        assert np.allclose(direct, ahp[:m])
        assert np.all(abs(ahp[:m] - truth[:m]) <= eta @ rho.T + 1e-9)
        assert np.array_equal(ref[:m], np.argsort(truth[:m], kind="stable")[:, :11])
    yield record("AHP", -1, ahp)
    yield record("SameP_norm", -1, base - (U * unit(Z)) @ (D * unit(Y)).T)
    B = P[:, :k]
    yield record("Klein_norm", -1, base - (U * unit(Q @ B)) @ (D * unit(X @ B)).T)
    yield record("ScoreK", -1, base - (Q @ B) @ (X @ B).T)
    for seed in range(seeds):
        A = np.random.default_rng(seed).standard_normal((k, X.shape[1])).T
        yield record("RAP", seed, base - (U * unit(Q @ A)) @ (D * unit(X @ A)).T)


def evaluate(encoder, domain, seeds=10):
    path = Path("raw") / (domain + ".parquet")
    docs, qs = texts(path)
    cache = np.load(
        Path("cached" if encoder == "minilm" else "potion") / (domain + ".npz")
    )
    assert cache["digest"].item() == digest(docs + qs)
    labels, nrows, keys, missing = annotate(path, docs, qs)
    feat = cache["feat"]
    n = len(docs)
    assert np.all(norm(feat[:, 2]) > 1e-10)
    positive = (labels == 2).any(1)
    meta = dict(
        encoder=encoder,
        domain=domain,
        rows=nrows,
        docs=n,
        queries=len(qs),
        positive=positive.sum(),
        both=(positive & (labels == 1).any(1)).sum(),
        keys=keys,
        unmatched=missing,
        docs_at_limit=(
            (cache["lengths"][:n] == 256).sum() if encoder == "minilm" else ""
        ),
        doc_r_mean=np.arcsinh(norm(feat[:n, 2])).mean(),
        doc_r_sd=np.arcsinh(norm(feat[:n, 2])).std(),
    )
    result = []
    for mode in ["OEM", "Fixed", "Mean", "OEM128"]:
        V = feat[:, 2] if mode != "Mean" else feat[:, 0]
        if mode == "Fixed":
            V = unit(feat[:, 2]) * np.sinh(1.0)
        if mode == "OEM128":
            # Common upstream document fit; preserve spatial length for every vector.
            V = unit(V @ basis(V[:n])[:, :128]) * norm(V)
        for k in ([16, 32, 64] if mode == "OEM" else [16]):
            for stats in measure(V[:n], V[n:], labels, k, seeds):
                result.append(
                    dict(
                        encoder=encoder,
                        domain=domain,
                        mode=mode,
                        d=V.shape[1],
                        k=k,
                        **stats
                    )
                )
    return meta, result


def save(file, records):
    with open(file, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    out = Path("runs")
    out.mkdir(exist_ok=True)
    enc = sys.argv[1]
    names = sys.argv[2:] or (FIVE if enc == "minilm" else SPLITS)
    for d in names:
        a = time.time()
        meta, records = evaluate(enc, d)
        save(out / (enc + "_" + d + "_metrics.csv"), records)
        save(out / (enc + "_" + d + "_counts.csv"), [meta])
        print(d, round(time.time() - a, 2), meta, flush=True)
