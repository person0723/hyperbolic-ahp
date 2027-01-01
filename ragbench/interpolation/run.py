"""Run from ragbench/, with original test caches and separate validation/ caches."""

from solver import coefficients, curve, sweep, local_loss, ls_best, average, Curve, np
import sys, csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import SPLITS, FIVE, annotate, basis, unit, norm, top, save, texts, digest
from concurrent.futures import ProcessPoolExecutor

CONFIGS = [("OEM", 16), ("OEM", 32), ("OEM", 64), ("OEM128", 16)]
WEIGHTS = dict(neighbors=(1.0, 0.0), relevance=(0.0, 1.0), balanced=(0.5, 0.5))
GRID = np.linspace(0.0, 1.0, 9)


def cache(root, enc, d):
    return Path(root) / ("cached" if enc == "minilm" else "potion") / (d + ".npz")


def load(root, enc, d):
    p = Path(root) / "raw" / (d + ".parquet")
    docs, qs = texts(p)
    data = np.load(cache(root, enc, d))
    assert data["digest"].item() == digest(docs + qs)
    X, Q = np.split(data["feat"][:, 2], [len(docs)])
    L = annotate(p, docs, qs)[0] == 2
    info = dict(docs=len(X), original=len(qs), shared_questions=0, shared_docs=0)
    if root == "validation":
        td, tq = texts(Path("raw") / p.name)
        same = set(tq)
        mask = np.array([q not in same for q in qs])
        Q, L = Q[mask], L[mask]
        info.update(
            shared_questions=len(mask) - mask.sum(),
            shared_docs=len(set(td) & set(docs)),
        )
    info.update(queries=len(Q), labeled=L.any(1).sum())
    return X, Q, L, info


def view(X, Q, mode, k):
    if mode == "OEM128":
        V = basis(X)[:, :128]
        X, Q = (unit(Y @ V) * norm(Y) for Y in (X, Q))
    P = basis(X)[:, : k - 1]
    return X, Q, P


def batches(X, Q, L, P):
    for i in range(0, len(Q), 128):
        sl = slice(i, i + 128)
        yield Q[sl], L[sl], coefficients(X, Q[sl], P)


def getcurve(X, Q, L, P):
    init = np.zeros(2)
    moves = []
    loss = np.zeros(5)
    for q, labels, co in batches(X, Q, L, P):
        loss += local_loss(*co)
        for row in zip(*co, labels):
            start, events = sweep(*row)
            init += start
            moves.extend(events)
    scale = np.array([len(Q), L.any(1).sum()])
    assert scale.min() > 0
    C = curve(init, moves)
    C.y /= scale
    return C, loss / len(Q)


def metrics(X, Q, L, P, trials):
    # Direct sorting independent of crossing solver. Power exponent p=1-t.
    out = {name: np.zeros(6) for name in trials}
    doc = X @ P
    dx = norm(X) / norm(doc)
    small = norm(X).ravel() <= np.sort(norm(X).ravel())[int(np.ceil(len(X) / 10)) - 1]
    discounts = 1 / np.log2(np.arange(2, 12))
    for q, l, (g, c, b, a) in batches(X, Q, L, P):
        ng = l.sum(1)
        valid = ng > 0
        denom = ng[valid]
        idcg = np.r_[0, discounts.cumsum()][np.minimum(denom, 10)]
        ref = top(g)[:, :10]
        query = q @ P
        ratio = norm(q) / norm(query)
        base = np.sqrt(1 + norm(q) ** 2) @ np.sqrt(1 + norm(X) ** 2).T
        for name, (kind, t) in trials.items():
            if kind == "power":
                z = base - (query * ratio**t) @ (doc * dx**t).T
            else:
                z = c + t * (b + t * a)
            pred = top(z)[:, :10]
            match = (pred[:, :, None] == ref[:, None, :]).any(2)
            rel = np.take_along_axis(l, pred, 1)[valid]
            out[name] += [
                match.sum() / 10,
                (rel.sum(1) / denom).sum(),
                ((rel * discounts).sum(1) / idcg).sum(),
                (pred[:, 0] == ref[:, 0]).sum(),
                small[pred].sum() / 10,
                (rel[:, :5].sum(1) / denom).sum(),
            ]
    n = len(Q)
    m = L.any(1).sum()
    return {tag: v / [n, m, m, n, n, m] for tag, v in out.items()}


def fit_one(job):
    enc, d = job
    X, Q, L, info = load("validation", enc, d)
    root = Path("fitted")
    root.mkdir(exist_ok=True)
    save(root / f"{enc}_{d}.csv", [dict(encoder=enc, domain=d, **info)])
    if len(Q) == 0:
        return
    for mode, k in CONFIGS:
        A, B, P = view(X, Q, mode, k)
        C, coef = getcurve(A, B, L, P)
        params = {
            **{f"grid{i}": ("linear", t) for i, t in enumerate(GRID)},
            **{f"power{i}": ("power", t) for i, t in enumerate(GRID)},
        }
        for name, w in WEIGHTS.items():
            params[name] = ("linear", C.best(w)[0])
        params["ls"] = ("linear", ls_best(coef))
        scored = metrics(A, B, L, P, params)
        for name, (kind, t) in params.items():
            if kind == "linear" or t in (0, 1):
                assert np.allclose(scored[name][:2], C.value(t), atol=1e-9, rtol=0), (
                    enc,
                    d,
                    mode,
                    k,
                    name,
                    scored[name][:2],
                    C.value(t),
                )
        pw = np.array([scored[f"power{i}"][:2] for i in range(9)])
        np.savez(root / f"{enc}_{d}_{mode}_{k}.npz", x=C.x, y=C.y, loss=coef, power=pw)
        print("fit", enc, d, mode, k, len(C.x), flush=True)


def main():
    enc = sys.argv[1]
    ds = SPLITS if enc == "potion" else FIVE
    if sys.argv[2] == "fit":
        jobs = [(enc, d) for d in (sys.argv[3:] or ds)]
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(fit_one, jobs))
    elif sys.argv[2] == "test":
        run_test(enc, ds)


FIELDS = ["overlap10", "recall10", "ndcg10", "top1", "small_share", "recall5"]


def select(C, loss, pw):
    choices = {
        "AHP": ("linear", 0.0),
        "Norm": ("linear", 1.0),
        "LS": ("linear", ls_best(loss)),
    }
    for name, w in WEIGHTS.items():
        choices[name] = ("linear", C.best(w)[0])
        choices["end_" + name] = (
            "linear",
            float(C.value(1) @ w > C.value(0) @ w + 1e-12),
        )
        choices["grid_" + name] = (
            "linear",
            GRID[np.argmax(np.round(C.value(GRID) @ w, 12))],
        )
        choices["power_" + name] = ("power", GRID[np.argmax(np.round(pw @ w, 12))])
    return choices


def fit_summary(enc, ds):
    out = Path("interpolation/results")
    out.mkdir(exist_ok=True, parents=True)
    params = []
    curves = []
    selections = {}
    meta = []
    root = Path("fitted")
    for d in ds:
        meta.extend(list(csv.DictReader(open(root / f"{enc}_{d}.csv"))))
    for mode, k in CONFIGS:
        sets = {}
        for d in ds:
            if d == "cuad":
                assert int(next(t for t in meta if t["domain"] == d)["queries"]) == 0
                continue
            r = np.load(root / f"{enc}_{d}_{mode}_{k}.npz")
            sets[d] = (Curve(r["x"], r["y"]), r["loss"], r["power"])
        glob = (
            average([s[0] for s in sets.values()]),
            np.mean([s[1] for s in sets.values()], 0),
            np.mean([s[2] for s in sets.values()], 0),
        )
        for d, (C, loss, pw) in dict(sets, pooled=glob).items():
            common = dict(encoder=enc, domain=d, mode=mode, k=k)
            for name, (kind, t) in select(C, loss, pw).items():
                val = C.value(t) if kind == "linear" else pw[np.argmin(abs(GRID - t))]
                l, r = "", ""
                if name in WEIGHTS:
                    _, l, r, peak = C.best(WEIGHTS[name])
                    assert abs(peak - val @ WEIGHTS[name]) < 1e-10
                params.append(
                    dict(
                        **common,
                        policy=name,
                        path=kind,
                        alpha=t,
                        left=l,
                        right=r,
                        val_overlap10=val[0],
                        val_recall10=val[1],
                    )
                )
            if d == "pooled":
                for t in np.linspace(0, 1, 101):
                    v = C.value(t)
                    curves.append(
                        dict(**common, alpha=round(t, 2), overlap10=v[0], recall10=v[1])
                    )
        shared = select(*glob)
        for d in ds:
            local = select(*sets.get(d, glob))
            local.update(
                {
                    "global_" + name: shared[name]
                    for name in [
                        *WEIGHTS,
                        "LS",
                        "end_relevance",
                        "end_neighbors",
                        "power_relevance",
                        "power_neighbors",
                    ]
                }
            )
            selections[d, mode, k] = local
    for tag, rows in [
        ("parameters", params),
        ("validation_curve", curves),
        ("split", meta),
    ]:
        save(out / f"{enc}_{tag}.csv", rows)
    return selections


def test_one(job):
    enc, d, selections = job
    X, Q, L, info = load(".", enc, d)
    rows = []
    for mode, k in CONFIGS:
        A, B, P = view(X, Q, mode, k)
        choices = selections[d, mode, k]
        unique = {p: str(j) for j, p in enumerate(dict.fromkeys(choices.values()))}
        vals = metrics(A, B, L, P, {v: r for r, v in unique.items()})
        for tag, (path, t) in choices.items():
            r = vals[unique[path, t]]
            rows.append(
                dict(
                    encoder=enc,
                    domain=d,
                    mode=mode,
                    k=k,
                    policy=tag,
                    path=path,
                    alpha=t,
                    **dict(zip(FIELDS, r)),
                )
            )
        print("checked", d, mode, k, len(unique), flush=True)
    return rows


def run_test(enc, ds):
    # All choices, including pooled ones, are frozen before calling test_one.
    selections = fit_summary(enc, ds)
    with ProcessPoolExecutor(max_workers=3) as pool:
        result = [
            r
            for batch in pool.map(test_one, [(enc, d, selections) for d in ds])
            for r in batch
        ]
    baseline = list(csv.DictReader(open("results/per_domain.csv")))
    ref = {
        (r["domain"], r["mode"], int(r["k"]), r["method"]): r
        for r in baseline
        if r["encoder"] == enc
    }
    for r in result:
        if r["policy"] not in ("AHP", "Norm"):
            continue
        tag = "SameP_norm" if r["policy"] == "Norm" else "AHP"
        old = ref[r["domain"], r["mode"], r["k"], tag]
        for x, y in [
            ("overlap10", "overlap10"),
            ("recall10", "rel_recall10"),
            ("ndcg10", "ndcg10"),
            ("top1", "top1"),
            ("recall5", "rel_recall5"),
        ]:
            assert abs(float(old[y]) - r[x]) < 1e-7, (r, old, x)
    save(Path("interpolation/results") / f"{enc}_test.csv", result)


if __name__ == "__main__":
    main()
