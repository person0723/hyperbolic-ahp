"""Aggregate question means by domain first. Report seed and domain uncertainty separately."""

from pathlib import Path
import csv, sys, numpy as np
from evaluate import save, SPLITS, FIVE

METRICS = "overlap5 overlap10 top1 boundary10 rel_recall5 rel_recall10 hit10 ndcg10 candidate_auc".split()
METHODS = ["Full", "AHP", "RAP", "SameP_norm", "Klein_norm", "ScoreK"]
SETTINGS = [
    ("OEM", 16),
    ("OEM", 32),
    ("OEM", 64),
    ("OEM128", 16),
    ("Mean", 16),
    ("Fixed", 16),
]


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def row(v):
    return dict(zip(METRICS, [round(float(x), 8) for x in v]))


def main():
    dest = Path("results")
    dest.mkdir(exist_ok=True)
    results = []
    counts = []
    summary = []
    domain = []
    effects = []
    groups = [("potion", SPLITS)]
    if "--potion-only" not in sys.argv:
        groups.append(("minilm", FIVE))
    for enc, domains in groups:
        lookup = {}
        for d in domains:
            rr = read("runs/" + enc + "_" + d + "_metrics.csv")
            meta = read("runs/" + enc + "_" + d + "_counts.csv")[0]
            counts.append(meta)
            assert len(rr) == 90 and int(meta["both"]) > 0
            for r in rr:
                assert r["domain"] == d and r["encoder"] == enc
                key = d, r["mode"], int(r["k"]), r["method"], int(r["seed"])
                assert key not in lookup
                v = np.array([float(r[c]) for c in METRICS])
                assert np.all((v >= 0) & (v <= 1 + 1e-12))
                lookup[key] = v
                results.append({**r, **row(v)})
        scopes = (
            [
                ("all12", domains),
                ("five", FIVE),
                ("no_cuad", tuple(d for d in domains if d != "cuad")),
            ]
            if enc == "potion"
            else [
                ("five", domains),
                ("no_cuad", tuple(d for d in domains if d != "cuad")),
            ]
        )
        for mode, k in SETTINGS:
            for scope, ds in scopes:
                common = dict(encoder=enc, scope=scope, mode=mode, k=k)
                by = {}
                for m in METHODS:
                    seeds = range(10) if m == "RAP" else [-1]
                    arr = np.array(
                        [[lookup[d, mode, k, m, i] for i in seeds] for d in ds]
                    )
                    by[m] = arr
                    summary.append(dict(**common, method=m, **row(arr.mean((0, 1)))))
                    if ds == domains and scope == scopes[0][0]:
                        for d, v in zip(ds, arr.mean(1)):
                            domain.append(
                                dict(
                                    encoder=enc,
                                    domain=d,
                                    mode=mode,
                                    k=k,
                                    method=m,
                                    **row(v)
                                )
                            )
                # A paired difference matrix. The same Gaussian projection seed is reused across domains.
                diff = by["AHP"] - by["RAP"]
                rng = np.random.default_rng(20270101)
                n = len(ds)
                wd = rng.multinomial(n, [1 / n] * n, size=5000) / n
                ws = rng.multinomial(10, [0.1] * 10, size=5000) / 10
                # Resample both axes independently, preserving pairing of method scores within a cell.
                boot = np.einsum("bi,ijm,bj->bm", wd, diff, ws, optimize=True)
                for j, metric in enumerate(METRICS):
                    v = diff[:, :, j]
                    lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
                    effects.append(
                        dict(
                            **common,
                            metric=metric,
                            delta=round(v.mean(), 8),
                            low=round(lo, 8),
                            high=round(hi, 8),
                            won=int((v.mean(1) > 0).sum()),
                            domains=n,
                            rap_seed_sd=round(v.mean(0).std(ddof=1), 8)
                        )
                    )
    for f, records in [
        ("counts", counts),
        ("per_seed", results),
        ("per_domain", domain),
        ("summary", summary),
        ("effects", effects),
    ]:
        save(dest / (f + ".csv"), records)


if __name__ == "__main__":
    main()
