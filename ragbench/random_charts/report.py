"""Test set aggregation. No selection on retrieval outcomes."""

import csv
import numpy as np
from pathlib import Path
from collections import defaultdict

folder = Path(__file__).resolve().parent / "results"


def read(path):
    with open(path) as fp:
        return list(csv.DictReader(fp))


def save(name, rows):
    with open(folder / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mean(x, key):
    return np.mean([float(a[key]) for a in x])


def report():
    original = read(folder.parents[1] / "results/per_domain.csv")
    records = read(folder / "seeds.csv")
    keys = "n d r s doc_bytes total_bytes ratio energy overlap10 recall10 ndcg10 top1".split()
    attrs = "encoder mode domain method".split()
    group = defaultdict(list)
    for r in records:
        group[tuple(r[k] for k in attrs)].append(r)
    domains = []
    for ids, rows in group.items():
        assert len(rows) == (
            1
            if ids[-1]
            in ["AHP32bit", "Dense8", "Spectral", "SpectralFit", "Spectral15"]
            else 5
        )
        domains.append(
            dict(
                **dict(zip(attrs, ids)),
                seeds=len(rows),
                **{k: mean(rows, k) for k in keys}
            )
        )
    save("domains.csv", domains)
    summ = []
    comparisons = []
    metrics = ["overlap10", "recall10", "ndcg10", "top1"]
    for enc, mode in [("potion", "OEM"), ("potion", "OEM128"), ("minilm", "OEM")]:
        match = lambda x: x["encoder"] == enc and x["mode"] == mode
        sub = [x for x in domains if match(x)]
        ds = sorted(set(x["domain"] for x in sub))
        assert len(ds) == (12 if enc == "potion" else 5)
        scores = defaultdict(dict)
        for row in sub:
            scores[row["method"]][row["domain"]] = row
        for row in original:
            if match(row) and (row["k"], row["method"]) in [
                ("16", "RAP"),
                ("16", "Klein_norm"),
                ("16", "AHP"),
                ("32", "AHP"),
                ("32", "Klein_norm"),
                ("64", "AHP"),
            ]:
                scores[row["method"] + row["k"]][row["domain"]] = dict(
                    row, recall10=row["rel_recall10"]
                )
        for tag, mapping in scores.items():
            assert sorted(mapping) == ds
            rows = list(mapping.values())
            base = "total_bytes" in rows[0]
            seedrows = [row for row in records if match(row) and row["method"] == tag]
            n = int(rows[0]["seeds"]) if base else 0
            total = sum(row["total_bytes"] for row in rows) if base else 0
            cost = sum(row["total_bytes"] for row in scores["AHP32bit"].values())
            stats = dict(
                encoder=enc,
                mode=mode,
                method=tag,
                **{k: mean(rows, k) for k in metrics},
                energy=mean(rows, "energy") if base else "",
                doc_bytes=mean(rows, "doc_bytes") if base else "",
                total_bytes=round(total) if base else "",
                total_ratio=total / cost if base else "",
                domain_mean_ratio=mean(rows, "ratio") if base else ""
            )
            for k in metrics[:2]:
                stats[k + "_seed_sd"] = (
                    np.std(
                        [
                            mean([r for r in seedrows if int(r["seed"]) == j], k)
                            for j in range(n)
                        ],
                        ddof=1,
                    )
                    if n > 1
                    else ""
                )
            summ.append(stats)
            print(
                enc,
                mode,
                tag,
                *[
                    round(100 * stats[x], 2) if stats[x] != "" else "-"
                    for x in metrics[:2]
                    + ["energy", "total_ratio", "overlap10_seed_sd", "recall10_seed_sd"]
                ]
            )
        for a, b in [
            ("Fit8", "AHP32bit"),
            ("Fit8", "Fit58"),
            ("Fit8", "Klein_norm16"),
            ("Fit8", "AHP32"),
            ("Budget8", "Dense8"),
            ("Budget8", "Klein_norm16"),
            ("Fit", "AHP32bit"),
            ("Fit", "Klein_norm16"),
            ("Fit", "Spectral"),
            ("Fit", "SpectralFit"),
            ("Fit", "Sketch"),
            ("Fit", "AHP32"),
            ("Sketch", "SketchFixed"),
            ("Budget", "AHP32bit"),
            ("Budget", "Klein_norm16"),
        ]:
            if a not in scores or b not in scores:
                continue
            for metric in metrics[:2]:
                diff = np.array(
                    [
                        float(scores[a][d][metric]) - float(scores[b][d][metric])
                        for d in ds
                    ]
                )
                samples = (
                    np.random.default_rng(42).choice(diff, size=(5000, len(ds))).mean(1)
                )
                l, h = np.quantile(samples, [0.025, 0.975])
                comparisons.append(
                    dict(
                        encoder=enc,
                        mode=mode,
                        a=a,
                        b=b,
                        metric=metric,
                        delta=diff.mean(),
                        low=l,
                        high=h,
                        wins=(diff > 1e-12).sum(),
                        losses=(diff < -1e-12).sum(),
                        n=len(ds),
                    )
                )
    save("summary.csv", summ)
    save("comparisons.csv", comparisons)


if __name__ == "__main__":
    report()
