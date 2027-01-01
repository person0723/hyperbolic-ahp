"""Produce macro summaries and domain-paired comparisons on test, without fitting."""

from run import FIELDS, CONFIGS, save, np, SPLITS, FIVE, csv, Path


def read(f):
    with open(f) as fp:
        return list(csv.DictReader(fp))


def means(v):
    return dict(zip(FIELDS, np.mean(v, axis=0)))


def main():
    folder = Path("interpolation/results")
    original = read("results/per_domain.csv")
    output = []
    diff = []
    for enc, ds in [("potion", SPLITS), ("minilm", FIVE)]:
        tests = read(folder / f"{enc}_test.csv")
        assert len(tests) == len(ds) * len(CONFIGS) * 23
        for mode, k in CONFIGS:
            vec = {}
            alphas = {}
            for row in tests:
                if (row["mode"], int(row["k"])) != (mode, k):
                    continue
                m = row["policy"]
                vec.setdefault(m, {})[row["domain"]] = [float(row[x]) for x in FIELDS]
                alphas.setdefault(m, {})[row["domain"]] = float(row["alpha"])
            for row in original:
                if (row["encoder"], row["mode"], int(row["k"])) != (enc, mode, k):
                    continue
                if row["method"] not in ["Full", "RAP", "Klein_norm"]:
                    continue
                vec.setdefault(row["method"], {})[row["domain"]] = [
                    float(row[x]) if x else np.nan
                    for x in (
                        "overlap10",
                        "rel_recall10",
                        "ndcg10",
                        "top1",
                        None,
                        "rel_recall5",
                    )
                ]
            for scope, domains in [
                ("all", ds),
                ("no_cuad", [d for d in ds if d != "cuad"]),
            ]:
                attr = dict(encoder=enc, scope=scope, mode=mode, k=k)
                for method, scores in vec.items():
                    alpha = sorted(set(alphas.get(method, {}).values()))
                    mean = means([scores[d] for d in domains])
                    output.append(
                        dict(
                            **attr,
                            policy=method,
                            alpha=alpha[0] if len(alpha) == 1 else "",
                            **{
                                k: round(v, 8) if np.isfinite(v) else ""
                                for k, v in mean.items()
                            },
                        )
                    )
                for metric, policy in [(0, "neighbors"), (1, "relevance")]:
                    for a, b in [
                        ("global_" + policy, "AHP"),
                        ("global_" + policy, "Norm"),
                        ("global_" + policy, "global_power_" + policy),
                        (policy, "end_" + policy),
                        (policy, "grid_" + policy),
                        (policy, "power_" + policy),
                        (policy, "global_" + policy),
                    ]:
                        delta = np.array(
                            [vec[a][d][metric] - vec[b][d][metric] for d in domains]
                        )
                        boot = (
                            np.random.default_rng(42)
                            .choice(delta, (5000, len(delta)))
                            .mean(1)
                        )
                        lo, hi = np.quantile(boot, [0.025, 0.975])
                        diff.append(
                            dict(
                                **attr,
                                metric=FIELDS[metric],
                                first=a,
                                second=b,
                                delta=delta.mean(),
                                lo=lo,
                                hi=hi,
                                won=int((delta > 1e-12).sum()),
                                lost=int((delta < -1e-12).sum()),
                                n=len(delta),
                            )
                        )
    save(folder / "summary.csv", output)
    save(folder / "differences.csv", diff)


if __name__ == "__main__":
    main()
