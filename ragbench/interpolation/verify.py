"""Verify shared calibration independently by re-ranking each validation bank."""

from run import load, CONFIGS, Path, np, metrics, view, csv, SPLITS, FIVE, Curve, save


def verify():
    folder = Path("interpolation/results")
    table = []
    for enc, ds in [("potion", SPLITS), ("minilm", FIVE)]:
        rows = list(csv.DictReader(open(folder / f"{enc}_parameters.csv")))
        values = {}
        for domain in ds:
            if domain == "cuad":
                continue
            X, Q, L, _ = load("validation", enc, domain)
            for mode, k in CONFIGS:
                z = np.load(f"fitted/{enc}_{domain}_{mode}_{k}.npz")
                local = Curve(z["x"], z["y"])
                trials = {
                    r["policy"]: ("linear", float(r["alpha"]))
                    for r in rows
                    if r["domain"] == "pooled"
                    and r["mode"] == mode
                    and int(r["k"]) == k
                    and r["policy"] in ("neighbors", "relevance", "balanced", "LS")
                }
                A, B, P = view(X, Q, mode, k)
                scores = metrics(A, B, L, P, trials)
                for tag, s in scores.items():
                    assert np.allclose(
                        s[:2], local.value(trials[tag][1]), rtol=0, atol=1e-9
                    )
                    values.setdefault((mode, k, tag), []).append(s[:2])
        for (mode, k, tag), data in values.items():
            r = next(
                r
                for r in rows
                if r["domain"] == "pooled"
                and r["mode"] == mode
                and int(r["k"]) == k
                and r["policy"] == tag
            )
            diff = np.abs(
                np.mean(data, axis=0)
                - np.array([float(r["val_overlap10"]), float(r["val_recall10"])])
            )
            assert diff.max() < 1e-9
            table.append(
                dict(
                    encoder=enc,
                    mode=mode,
                    k=k,
                    policy=tag,
                    max_abs_difference=diff.max(),
                )
            )
    save(folder / "verification.csv", table)
    print("Re-ranked all pooled choices on non-overlapping validation questions.")


if __name__ == "__main__":
    verify()
