from study import *
from spectral import keep_head, gaussian_tail
from deploy import fit_rap
from bridge import metrics
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'exponent'))
from geometry import prepare, sweep


def trial(name, seed, root, n=1536, d=64, k=16, controls=True):
    if name in sources:
        n, d, k = (0, 10, 5) if name == 'mammal' else (0, 50, 12)
    U, r, A = dataset(name, n, d, k, seed, root)
    if name in sources:
        n = int(.75*len(r))
    X, s = U[:n], r[:n]
    ids = np.random.default_rng(seed+5090).choice(n, min(n, 96), replace=False)
    test = np.arange(n, len(U))
    start = clock()
    tr = original(X, s, n, ids)
    t0 = clock()-start
    te = original(U, r, n, test)
    start = clock()
    lam, V = spectrum(X, s)
    h = allocation(lam, k, np.inf)[0]
    ts = clock()-start
    methods = ['Gaussian', 'Orthogonal', 'PCA', 'Trace', 'Split',
               'HeadGauss', 'HeadOrth', *BETAS, *['H'+b for b in BETAS]]
    if controls:
        methods += ['Full', 'ExactJ']
    rows = {}
    costs = {}
    def report(method, a, b, sec, us, **kw):
        rows[method] = dict(name=name, seed=seed, n=n, d=d, k=k, h=h, method=method,
                            db_J=a['J'], db_mrd=a['mrd'], db_rec10=a['rec10'],
                            fit_ms=sec*1000, batch_us=us, **b, **kw)
    for method in methods:
        start = clock()
        rng = np.random.default_rng(60000+seed)
        base = 0.
        use_h = 0
        if method == 'ExactJ':
            P = V[:, :k-1].T
            data, _ = prepare(X, s, P, ids)
            p = sweep(*data).optimum()[0]
            cost = clock()-start+ts
            a = metrics(X, s, n, P, p, ids)
            b = metrics(U, r, n, P, p, test)
            report(method, a, b, cost, np.nan, p=p)
            continue
        elif method == 'Gaussian':
            B = A
        elif method == 'Orthogonal':
            B = orth(A)
        elif method == 'Full':
            B = fit_rap(X, s, k, method='Full', seed=seed, anchors=96, pool_size=min(n//2,384), steps=24)
        elif method in ['PCA', 'Trace', 'Split']:
            P, W, _ = spectral(X, k)
            B = W if method == 'Trace' else P
            if method == 'Split':
                B, _, use_h = split(P, k, k//2, rng)
        else:
            base = ts
            if method.startswith('Head'):
                B = gaussian_tail(V, h, A, method == 'HeadOrth')
                use_h = h
            else:
                b = method.removeprefix('H')
                B, _, _ = sketch(lam, V, k, BETAS[b], rng)
                if method != b:
                    use_h = h
        fit = clock()-start
        def transform(x):
            return keep_head(x, B, use_h) if use_h else project(x, B)
        start = clock()
        Y = transform(X)
        a = measure(Y, s, n, ids, tr)
        costs[method] = clock()-start+fit
        assert np.max(abs(np.linalg.norm(Y, axis=1)-1)) < 1.e-8
        sample = U[test]
        runs = []
        for _ in range(5):
            start = clock()
            out = transform(sample)
            runs.append((clock()-start)*1.e6/len(sample))
        z = measure(np.vstack((Y, out)), r, n, test, te)
        report(method, a, z, fit+base, np.median(runs))
    for tag, subset in [('Raw', list(BETAS)), ('Head', ['H'+b for b in BETAS]),
                        ('Both', list(BETAS)+['H'+b for b in BETAS]),
                        ('Two', ['B0', 'HB0']), ('Fixed', ['PCA','Trace']),
                        ('Ends', ['B0','Unbiased','HB0','HUnbiased'])]:
        for suffix, metric in [('J','db_J'), ('D','db_mrd')]:
            pick = min(subset, key=lambda m: rows[m][metric])
            method = tag+suffix
            sec = t0+(0 if tag=='Fixed' else ts)+sum(costs[m] for m in subset)
            rows[method] = dict(rows[pick], method=method, chosen=pick, fit_ms=sec*1000)
    return list(rows.values())


if __name__ == '__main__':
    import argparse
    ps = argparse.ArgumentParser()
    ps.add_argument('--root', default='../../data')
    ps.add_argument('--start', type=int, default=70)
    ps.add_argument('--stop', type=int, default=75)
    ps.add_argument('--out', default='holdout.csv')
    ps.add_argument('--pilot', action='store_true')
    ps.add_argument('--quick', action='store_true')
    args = ps.parse_args()
    rows = []
    for name in NAMES[:2] if args.pilot else NAMES:
        for seed in range(args.start, args.stop):
            start = clock()
            size = (128,32,8) if args.pilot else (1536,64,16)
            rows.extend(trial(name, seed, args.root, *size, controls=not args.quick))
            print(name, seed, round(clock()-start, 2), flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
