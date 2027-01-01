import os
for key in ['MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS']:
    os.environ[key] = '1'
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataio import dataset, sources
from model import distance, shortlists, orth, spectral, apply, split
from spectral import spectrum, sketch, project, allocation
import pandas as pd
import numpy as np
from time import perf_counter as clock

NAMES = ['varied', 'fixed', 'cluster', 'tree', 'anisotropic', *sources]
BETAS = {'B0': 0., 'B025': .25, 'B1': 1., 'B4': 4., 'B16': 16., 'Unbiased': np.inf}


def measure(V, r, n, ids, original):
    x, y = np.triu_indices(10, 1)
    i = np.arange(len(ids))[:, None]
    D, N = original
    E = distance(V[ids], r[ids], V[:n], r[:n])
    E[~np.isfinite(D)] = np.inf
    M = shortlists(E, 10)
    a = E[i, N]
    ok = np.isfinite(D)
    z = dict(mrd=abs(E[ok]/D[ok]-1).mean(), local10=abs(a[:, :10]/D[i, N[:, :10]]-1).mean(),
             inv10=(a[:, x] >= a[:, y]).mean(), swap10=(a[:, 9] >= a[:, 10]).mean())
    for k in [5, 10]:
        z['rec'+str(k)] = (N[:, :k, None] == M[:, None, :k]).any(2).mean()
    z['J'] = .4*(1-z['rec5']) + .4*(1-z['rec10']) + .2*z['inv10']
    return z


def original(U, r, n, ids):
    D = distance(U[ids], r[ids], U[:n], r[:n])
    if ids.max() < n:
        D[np.arange(len(ids)), ids] = np.inf
    N = shortlists(D, 11)
    assert np.min(np.diff(np.take_along_axis(D, N, 1), axis=1)) > 0
    return D, N


def run(name, seed, root, n=1536, d=64, k=16):
    if name in sources:
        n, d, k = (0, 10, 5) if name == 'mammal' else (0, 50, 12)
    U, r, A = dataset(name, n, d, k, seed, root)
    if name in sources:
        n = int(.75*len(r))
    X, s = U[:n], r[:n]
    ids = np.random.default_rng(seed+5090).choice(n, min(n, 96), replace=False)
    test = np.arange(n, len(U))
    tr = original(X, s, n, ids)
    te = original(U, r, n, test)
    start = clock()
    lam, V = spectrum(X, s)
    t = clock()-start
    start = clock()
    P, W, _ = spectral(X, k)
    t0 = clock()-start
    Z = X*np.tanh(s)[:, None]
    C = Z.T @ Z / n
    records = []
    for method in ['Gaussian', 'Orthogonal', 'PCA', 'Trace', 'Split', *BETAS, 'Sample1', 'SampleU']:
        rng = np.random.default_rng(60000+seed)
        h = m = -1
        start = clock()
        base = t0 if method in ['PCA', 'Trace', 'Split'] else 0.
        if method == 'Gaussian':
            B = A
        elif method == 'Orthogonal':
            B = orth(A)*np.sqrt(d/k)
        elif method == 'PCA':
            B = P
        elif method == 'Trace':
            B = W
        elif method == 'Split':
            B = split(P, k, k//2, rng)
        else:
            beta = dict(**BETAS, Sample1=1., SampleU=np.inf)[method]
            base = t
            B, h, m = sketch(lam, V, k, beta, rng, 'sample' if method.startswith('Sample') else 'frame')
        fit = clock()-start+base
        if method == 'Split':
            Y = apply(B, U, r)[0]
            raw = np.nan
        else:
            Y = project(U, B)
            H = C @ (B.T @ B - np.eye(d))
            raw = (H*H.T).sum()
        T = (Y[:n]*np.tanh(s)[:, None])
        post = ((T.T @ T/n)**2).sum()+ (C*C).sum() - 2*((T.T @ Z/n)**2).sum()
        train = measure(Y[:n], s, n, ids, tr)
        row = dict(name=name, seed=seed, n=n, d=d, k=k, method=method, head=h, mixed=m,
                   raw=raw, post=post, fit_ms=fit*1.e3, db_J=train['J'], db_mrd=train['mrd'],
                   db_rec10=train['rec10'], **measure(Y, r, n, test, te))
        records.append(row)
    for method, key in [('PickJ', 'db_J'), ('PickD', 'db_mrd')]:
        best = min((z for z in records if z['method'] in BETAS), key=lambda z: z[key])
        records.append(dict(best, method=method, chosen=best['method'], fit_ms=np.nan))
    return records


if __name__ == '__main__':
    import argparse
    ps = argparse.ArgumentParser()
    ps.add_argument('--root', default='../../data')
    ps.add_argument('--start', type=int, default=60)
    ps.add_argument('--stop', type=int, default=63)
    ps.add_argument('--out', default='dev.csv')
    ps.add_argument('--pilot', action='store_true')
    args = ps.parse_args()
    rows = []
    for name in NAMES[:2] if args.pilot else NAMES:
        for seed in range(args.start, args.stop):
            rows.extend(run(name, seed, args.root, 128, 32, 8) if args.pilot else run(name, seed, args.root))
            print(name, seed, flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
