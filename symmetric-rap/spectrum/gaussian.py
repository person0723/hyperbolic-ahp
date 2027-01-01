"""Select the number of protected components by exact post-normalization risk."""
from study import *
from spectral import gaussian_tail, keep_head
from scipy.special import gammaln, hyp2f1


def moments(rho, m):
    if m < 2:
        raise ValueError('At least two Gaussian rows required')
    a = m/2
    x = np.minimum(rho**2, 1-1.e-13)
    factor = np.exp(2*gammaln(a+.5)-gammaln(a)-gammaln(a+1))
    mu = rho*factor*hyp2f1(.5, .5, a+1, x)
    second = 1-(m-1)/m*(1-x)*hyp2f1(1., 1., a+1, x)
    same = abs(rho) >= 1-1.e-13
    return np.where(same, np.sign(rho), mu), np.where(same, 1., second)


from functools import lru_cache
from scipy.interpolate import make_interp_spline
import mpmath as mp


def scalar_risk(gap, m):
    """High-precision MSE, gap = 1-|rho|."""
    with mp.workdps(65):
        a = mp.mpf(m)/2
        r = 1-mp.mpf(float(gap))
        x = r*r
        mu = r*mp.gamma(a+.5)**2/(mp.gamma(a)*mp.gamma(a+1))*mp.hyp2f1(.5,.5,a+1,x)
        sec = 1-(m-1)/mp.mpf(m)*(1-x)*mp.hyp2f1(1,1,a+1,x)
        return float(sec-2*r*mu+x)


@lru_cache(None)
def interpolate(m):
    nodes = np.linspace(-15., -1.7, 134)
    return make_interp_spline(nodes, np.log([scalar_risk(10.**x,m) for x in nodes]), k=5)


def stable_mse(gap, m):
    v = np.empty_like(gap)
    regular = gap >= .01
    rho = 1-gap[regular]
    mu, sec = moments(rho,m)
    v[regular] = sec-2*mu*rho+rho*rho
    near = (gap < .01) & (gap >= 1.e-15)
    if np.any(near):
        v[near] = np.exp(interpolate(m)(np.log10(gap[near])))
    for a in np.flatnonzero(gap < 1.e-15):
        v[a] = scalar_risk(gap[a],m) if gap[a] else 0.
    return v


def risk(U, r, V, k, i, j):
    """Directed edges only. Reference implementation, recomputes residuals for stability."""
    E = U.copy()
    w = 1/(np.cosh(r[i]-r[j])/(np.sinh(r[i])*np.sinh(r[j]))+
           .5*np.sum((E[i]-E[j])**2,axis=1))
    risks = []
    for h in range(k-1):
        a = np.linalg.norm(E,axis=1)
        T = E/np.maximum(a[:,None],1.e-100)
        x,y = T[i], T[j]
        gap = .5*np.minimum(np.sum((x-y)**2,axis=1),np.sum((x+y)**2,axis=1))
        v = stable_mse(gap.clip(0,1),k-h)
        value = (w*a[i]*a[j])**2*v
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite risk')
        risks.append(value.mean())
        E -= (E@V[:,h])[:,None]*V[:,h]
    return np.asarray(risks)


def edges(ids, N):
    return np.repeat(ids, 10), N[:, :10].ravel()


def observed(U, Y, r, i, j):
    b = np.tanh(r[i])*np.tanh(r[j])
    g = (U[i]*U[j]).sum(1)
    return np.mean((b*((Y[i]*Y[j]).sum(1)-g)/(1-b*g))**2)


def trial_gauss(name, seed, root, n=1536, d=64, k=16):
    if name in sources:
        n, d, k = (0, 10, 5) if name == 'mammal' else (0, 50, 12)
    U, r, A = dataset(name, n, d, k, seed, root)
    if name in sources:
        n = int(.75*len(r))
    ids = np.random.default_rng(seed+5090).choice(n, min(n, 96), replace=False)
    start = clock()
    X, s = U[:n], r[:n]
    lam, V = spectrum(X, s)
    h0 = allocation(lam, k, np.inf)[0]
    tr = original(X, s, n, ids)
    ij = edges(ids, tr[1])
    pred = risk(X, s, V, k, *ij)
    best = int(np.argmin(pred))
    ms = (clock()-start)*1.e3
    test = np.arange(n, len(U))
    te = original(U, r, n, test)
    uv = edges(test, te[1])
    # Evaluation only. This is not used to choose h.
    target = risk(U, r, V, k, *uv)
    for h in range(k-1):
        B = gaussian_tail(V, h, A)
        Y = keep_head(U, B, h)
        z = measure(Y, r, n, test, te)
        yield dict(name=name,seed=seed,n=n,d=d,k=k,h=h,proxy_h=h0,pick=best,
                   select_ms=ms,pred=pred[h],actual=observed(U, Y, r, *ij),
                   test_expect=target[h],test_actual=observed(U, Y, r, *uv), **z)


if __name__ == '__main__':
    import argparse
    ps = argparse.ArgumentParser()
    ps.add_argument('--root', default='../../data')
    ps.add_argument('--start', type=int, default=70)
    ps.add_argument('--stop', type=int, default=75)
    ps.add_argument('--out', default='gaussian.csv')
    args = ps.parse_args()
    rows = []
    for name in NAMES:
        for seed in range(args.start, args.stop):
            rows.extend(trial_gauss(name, seed, args.root))
            print(name, seed, flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
