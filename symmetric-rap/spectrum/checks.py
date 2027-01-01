from gaussian import *
from spectral import frame
from scipy.integrate import quad
from scipy.special import beta as beta_fn


def check_moments():
    # After the radial Laplace change of variables, integrate out one variable.
    worst = 0.
    for m in [2, 3, 4, 8, 16, 64]:
        a = m/2
        for r in [-.997,-.85,0.,.1,.98,.999]:
            def f(t):
                return 2*np.cos(t)**(2*a) / np.sqrt(1-(r*np.sin(t))**2)
            def g(t):
                return (1.-t)**(a-1)/(1-r*r*t)
            z = quad(f, 0, np.pi/2, epsabs=1.e-12, epsrel=1.e-12)[0]
            mu = m*r/(2*np.pi)*beta_fn(.5,a+.5)*z
            s = 1-(m-1)/2*(1-r**2)*quad(g,0,1,epsabs=1.e-12,epsrel=1.e-12)[0]
            worst = max(worst, np.max(abs(np.array(moments(r,m))-[mu,s])))
    print('moments vs quadrature:', worst)
    assert worst < 1.e-9
    g = np.random.default_rng(104)
    worst = 0.
    for m in [2,3,8,16]:
        for r in [-.98,0.,.8,.99]:
            q = r*g.chisquare(m,100000)**.5+(1-r*r)**.5*g.normal(size=100000)
            R = q/np.sqrt(q*q+(1-r*r)*g.chisquare(m-1,len(q)))
            for vals, ref in zip((R,R*R),moments(r,m)):
                worst = max(worst, abs(vals.mean()-ref)/vals.std()*np.sqrt(len(q)))
    print('Monte Carlo maximum standard errors:', worst)
    assert worst < 5


def check_spectral():
    g = np.random.default_rng(701)
    worst = 0.
    for t in range(160):
        d = int(g.integers(5,100))
        k = int(g.integers(2,d))
        lam = np.sort(np.exp(g.uniform(-10,0,d)))[::-1] if t % 4 else np.ones(d)
        V = np.linalg.qr(g.normal(size=(d,d)))[0]
        for beta in BETAS.values():
            h, f, tau = allocation(lam,k,beta)
            B, _, m = sketch(lam,V,k,beta,g)
            R = B @ V * np.sqrt(lam)
            H = R.T @ R
            diag = np.r_[lam[:h], tau*f, np.zeros(d-h-m)]
            gap = max(np.max(abs(H.diagonal()-diag)),np.max(abs(R@R.T-np.diag(np.r_[lam[:h],np.full(k-h,tau)]))))
            if np.isfinite(beta):
                W = (1+beta)*lam-beta*diag
                gap = max(gap, abs(np.sum((H-np.diag(W))**2)-np.sort(W**2)[:d-k].sum()))
            else:
                gap = max(gap, np.max(abs(diag-lam)))
            worst = max(worst,gap)
    print('spectral identities, 960 cases:', worst)
    assert worst < 1.e-8


def check_risk():
    U, r, G = dataset('tree',128,32,8,33,None)
    X, s = U[:128], r[:128]
    lam, V = spectrum(X,s)
    i, j = edges(np.arange(64),original(X,s,128,np.arange(64))[1])
    ref = risk(X,s,V,8,i,j)
    rng = np.random.default_rng(558)
    for h in [0,2,6]:
        z = []
        for _ in range(1200):
            B = gaussian_tail(V,h,rng.normal(size=G.shape))
            Y = keep_head(X,B,h)
            assert np.allclose(Y[:, :h], X@V[:, :h])
            z.append(observed(X,Y,s,i,j))
        err = abs(np.mean(z)-ref[h]) / np.std(z)*np.sqrt(len(z))
        print('h, theory, Monte Carlo, standardized error:',h,ref[h],np.mean(z),err)
        assert err < 5


if __name__ == '__main__':
    check_moments()
    check_spectral()
    check_risk()
    worst = 0.
    for m in range(2,17):
        gaps = np.r_[np.logspace(-14.955,-2.012,9),.01,.101,.8]
        exact = np.array([scalar_risk(t,m) for t in gaps])
        worst = max(worst, np.max(abs(stable_mse(gaps,m)/exact-1)))
    print('near-parallel and ordinary pairs, max relative error on 180 checks:', worst)
    assert worst < 1.e-6
