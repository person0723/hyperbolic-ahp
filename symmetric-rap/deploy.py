"""Fit a reusable RAP map. Inputs are polar coordinates, radius in curvature -c."""
from fullpool import Full
from model import spectral,Problem,apply
from scipy.optimize import minimize
import numpy as np

def fit_rap(U,r,k,c=1.,method='Trace',seed=0,anchors=160,pool_size=768,steps=40):
    U=np.asarray(U,dtype=float); r=np.asarray(r,dtype=float)
    n,d=U.shape
    if not 2<=k<d or r.shape!=(n,) or c<=0 or not np.all(np.isfinite(r)&(r>0)):
        raise ValueError('Expect positive finite radii, c>0, and 2<=k<d.')
    if not np.allclose(np.linalg.norm(U,axis=1),1.,atol=1e-7,rtol=1e-7):
        raise ValueError('Expected unit directions')
    rng=np.random.default_rng(seed+10000)
    fi=rng.choice(n,pool_size,replace=False) if n>pool_size else np.arange(n)
    X=U[fi]; a=r*np.sqrt(c);s=a[fi]
    P,W,_=spectral(X,k)
    if method=='Trace':A=W
    elif method=='PCA':A=P
    else:
        if len(X)<12 or anchors<1:raise ValueError('Need >=12 pool points and positive anchor count.')
        # Align anchor sampling with run.py (which also evaluates a Split baseline).
        rng.normal(size=(k-k//2,d))
        idx=rng.choice(len(X),min(len(X),anchors),replace=False)
        prob=Problem(X,s,idx)
        if not prob.D.min()>0:raise ValueError('Remove duplicate points before fitting.')
        cfg={'Dist':dict(dist=1.),'Joint':dict(dist=1,local=.4,rank=.045,order=.04),
             'Prox':dict(dist=1,local=.4,rank=.045,order=.04,reg=.15)}
        if method=='Full':
            big=Full(U,a,fi[idx])
            def obj(v):
                b,g=prob.loss(v);z,h=big.loss(v)
                return b+z,g+h
            res=minimize(obj,W.ravel(),jac=True,method='L-BFGS-B',
                         options=dict(maxiter=steps,maxcor=8,ftol=1e-11,gtol=1e-8))
            A=res.x.reshape(k,d)
        elif method in cfg:A,_=prob.fit(W,cfg[method],steps)
        else:raise ValueError('Choose Trace/PCA/Dist/Joint/Prox/Full.')
    if not np.isfinite(A).all() or np.min(np.linalg.norm(U@A.T,axis=1))<1.e-12:
        raise ValueError('Degenerate image on database.')
    return A

def project(A,U,r):
    return apply((A,'rap',0),np.asarray(U,float),np.asarray(r,float))

if __name__=='__main__':
    from dataio import dataset
    U,r,_=dataset('varied',128,32,8,0,'../data')
    for method in ['Trace','PCA','Dist','Joint','Prox','Full']:
        A=fit_rap(U[:128],r[:128],8,method=method,steps=4)
        V,s=project(A,U[128:],r[128:])
        assert np.allclose(s,r[128:]) and np.allclose(np.linalg.norm(V,axis=1),1)
        print(method,'ok')
