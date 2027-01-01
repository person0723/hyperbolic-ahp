"""Finite-k Gaussian RAP inversion probability for two equal-radius candidates."""
import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import numpy as np
from scipy.special import stdtr,betaincinv,roots_legendre
import pandas as pd
from dataio import dataset
from model import distance,shortlists

def inversion(a,b,h,k,order=128):
    """a,b: cosines with query. h: cosine of orthogonal residuals. a>b."""
    a,b,h=np.broadcast_arrays(*(np.asarray(x,float) for x in (a,b,h)))
    if k<2 or np.any(abs(h)>=1) or np.any(abs(a)>=1) or np.any(abs(b)>=1):
        raise ValueError('Nondegenerate triple and k >= 2 required')
    alpha=(a/np.sqrt(1-a*a))[...,None]
    beta=(b/np.sqrt(1-b*b))[...,None]
    h=h[...,None]
    nodes,w=roots_legendre(order)
    s=betaincinv((k-1)/2,(k-1)/2,(nodes+1)/2)
    t=(2*s-1)/np.sqrt(s*(1-s))*np.sqrt(1-h*h)
    x=np.exp(np.arcsinh(t*.5))
    z=np.sqrt(k)*(beta*x-alpha)/np.sqrt((x-h)**2+1-h*h)
    return (stdtr(k,z)@w)*.5

def brute(a,b,h,k,draws,seed):
    """Independent direct simulation on the three-dimensional source span."""
    rng=np.random.default_rng(seed)
    hits=0
    for start in range(0,draws,5000):
        q,x,y=rng.normal(size=(3,min(5000,draws-start),k))
        u=a*q+np.sqrt(1-a*a)*x
        v=b*q+np.sqrt(1-b*b)*(h*x+np.sqrt(1-h*h)*y)
        su=np.sum(q*u,1)/np.linalg.norm(u,axis=1)
        sv=np.sum(q*v,1)/np.linalg.norm(v,axis=1)
        hits+=(sv>=su).sum()
    return hits/draws

def pilot():
    # Every query's 10th and 11th document are fixed before projecting.
    results=[]
    for seed in range(3):
        U,r,_=dataset('fixed',128,32,8,seed,'../data')
        U=U[:128];r=r[:128]
        i=np.arange(128)
        D=distance(U,r,U,r);D[i,i]=np.inf
        j,l=shortlists(D,11)[:,9:11].T
        a=(U*U[j]).sum(1); b=(U*U[l]).sum(1)
        h=((U[j]*U[l]).sum(1)-a*b)/np.sqrt((1-a*a)*(1-b*b))
        assert np.all(a>b)
        for k in [4,8,16,32]:
            p=inversion(a,b,h,k,256)
            rg=np.random.default_rng(seed+1000+k*10)
            # Each draw supplies one correlated observation across the 128 queries.
            rates=[]
            for it in range(40):
                V=U@rg.standard_normal((50,32,k))
                V/=np.linalg.norm(V,axis=2,keepdims=True)
                rates.extend(((V*V[:,j]).sum(2)<=(V*V[:,l]).sum(2)).mean(1))
            results.append(dict(seed=seed,k=k,matrices=len(rates),pred=p.mean(),
                       observed=np.mean(rates),mc_se=np.std(rates,ddof=1)/np.sqrt(len(rates)),
                       quad_change=np.max(abs(p-inversion(a,b,h,k,128)))))
    pd.DataFrame(results).to_csv('boundary.csv',index=False)

if __name__=='__main__':
    rows=[]
    for k in [4,8,16,32]:
        for h in [-.8,0,.8]:
            a,b=.52,.34
            p=inversion(a,b,h,k,512)
            obs=brute(a,b,h,k,100000,1000+k+int(h*10))
            assert abs(p-obs)<.008
            assert abs(inversion(b,a,h,k,512)+p-1)<1e-10
            rows.append(dict(k=k,a=a,b=b,h=h,pred=p,observed=obs,draws=100000))
    pd.DataFrame(rows).to_csv('triples.csv',index=False)
    pilot()
