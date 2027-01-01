"""Non-asymptotic bounds, radial and neighborhood-weighted spectral ablations."""
import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import numpy as np
import pandas as pd
from run import configs,evaluate
from dataio import dataset,sources
from model import spectral,distance,unit,shortlists
from time import perf_counter

def stats(U,r,A):
    G=U@U.T
    V=unit(U@A.T)
    g=V@V.T
    D=distance(U,r,U,r); B=distance(V,r,V,r)
    np.fill_diagonal(D,1.)
    R=r[:,None]+r
    S=np.abs(r[:,None]-r)
    z=np.eye(len(G),dtype=bool)
    delta=g-G
    L=(D-S)/D/np.where(z,1.,1-G)
    low=(R-D)/D/(1+G)
    L[z]=low[z]=delta[z]=0
    E=np.abs(B/D-1);E[z]=0
    assert np.all(E+1e-8>=low*np.abs(delta))
    assert np.all(E-1e-8<=L*np.abs(delta))
    # Trace relaxation and true angular squared gap
    vals=np.linalg.eigvalsh(U.T@U)[::-1]
    k=len(A)
    lb=(vals[k:]**2).sum()+vals[k:].sum()**2/k
    assert np.sum(delta**2)+1e-7>=lb
    # radial bound and optimal diagonal-free scaling of this simple global minorant
    a=r.min();b=r.max()
    beta=1/(4*b/np.tanh(a))
    assert np.all(E+1e-8>=beta*np.abs(delta))
    m=len(U)*(len(U)-1)
    return dict(ratio=np.sum(delta**2)/lb,lb2=lb/m, mrd=E.sum()/m,
                lower=beta*max(.5*lb,2*vals[k:].sum())/m,
                chord_lb=(low*np.abs(delta)).sum()/m,chord_ub=(L*np.abs(delta)).sum()/m)
def variants(U,r,k,idx):
    D=distance(U[idx],r[idx],U,r)
    i=np.arange(len(idx));D[i,idx]=1.
    L=(D-np.abs(r[idx,None]-r))/D/np.maximum(1e-13,1-U[idx]@U.T)
    L[i,idx]=0
    D[i,idx]=np.inf
    hits=np.bincount(shortlists(D,10).ravel(),minlength=len(r))
    def fit(w):
        return spectral(U*np.sqrt(w/w.mean())[:,None],k)[1]
    return {'Radial':fit(np.sqrt((L**2).mean(0))),'Freq':fit(1+hits/hits.mean())}

def run(root='../data'):
    out=[]; cert=[]
    for stage,seeds in [('small',range(3)),('main',range(5))]:
        for name,n,d,k,c in configs(stage):
            for seed in seeds:
                U,r,A=dataset(name,n,d,k,seed,root)
                if name in sources:n=int(.75*len(r))
                g=np.random.default_rng(seed+10000)
                fi=g.choice(n,min(n,768),replace=False) if n>768 else np.arange(n)
                idx=g.choice(len(fi),min(160,len(fi)),replace=False)
                X=U[fi];s=r[fi]
                t=perf_counter();models=variants(X,s,k,idx);cost=perf_counter()-t
                P,W,_=spectral(X,k)
                for key,B in dict(PCA=P,Trace=W,**models).items():
                    info=dict(stage=stage,name=name,n=n,seed=seed,method=key)
                    # never exceed 128x128 for dense theorem checks (audit subsample)
                    cert.append(dict(**info,**stats(X[:128],s[:128],B)))
                    if key in models:
                        for side,ix in [('db',np.arange(n)),('new',np.arange(n,len(U)))]:
                            out.append(dict(**info,side=side,both_fit_s=cost,**evaluate(U,r,ix,n,(B,'rap',0))))
    pd.DataFrame(out).to_csv('weights.csv',index=False)
    pd.DataFrame(cert).to_csv('bounds.csv',index=False)
if __name__=='__main__':run()
