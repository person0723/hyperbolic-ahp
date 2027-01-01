"""Paired new-query evaluations. All nearest-neighbor lists use the full reference set."""
import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import numpy as np
import pandas as pd
from time import perf_counter
from dataio import dataset,sources
from model import distance,shortlists,orth,apply,spectral
from deploy import fit_rap

def paired_metrics(U,r,n,kind,B):
    # AHP uses its query scale correction for original distance estimation.
    # This corrected metric is not the intrinsic distance between two compressed points.
    X=U[:n];s=r[:n];x,y=np.triu_indices(10,1)
    if kind=='AHP':
        Y=X@B.T; doc=np.c_[Y,np.sqrt(np.maximum(0,1-(Y*Y).sum(1)))]
    else:
        Y=apply((B,'rap',0),X,s)[0]
    rows=[]
    for i in range(n,len(U),64):
        Q=U[i:i+64];t=r[i:i+64];j=np.arange(len(t))
        D=distance(Q,t,X,s)
        if kind=='AHP':
            V=Q@B.T
            scale=np.sqrt(1+np.sinh(t)**2*np.maximum(0,1-(V*V).sum(1)))
            Z=np.cosh(t)[:,None]*np.cosh(s)-np.sinh(t)[:,None]*np.sinh(s)*(V@Y.T)
            E=np.arccosh(np.maximum(Z,1))
            raw=np.arccosh(np.maximum(Z/scale[:,None],1))
            qlift=np.c_[V,np.zeros(len(t))]
            check=(np.cosh(t)[:,None]*np.cosh(s)-np.sinh(t)[:,None]*np.sinh(s)*(qlift@doc.T))/scale[:,None]
            assert np.allclose(check,Z/scale[:,None]) and np.allclose(np.linalg.norm(doc,axis=1),1)
        else:
            V=apply((B,'rap',0),Q,t)[0];raw=E=distance(V,t,Y,s)
        N=shortlists(D,11); M=shortlists(E,11)
        orig=E[j[:,None],N]
        assert np.all(np.diff(np.take_along_axis(D,N,1),axis=1)>0)
        row=dict(mrd=np.mean(abs(E/D-1),1),raw_mrd=np.mean(abs(raw/D-1),1),
                 local10=abs(orig[:,:10]/D[j[:,None],N[:,:10]]-1).mean(1),
                 inv10=(orig[:,x]>=orig[:,y]).mean(1),swap10=(orig[:,9]>=orig[:,10]).astype(float))
        for k in [5,10]:
            row['rec'+str(k)]=(N[:,:k,None]==M[:,None,:k]).any(2).mean(1)
        rows.append(pd.DataFrame(row))
    return pd.concat(rows).mean().to_dict()

def experiment(name,seed):
    real=name in sources
    n,d,k= (0,10,5) if name=='mammal' else ((0,50,12) if real else (1536,64,16))
    U,r,A=dataset(name,n,d,k,seed,'../data')
    if real:n=int(.75*len(U))
    m=min(n//2,384)
    X=U[:n];s=r[:n]
    for method in ['Gaussian','Orthogonal','PCA','AHP','Joint','Full']:
        start=perf_counter()
        if method=='Gaussian': B=A
        elif method=='Orthogonal':B=orth(A)
        elif method=='PCA':B=spectral(X,k)[0]
        elif method=='AHP':
            T=X*np.tanh(s)[:,None]
            B=np.linalg.eigh(T.T@T)[1][:,::-1][:,:k-1].T
        else:B=fit_rap(X,s,k,method=method,seed=seed,anchors=96,pool_size=m,steps=24)
        fit=perf_counter()-start
        yield dict(name=name,seed=seed,method=method,d=d,k=k,docs=n,queries=len(r)-n,
                   sample=m,fit_s=fit,**paired_metrics(U,r,n,method,B))

if __name__=='__main__':
    rows=[]
    for name in ['varied','fixed','cluster','tree','anisotropic',*sources]:
        for seed in range(30,33):
            rows.extend(experiment(name,seed))
            pd.DataFrame(rows).to_csv('paired.csv',index=False)
            print(name,seed,flush=True)
    pd.DataFrame(rows).groupby(['name','method'])[['mrd','raw_mrd','local10','rec5','rec10','inv10','swap10','fit_s']].agg(['mean','std']).to_csv('paired_summary.csv')
