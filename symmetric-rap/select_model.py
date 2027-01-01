"""Independent validation over a fixed reference set, then test on unseen queries."""
import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
from run import evaluate,configs
from dataio import dataset,sources
from model import Problem,spectral,orth
from certificates import variants
import pandas as pd
import numpy as np
from time import perf_counter

def fit(X,s,k,g):
    # X and s are the reference pool only. The validation rows do not enter here.
    A=g.normal(size=(k,X.shape[1]))/np.sqrt(k)
    P,W,_=spectral(X,k)
    idx=g.choice(len(X),min(96,len(X)),replace=False)
    prob=Problem(X,s,idx)
    pool=dict(Gaussian=A,Orthogonal=orth(A),PCA=P,Trace=W,**variants(X,s,k,idx))
    for key,params in [('Dist',dict(dist=1)),('Joint',dict(dist=1,local=.4,rank=.045,order=.04)),
                       ('Prox',dict(dist=1,local=.4,rank=.045,order=.04,reg=.15))]:
        pool[key]=prob.fit(W,params,24)[0]
    return pool

def score(v):
    return dict(D=v['mrd'],R=(v['rec5']+v['rec10'])/2,
                J=.4*(1-v['rec5'])+.4*(1-v['rec10'])+.2*v['inv10'])
def experiment(name,n,d,k,c,seed,root='../data'):
    U,r,_=dataset(name,n,d,k,seed,root)
    if name in sources:n=int(.75*len(r))
    # Last 20% of the nominal database reserved for validation only.
    m=int(.8*n);g=np.random.default_rng(seed+405)
    t=perf_counter()
    pool=fit(U[:m],r[:m],k,g)
    val={key:evaluate(U[:n],r[:n],np.arange(m,n),m,(A,'rap',0)) for key,A in pool.items()}
    pick={h:min(pool,key=lambda key:score(val[key])[h]) for h in ['D','J']}
    cost=perf_counter()-t
    for key,A in pool.items():
        test=evaluate(U,r,np.arange(n,len(U)),m,(A,'rap',0))
        yield dict(name=name,seed=seed,n=m,k=k,d=d,nval=n-m,ntest=len(U)-n,method=key,
                   pickD=int(pick['D']==key),pickJ=int(pick['J']==key),fit_select_s=cost,
                   **{'val_'+h:v for h,v in score(val[key]).items()},**score(test),**test)
if __name__=='__main__':
    rows=[]
    for cfg in configs('main'):
        for seed in range(10,15):
            rows.extend(experiment(*cfg,seed))
            pd.DataFrame(rows).to_csv('selection.csv',index=False)
            print(cfg,seed,flush=True)
