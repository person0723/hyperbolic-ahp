import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import numpy as np, pandas as pd
from dataio import dataset,sources
from model import spectral,Problem,orth
from run import configs,evaluate

def check(root='../data'):
    rows=[]
    for name,n,d,k,c in configs('main'):
        if name not in ['cluster','fixed','bio-diseasome','varied']:continue
        for seed in range(3):
            U,r,A=dataset(name,n,d,k,seed,root)
            if name in sources:n=int(.75*len(r))
            g=np.random.default_rng(seed+10000)
            X=U[:n]
            P,W,l=spectral(X,k);g.normal(size=(k-k//2,d)) # align random draws in split()
            idx=g.choice(n,160,replace=False);p=Problem(X,r[:n],idx)
            for method,init,params in [('Local',W,dict(dist=1,local=.4)),('Set',W,dict(dist=1,local=.4,rank=.045)),
                                      ('Rank',W,dict(dist=0,rank=.045,order=.04)),('JointO',orth(A),dict(dist=1,local=.4,rank=.045,order=.04))]:
                B,info=p.fit(init,params,40)
                for side,ix in [('db',np.arange(n)),('new',np.arange(n,len(U)))]:
                    rows.append(dict(name=name,seed=seed,side=side,method=method,**info,**evaluate(U,r,ix,n,(B,'rap',0))))
            pd.DataFrame(rows).to_csv('ablation.csv',index=False)
            print(name,seed,flush=True)
if __name__=='__main__':check()
