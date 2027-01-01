import os,sys
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
from time import perf_counter
from dataio import dataset,sources
from bridge import metrics
from geometry import sweep,direct,prepare,local_fit
import pandas as pd
def case(name,seed,root,anchors=96):
    n,d,k=(0,10,5) if name=='mammal' else ((0,50,12) if name in sources else (1536,64,16))
    U,r,_=dataset(name,n,d,k,seed,root)
    if name in sources:n=int(.75*len(r))
    X=U[:n];s=r[:n]
    T=X*np.tanh(s)[:,None]
    P=np.linalg.eigh(T.T@T)[1][:,::-1][:,:k-1].T
    ids=np.random.default_rng(seed+5090).choice(n,min(anchors,n),replace=False)
    data,loc=prepare(X,s,P,ids)
    start=perf_counter()
    curves=sweep(*data);elapsed=perf_counter()-start
    mom,local,fm,fl,f1,steps=local_fit(*loc)
    opt,a,b=curves.optimum()
    rec,c,e=curves.optimum('miss')
    order=curves.optimum('inv')[0]
    grid=np.arange(9)/8
    values=np.array([curves.at(p) for p in grid])
    pick=grid[values[:,0].argmin()]
    assert curves.at(opt)[0]<=values[:,0].min()+1e-11
    t=dict(name=name,seed=seed,n=n,d=d,k=k,anchors=len(ids),root_seconds=elapsed,
           comparisons=curves.pairs,events=curves.events,double_roots=curves.doubles,
           left=a,right=b,rec_left=c,rec_right=e,local_mse=fl,moment_mse=fm,ahp_mse=f1,steps=steps)
    methods=dict(AHP=1.,Norm=0.,Grid=pick,Moment=mom,Local=local,ExactJ=opt,ExactR=rec,ExactI=order)
    for p in set(list(methods.values())+[.375]):
        assert np.max(abs(direct(*data,p)-curves.at(p)))<1e-10,(name,p,direct(*data,p),curves.at(p))
    test={p:metrics(U,r,n,P,p,np.arange(n,len(U))) for p in set(methods.values())}
    for method,p in methods.items():
        j,m,i=curves.at(p)
        yield dict(**t,method=method,p=p,train_J=j,train_rec10=1-m,train_inv10=i,**test[p])
if __name__=='__main__':
    import argparse
    ps=argparse.ArgumentParser()
    ps.add_argument('--root',default='../../data')
    ps.add_argument('--start',type=int,default=50);ps.add_argument('--stop',type=int,default=55)
    ps.add_argument('--out',default='results.csv')
    args=ps.parse_args();rows=[]
    for name in ['varied','fixed','cluster','tree','anisotropic',*sources]:
        for seed in range(args.start,args.stop):
            t=perf_counter()
            rows.extend(case(name,seed,args.root))
            pd.DataFrame(rows).to_csv(args.out,index=False)
            print(name,seed,round(perf_counter()-t,3),rows[-1]['events'],flush=True)
