"""Closed scalar formula and finite error certificate for a selected edge set."""
import os,sys
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
from experiments import dataset,sources,metrics
from geometry import prepare,local_fit
import pandas as pd
import numpy as np

def formula(L,z,g,w):
    d=w*z*(-np.expm1(-L))
    d2=np.sum(d*d)
    if d2<1.e-22:return 0.,0.,0.,0.,0.
    tau=np.clip(np.sum(w*(z-g)*d)/d2,0,1)
    mu=np.sum(d*d*L)/d2
    sd=np.sqrt(np.sum(d*d*(L-mu)**2)/d2)
    p=-np.log1p(tau*np.expm1(-mu))/mu if tau<1 else 1.
    p=np.clip(p,0,1)
    bound=np.sqrt(d2/d.size)*sd/2
    return p,tau,mu,sd,bound

def run(root,first,last,out):
    rows=[]
    for name in ['varied','fixed','cluster','tree','anisotropic',*sources]:
        for seed in range(first,last):
            n,d,k=(0,10,5) if name=='mammal' else ((0,50,12) if name in sources else (1536,64,16))
            U,r,_=dataset(name,n,d,k,seed,root)
            if name in sources:n=int(.75*len(U))
            T=U[:n]*np.tanh(r[:n,None])
            P=np.linalg.eigh(T.T@T)[1][:,::-1][:,:k-1].T
            ids=np.random.default_rng(seed+5090).choice(n,96,replace=False)
            data,loc=prepare(U[:n],r[:n],P,ids)
            L,z,g,w=loc
            p,tau,mu,sd,bound=formula(*loc)
            _,pstar,_,opt,_,steps=local_fit(*loc)
            R=np.mean(((w*z-w*g)+(w*z)*np.expm1(-L*p))**2)
            assert np.sqrt(R)-np.sqrt(opt)<=bound+1e-10
            assert R>=opt-1.00001e-8
            test=metrics(U,r,n,P,p,np.arange(n,len(U)))
            rows.append(dict(name=name,seed=seed,p=p,tau=tau,mu=mu,sd=sd,
                bound=bound,p_local=pstar,rmse=np.sqrt(R),local_rmse=np.sqrt(opt),**test))
        print(name,flush=True)
    pd.DataFrame(rows).to_csv(out,index=False)
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument('--root',default='../../data');a.add_argument('--start',type=int,default=50)
    a.add_argument('--stop',type=int,default=55);a.add_argument('--out',default='closed.csv')
    s=a.parse_args();run(s.root,s.start,s.stop,s.out)
