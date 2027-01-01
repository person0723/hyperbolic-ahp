"""Fit one exponent on in-database comparisons without using test queries."""
import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']: os.environ[key]='1'
import numpy as np
import pandas as pd
from model import distance,shortlists
from dataio import dataset,sources
from paired import paired_metrics

def shrink(U,P,p):
    Y=U@P.T
    t=np.linalg.norm(Y,axis=1,keepdims=True)
    if np.min(t)<1.e-12:raise ValueError('zero component')
    return Y*t**(p-1)

def metrics(U,r,n,P,p,ids):
    # Query and document Lorentz lifts share k spatial coordinates.
    Y=shrink(U[:n],P,p);s=r[:n]
    tail=np.sqrt(np.maximum(0,1-(Y*Y).sum(1)))
    docs=np.c_[np.cosh(s),np.sinh(s)[:,None]*Y,np.sinh(s)*tail]
    assert np.allclose(docs[:,0]**2-(docs[:,1:]**2).sum(1),1,atol=1.e-4)
    x,y=np.triu_indices(10,1)
    blocks=[]
    for start in range(0,len(ids),64):
        idx=ids[start:start+64];Q=U[idx];t=r[idx];i=np.arange(len(t))
        V=shrink(Q,P,p)
        scale=np.sqrt(1+np.sinh(t)**2*np.maximum(0,1-(V*V).sum(1)))
        q=np.c_[np.cosh(t),np.sinh(t)[:,None]*V,np.zeros(len(t))]/scale[:,None]
        raw=q[:,:1]@docs[:,:1].T-q[:,1:]@docs[:,1:].T
        Z=scale[:,None]*raw
        assert np.allclose(Z,np.cosh(t)[:,None]*np.cosh(s)-
                           np.sinh(t)[:,None]*np.sinh(s)*(V@Y.T),atol=2.e-6)
        D=distance(Q,t,U[:n],s)
        ok=np.ones_like(D,bool)
        if np.max(idx)<n:ok[i,idx]=False
        D[~ok]=Z[~ok]=np.inf
        rawD=np.arccosh(np.maximum(raw,1))
        E=np.arccosh(np.maximum(Z,1))
        N=shortlists(D,11);M=shortlists(E,10)
        orig=E[i[:,None],N]
        def rel(B):
            return abs(np.divide(B,D,out=np.ones_like(B),where=ok)-1).sum(1)/ok.sum(1)
        row=dict(mrd=rel(E),raw_mrd=rel(rawD),inv10=(orig[:,x]>=orig[:,y]).mean(1),
                 local10=abs(orig[:,:10]/D[i[:,None],N[:,:10]]-1).mean(1),
                 swap10=(orig[:,9]>=orig[:,10]).astype(float))
        for k in (5,10):
            row['rec'+str(k)]=(N[:,:k,None]==M[:,None,:k]).any(2).mean(1)
        blocks.append(pd.DataFrame(row))
    z=pd.concat(blocks).mean().to_dict()
    z['J']=.4*(1-z['rec5'])+.4*(1-z['rec10'])+.2*z['inv10']
    return z

def fit(U,r,k,seed):
    T=U*np.tanh(r)[:,None]
    P=np.linalg.eigh(T.T@T)[1][:,::-1][:,:k-1].T
    ids=np.random.default_rng(seed+5090).choice(len(U),96,replace=False)
    v={p:metrics(U,r,len(U),P,p,ids) for p in np.arange(9)/8}
    return P,min(v,key=lambda p:v[p]['J']),v

def run(start=30,output="bridge.csv"):
    records=[]
    for name in ['varied','fixed','cluster','tree','anisotropic',*sources]:
        for seed in range(start,start+3):
            n,d,k=(0,10,5) if name=='mammal' else ((0,50,12) if name in sources else (1536,64,16))
            U,r,A=dataset(name,n,d,k,seed,'../data')
            if name in sources:n=int(len(U)*.75)
            P,p,train=fit(U[:n],r[:n],k,seed)
            for method,exp in [('AHP',1.),('Norm',0.),('Bridge',p)]:
                z=metrics(U,r,n,P,exp,np.arange(n,len(U)))
                if method=='AHP':
                    ref=paired_metrics(U,r,n,'AHP',P)
                    assert all(abs(z[key]-ref[key])<1e-7 for key in ref)
                if method=='Norm':
                    ref=paired_metrics(U,r,n,'PCA',P)
                    assert all(abs(z[key]-ref[key])<1e-7 for key in ref)
                records.append(dict(name=name,seed=seed,method=method,p=exp,fit_J=train[exp]['J'],**z))
        print(name,flush=True)
    pd.DataFrame(records).to_csv(output,index=False)
if __name__=='__main__':run()
