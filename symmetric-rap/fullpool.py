"""Match the 160 anchors and initialization used in the n=20000 experiment.
Evaluate structured losses against the entire corpus. The global term keeps
the original sample. No dense n-by-n matrix is allocated."""
import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
from model import Problem,spectral,split,shortlists,distance
from dataio import dataset
from run import evaluate
from time import perf_counter
from scipy.optimize import minimize
import numpy as np
import pandas as pd

class Full:
    def __init__(self,U,r,q):
        self.U=U; self.q=q;self.r=r
        self.i=np.arange(len(q));i=self.i
        self.w=np.sinh(r)
        self.C=np.cosh(r)
        D=distance(U[q],r[q],U,r)
        D[i,q]=np.inf
        self.N=shortlists(D,10);self.scale=D[i,self.N[:,9]]
        self.x,self.y=np.triu_indices(10,1)
    def loss(self,flat,local=.4,rank=.045,order=.04):
        q=self.q;i=self.i;m=len(q);N=self.N;n=len(self.U)
        A=flat.reshape(-1,self.U.shape[1]);Y=self.U@A.T
        t=np.linalg.norm(Y,axis=1,keepdims=True);V=Y/t
        # rank by cosh(z) and adjust only the K eligible scores
        Z=V[q]@V.T;Z*= -self.w;Z*=self.w[q,None]
        Z+=self.C[q,None]*self.C
        Z[i,q]=np.inf
        a=i[:,None];z=np.arccosh(Z[a,N]);mu=.08*self.scale[:,None]
        loss=0.; ids=[];grads=[]
        err=z/dself(self)-1
        L=np.hypot(err,.002)
        loss+=local*L.mean()
        G=local*err/L/dself(self)/z.size
        for k in [5,10]:
            pos=N[:,:k];Z[a,pos]=np.cosh(z[:,:k]+mu)
            J=shortlists(Z,k)
            Z[a,pos]=np.cosh(z[:,:k])
            b=np.arccosh(Z[a,J])
            hit=(J[:,:,None]==pos[:,None,:]).any(2)
            coeff=rank/(2*m*k*mu)
            loss+=np.sum(coeff*(z[:,:k]-b+mu*(~hit)))
            G[:,:k]+=coeff
            ids.append(J);grads.append(-coeff/np.sinh(b))
        x,y=self.x,self.y
        l=1+(z[:,x]-z[:,y])/(mu/2)
        loss+=order*np.maximum(0,l).mean()
        v=order*(l>0)/l.size/(mu/2)
        np.add.at(G,(a,x),v);np.add.at(G,(a,y),-v)
        ids.append(N);grads.append(G/np.sinh(z))
        ind=np.column_stack(ids);grad=np.column_stack(grads)
        grad*=-self.w[q,None]*self.w[ind]
        M=np.zeros_like(V)
        M[q]=np.einsum('ij,ijk->ik',grad,V[ind])
        np.add.at(M,ind,grad[:,:,None]*V[q,None,:])
        H=((M-V*(M*V).sum(1,keepdims=True))/t).T@self.U
        return loss,H.ravel()

def dself(obj):
    if not hasattr(obj,'base'):
        obj.base=np.arccosh(obj.C[obj.q,None]*obj.C[obj.N]-obj.w[obj.q,None]*obj.w[obj.N]*
                   np.einsum('ik,ijk->ij',obj.U[obj.q],obj.U[obj.N]))
    return obj.base

def run(seed,save_model=False):
    n=20000;d=128;k=32
    U,r,A=dataset('cluster',n,d,k,seed,'../data')
    g=np.random.default_rng(seed+10000)
    fi=g.choice(n,768,replace=False)
    t0=perf_counter()
    X=U[fi];s=r[fi];P,W,_=spectral(X,k)
    split(P,k,k//2,g)
    idx=g.choice(768,160,replace=False)
    pre=Problem(X,s,idx)
    small=Full(X,s,idx)
    f=Full(U[:n],r[:n],fi[idx])
    # Validate active-set implementation on the same pool against dense gradient
    a,b=small.loss(W.ravel());v,h=pre.loss(W.ravel(),dist=0,local=.4,rank=.045,order=.04)
    assert np.allclose(a,v) and np.allclose(b,h,atol=1e-8)
    def obj(x):
        a,b=pre.loss(x);v,h=f.loss(x)
        return a+v,b+h
    res=minimize(obj,W.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=40,maxcor=8,ftol=1e-11,gtol=1e-8))
    cost=perf_counter()-t0
    if save_model:np.save("full_A.npy",res.x.reshape(k,d))
    out=evaluate(U,r,np.arange(n,len(r)),n,(res.x.reshape(k,d),'rap',0))
    print(seed,cost,res.nfev,out,flush=True)
    return dict(seed=seed,fit_s=cost,evals=res.nfev,grad_check=np.abs(b-h).max(),**out)

if __name__=='__main__':
    rows=[]
    for seed in range(2):
        rows.append(run(seed));pd.DataFrame(rows).to_csv('fullpool.csv',index=False)
