"""Finite-difference gradient, projected distances, spectral and probability checks."""
import numpy as np
from model import Problem,spectral,apply,distance
from dataio import dataset,unit
from run import evaluate
import pandas as pd

def test():
    U,r,A=dataset('varied',128,32,8,0,'../data')
    U=U[:128];r=r[:128]
    g=np.random.default_rng(103)
    p=Problem(U,r,np.arange(100))
    f=lambda x:p.loss(x,dist=1,local=.4,rank=.045,order=.04)
    v,b=f(A.ravel()); err=[]
    for i in range(10):
        delta=g.normal(size=A.shape).ravel()
        h=1e-7
        diff=(f(A.ravel()+delta*h)[0]-f(A.ravel()-delta*h)[0])/(2*h)
        err.append(abs(diff-b@delta))
    print('max gradient absolute error',max(err))
    assert max(err)<1e-6
    # Gaussian condition number tail
    for k in (2,4,8,16):
        Z=g.normal(size=(50000,k,2));a,b=Z.transpose(2,0,1)
        s=(a*a).sum(1);t=(b*b).sum(1);z=(a*b).sum(1)
        y=np.sqrt((s-t)**2+4*z*z)/(s+t)
        K=np.sqrt((1+y)/(1-y))
        for l in (1.5,2.,4.):
            pred=(2*l/(1+l*l))**(k-1)
            obs=np.mean(K>l)
            assert abs(obs-pred)<.01
            print('tail',k,l,pred,obs)
        u=g.uniform(-1,1,len(s))
        V=unit(a);W=unit(u[:,None]*a+np.sqrt(1-u*u)[:,None]*b)
        q=np.sqrt((1-(V*W).sum(1))/(1-u))
        x=g.uniform(.01,10,len(s));w=g.uniform(.01,10,len(s))
        H=np.sinh((x-w)/2)**2; B=.5*np.sinh(x)*np.sinh(w)*(1-u)
        ratio=np.arcsinh(np.sqrt(H+B*q*q))/np.arcsinh(np.sqrt(H+B))
        assert np.all((1/K-1e-9<=ratio)&(ratio<=K+1e-9))
    G=U@U.T;W=spectral(U,8)[1]
    Y=U@W.T
    eig=np.linalg.eigvalsh(U.T@U)[::-1]
    lower=(eig[8:]**2).sum()+eig[8:].sum()**2/8
    assert np.allclose(lower,((Y@Y.T-G)**2).sum())
    orig=pd.read_csv('pilot/runs.csv').replace({'RAP':'Gaussian'})
    new=pd.read_csv('small.csv').query("side=='db'").rename(columns={'name':'group'})
    a=orig.merge(new,on=['group','seed','method'])
    assert len(a)==12 and np.allclose(a.MRD,a.mrd,atol=1e-13,rtol=0) and np.allclose(a.recall5,a.rec5)
    print('paired pilot matches',len(a),'runs',abs(a.MRD-a.mrd).max())
    print('all tests passed')
if __name__=='__main__':test()
