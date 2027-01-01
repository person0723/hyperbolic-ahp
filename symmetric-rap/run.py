import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import numpy as np
import pandas as pd
from time import perf_counter as clock
from dataio import dataset,sources
from model import apply,Problem,orth,spectral,split,distance,shortlists
import argparse

def evaluate(U,r,idx,n,model):
    V,s=apply(model,U,r)
    rows=[]
    for begin in range(0,len(idx),64):
        q=idx[begin:begin+64];i=np.arange(len(q));a=i[:,None]
        D=distance(U[q],r[q],U[:n],r[:n])
        B=distance(V[q],s[q],V[:n],s[:n])
        if max(q)<n:
            D[i,q]=B[i,q]=np.inf
        assert np.min(D)>0
        E=np.abs(np.divide(B,D,out=np.ones_like(B),where=np.isfinite(D))-1)
        N=shortlists(D,11);M=shortlists(B,11)
        e=E[a,N[:,:10]]
        z=B[a,N[:,:10]]
        x,y=np.triu_indices(10,1)
        v=dict(mrd=E.sum(1)/np.isfinite(D).sum(1),worst=E.max(1),local10=e.mean(1),
               inv10=(z[:,x]>=z[:,y]).mean(1),gap10=(D[i,N[:,10]]-D[i,N[:,9]])/D[i,N[:,9]])
        for k in [5,10]:
            hits=(N[:,:k,None]==M[:,None,:k]).any(2).sum(1)
            v['rec'+str(k)]=hits/k
            v['perfect'+str(k)]=(hits==k).astype(float)
            # certified upper bound on misses via original midpoint threshold
            h=(D[i,N[:,k-1]]+D[i,N[:,k]])*.5
            pos=D<h[:,None]
            fp=((B<=h[:,None])&~pos).sum(1)
            fn=((B>=h[:,None])&pos).sum(1)
            ub=np.minimum(1,(fp+fn)/k)
            assert np.all(ub+1e-9>=1-hits/k)
            v['threshold'+str(k)]=ub
        rows.append(pd.DataFrame(v))
    tab=pd.concat(rows)
    out=tab.mean().to_dict()
    out.update(worst=tab.worst.max(),p90query=tab.mrd.quantile(.9))
    return out

def case(name,n,d,k,seed,c,root,stage):
    U,r,A=dataset(name,n,d,k,seed,root)
    r*=np.sqrt(c)
    if name in sources:n=int(len(U)*.75)
    g=np.random.default_rng(seed+10000)
    t=clock(); O=orth(A);ot=clock()-t
    # Fit on a bounded subset. No future queries enter the fit.
    fi=g.choice(n,min(n,768),replace=False) if n>768 else np.arange(n)
    X=U[fi];s=r[fi]
    t=clock(); P,W,l=spectral(X,k);pt=clock()-t
    stats={}
    models={'Gaussian':(A,'rap',0,0.),'Tangent':(A,'tangent',0,0.),
            'Orthogonal':(O,'rap',0,ot),'PCA':(P,'rap',0,pt),'Trace':(W,'rap',0,pt)}
    t=clock();h=k//2;S=split(P,k,h,g)
    models['Split']=(*S,pt+clock()-t)
    t=clock()
    anchors=g.choice(len(fi),min(160,len(fi)),replace=False)
    prob=Problem(X,s,anchors)
    setup=clock()-t
    opts=[('Dist',W,dict(dist=1),pt),('Joint',W,dict(dist=1,local=.4,rank=.045,order=.04),pt)]
    if stage!='dev':
        opts+=[('Prox',W,dict(dist=1,local=.4,rank=.045,order=.04,reg=.15),pt)]
    if stage in ('dev','ablate'):
        opts+=[('Local',W,dict(dist=1,local=.4),pt),('Set',W,dict(dist=1,local=.4,rank=.045),pt),
               ('Rank',W,dict(dist=0,rank=.045,order=.04),pt),('JointO',O,dict(dist=1,local=.4,rank=.045,order=.04),ot)]
    for method,start,params,init in opts:
        t=clock();B,info=prob.fit(start,params,40)
        models[method]=(B,'rap',0,init+setup+clock()-t)
        stats[method]=info
    train=np.arange(n) if n<=1024 else g.choice(n,384,replace=False)
    test=np.arange(n,len(U))
    for method,(B,mode,h,cost) in models.items():
        model=(B,mode,h)
        T=U[:min(len(U),1024)];R=r[:len(T)]
        apply(model,T,R)
        times=[]
        for _ in range(7):
            t=clock();apply(model,T,R);times.append((clock()-t)/len(T)*1e6)
        info=dict(name=name,seed=seed,n=n,d=d,k=k,c=c,method=method,fit_n=len(X),anchors=len(anchors),
                  fit_s=cost,batched_us=np.median(times),mass=l[:k].sum(),min_norm=np.linalg.norm(X@B.T,axis=1).min(),**stats.get(method,{}))
        if method in ['Trace','Joint','Dist','Set','Local','Rank','JointO','Prox','PCA','Orthogonal','Gaussian']:
            info.update(prob.loss(B.ravel(),rank=1,order=1,report=True))
            audit=evaluate(X,s,anchors,len(X),model)
            assert info['boundInv']+1e-7>=audit['inv10']
            for j in [5,10]:assert info['bound'+str(j)]+1e-7>=1-audit['rec'+str(j)]
            info.update({f'fit_{key}':audit[key] for key in ['rec5','rec10','inv10']})
        for side,ix in [('db',train),('new',test)]:
            yield dict(**info,side=side,queries=len(ix),**evaluate(U,r,ix,n,model))

def configs(stage):
    small=[(a,128,32,8,1) for a in ['varied','fixed']]
    medium=[(a,640,64,16,1) for a in ['varied','fixed','anisotropic','cluster','tree']]
    real=[(a,0,50,12,1) for a in ['ca-CSphd','bio-diseasome','phylo-tree']]+[('mammal',0,10,5,1)]
    if stage=='dev':return small+medium+real
    if stage=='small':return small
    if stage=='ablate':return medium+real
    if stage=='main':return medium+real
    if stage=='scale':return [('cluster',20000,128,32,1),('anisotropic',4096,128,16,1),('tree',4096,128,64,1)]
    if stage=='extra':return [('cluster',640,64,16,c) for c in [.0625,4]]+[(a,640,64,k,1) for a in ['varied','tree','anisotropic','cluster'] for k in [8,32]]
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('start',type=int);p.add_argument('stop',type=int)
    p.add_argument('--data',default='../data'); a=p.parse_args()
    rows=[]
    for cfg in configs(a.stage):
        for seed in range(a.start,a.stop):
            name,n,d,k,c=cfg;t=clock()
            rows.extend(case(name,n,d,k,seed,c,a.data,a.stage))
            pd.DataFrame(rows).to_csv(a.stage+'.csv',index=False)
            print(cfg,seed,round(clock()-t,3),flush=True)
