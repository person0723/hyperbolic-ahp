import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import timeit
import numpy as np
import pandas as pd
from model import apply,spectral,orth,Problem
from dataio import dataset
from run import evaluate
from select_model import fit,score

def benchmark():
    rows=[]
    for d,k in [(32,8),(64,16),(128,32)]:
        U,r,A=dataset('cluster',1024,d,k,44,'../data')
        X=U[:1024]
        g=np.random.default_rng(44);W=spectral(X,k)[1]
        p=Problem(X,r[:1024],np.arange(64))
        J,_=p.fit(W,dict(dist=1,local=.4,rank=.045,order=.04),12)
        tg=timeit.repeat(lambda:g.normal(size=(k,d))/np.sqrt(k),number=100,repeat=7)
        for name,B in [('Gaussian',A),('Tangent',A),('PCA',spectral(X,k)[0]),('Orthogonal',orth(A)),('Joint',J)]:
            model=B,('tangent' if name=='Tangent' else 'rap'),0
            for b in (1,1024):
                count=1000 if b==1 else 20
                f=lambda:apply(model,U[:b],r[:b])
                f()
                a=timeit.repeat(f,number=count,repeat=7)
                rows.append(dict(d=d,k=k,batch=b,method=name,us_each=1e6*np.median(a)/count/b,
                                 draw_us=np.median(tg)*1e4))
    pd.DataFrame(rows).to_csv('latency.csv',index=False)

def example():
    U,r,_=dataset('cluster',640,64,16,10,'../data')
    m=512;n=640
    pool=fit(U[:m],r[:m],16,np.random.default_rng(415))
    val={name:score(evaluate(U[:n],r[:n],np.arange(m,n),m,(B,'rap',0))) for name,B in pool.items()}
    keys=[min(pool,key=lambda name:val[name][goal]) for goal in ('D','J')]
    np.savez('example.npz',distance=pool[keys[0]],retrieval=pool[keys[1]],names=keys)
    print(keys)
    for key in keys:
        out=evaluate(U,r,np.arange(n,len(r)),m,(pool[key],'rap',0))
        print(key,out)
        expected=pd.read_csv('selection.csv').query('name=="cluster" and seed==10 and method==@key').iloc[0]
        assert np.isclose(out['rec10'],expected.rec10) and np.isclose(out['mrd'],expected.mrd)

if __name__=='__main__': example();benchmark()
