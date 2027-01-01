from experiments import dataset,metrics
from geometry import prepare,sweep,direct
from closed import formula
import numpy as np
import pandas as pd

def run():
    rows=[]
    for name in ['fixed','varied']:
        for seed in range(3):
            U,r,_=dataset(name,128,32,8,seed,'../../data')
            T=U[:128]*np.tanh(r[:128,None])
            P=np.linalg.eigh(T.T@T)[1][:,::-1][:,:7].T
            args,loc=prepare(U[:128],r[:128],P,np.arange(128))
            cv=sweep(*args)
            grid=min(np.arange(9)/8,key=lambda p:direct(*args,p)[0])
            for key,p in dict(AHP=1.,Norm=0.,Grid=grid,Closed=formula(*loc)[0],
                      ExactJ=cv.optimum()[0],ExactR=cv.optimum('miss')[0]).items():
                j,m,i=cv.at(p)
                assert np.allclose([j,m,i],direct(*args,p))
                rows.append(dict(name=name,seed=seed,method=key,p=p,train_J=j,train_rec10=1-m,
                                 train_inv10=i,**metrics(U,r,128,P,p,np.arange(128,256))))
    df=pd.DataFrame(rows)
    df.to_csv('small.csv',index=False)
    print(df.groupby(['name','method'])[['p','train_rec10','rec10','J','inv10']].mean().round(4))
if __name__=='__main__':run()
