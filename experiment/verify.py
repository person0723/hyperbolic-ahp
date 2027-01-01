import csv
import numpy as np
import collections
def data(path):
    with open(path) as f:
        return list(csv.DictReader(f))
r={(x["kind"],x["seed"],x["equal"],x["method"]):float(x["recall10"]) for x in data('order.csv')}
assert len(r)==560
l=[x for x in data('lift.csv') if x["n"]=="1024"]
assert len(l)==400
for x in l:
    assert abs(float(x['r10'])-r[x['kind'],x['seed'],x['equal'],x['method'].replace('exact15','AHP')])<1e-12
for e in "01":
    for m in ['RAP','PCA','exact15']:
        z=[x for x in l if x['method']==m and x['equal']==e]
        assert len(z)==40
        print(e,m,'raw MAE, corrected MAE, certificate fraction (AHP only)',*[np.mean([float(x[k]) for x in z]) if z[0][k] else None for k in ('raw_mae','corrected_mae','margin_cert')])
# Check the spectral counterexample and the recall bound for every AHP query.
from order import sample, projection, scores, lift
def point(r,w):
    return np.r_[np.cosh(r),np.sinh(r)*w]
a,b,c=np.eye(3)
X=np.array([point(2,b),point(1,c),point(4,a),point(4,-a)])
Q=np.array([point(2.1,b)])
P=projection(X,2,0,0,0)[0]
Y,Z,scale=lift(X,Q,P)
assert np.argmin(scores(X,Q))==0 and np.argmin(scores(Y,Z))==1
for kind in ('uniform','clusters6','clusters','clusters12'):
    for seed in range(180,190):
        for equal in (0,1):
            X,Q=sample(kind,seed,n=1024)
            if equal:
                for A in (X,Q):
                    A[:,0]=np.cosh(3.)
                    A[:,1:]*=np.sinh(3.)/np.linalg.norm(A[:,1:],axis=1,keepdims=True)
            P,L,ell,_=projection(X,16,0,0,0)
            Y,Z,scale=lift(X,Q,P)
            g=scores(X,Q)
            h=scores(Y,Z)*scale[:,None]
            ix=g.argsort(1)
            ixh=h.argsort(1)
            m=10-(ix[:,:10,None]==ixh[:,None,:10]).any(2).sum(1)
            s=np.take_along_axis(g,ix,axis=1)
            delta=s[:,10]-s[:,9]
            err=((g-h)**2).sum(1)
            assert np.all(m*delta**2<=2*err+1e-9)
            assert np.all(err<=X[:,0].max()**2*(Q[:,1:]**2).sum(1)*ell+1e-8)
print('Verified 17280 AHP queries, plus the counterexample.')
