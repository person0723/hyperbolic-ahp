from geometry import prepare, sweep, direct, crossings
from closed import formula
from certify import certify_edges
import numpy as np
from scipy.optimize import brentq

def verify():
    rng=np.random.default_rng(20270101)
    checks=0
    for run in range(12):
        U=rng.normal(size=(24,9));U/=np.linalg.norm(U,axis=1)[:,None]
        r=np.ones(len(U))*2 if run%2==0 else rng.uniform(.1,4,len(U))
        P=np.eye(9)[:4];ids=np.arange(4)
        args,loc=prepare(U,r,P,ids)
        cv=sweep(*args)
        full=sweep(*args,prune=False)
        # Every interval midpoint in the unpruned crossing arrangement.
        for p in np.r_[0,1,.5*(full.left+full.right)]:
            truth=direct(*args,p)
            assert np.max(abs(cv.at(p)-truth))<1e-10
            assert np.max(abs(full.at(p)-truth))<1e-10
            checks+=1
        for attr in ('loss','miss','inv'):
            assert np.isclose(getattr(cv,attr).min(),getattr(full,attr).min())
    print('Direct vs pruned vs unpruned, tested points:',checks)
    # Two crossings: -0.21 + exp(-p*2) - exp(-p*4) = 0.
    ix,x,sgn,nd=crossings(np.array([1.,1.21]),np.array([1.,1.]),np.array([4.,2.]),np.array([0]),np.array([1]))
    assert nd==1 and np.allclose(x, -np.log([.7,.3])/2)
    print('Two crossings:',x)
    L=np.full(200,.4);z=rng.uniform(-1,1,len(L));g=z*np.exp(-.4*.39)
    p,tau,mu,sd,bound=formula(L,z,g,np.ones_like(g))
    assert abs(p-.39)<1e-12 and bound<1e-12
    print('Constant log-length optimum:',p)
    # Fixed library, unique leading eigenvector along coordinate 1.
    a,b=np.sinh(1),np.sinh(1.5)
    c=np.cosh(1)-np.cosh(1.5)
    cross=.48*np.tanh(1)**2-.95*np.sqrt(1-.95**2)*np.tanh(1.5)**2
    theta=.5*np.arcsin(2*cross/np.tanh(5)**2)
    U=np.array([[.6,.8,0],[.95,-np.sqrt(1-.95**2),0],[-np.cos(theta),np.sin(theta),0]])
    r=np.array([1.,1.5,5.])
    T=U*np.tanh(r[:,None]);C=T.T@T
    assert abs(C[0,1])<1e-14 and C[0,0]>C[1,1]
    print('Counterexample covariance:',C)
    for h,x in [(.65,1.),(.82,.8)]:
        q=np.array([x,np.sqrt(1-x*x),0])
        truth=np.cosh(r)-h*np.sinh(r)*(U@q)
        f=lambda p:c+h*(b*(x*.95)**p-a*(x*.6)**p)
        val=brentq(f,0,1)
        print('True ordering, threshold:',np.argsort(truth)+1,val)
        assert np.sign(f(1))!=np.sign(f(0))
        assert np.sign(truth[0]-truth[1])==np.sign(x-.9)
    print('All checks passed.')
if __name__=='__main__':verify()
