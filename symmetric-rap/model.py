"""All radii passed to this module are scaled by sqrt(c)."""
import numpy as np
from time import perf_counter as clock
from scipy.optimize import minimize
from dataio import unit

def distance(U,r,V,s):
    H=np.sinh((r[:,None]-s)*.5)**2+.5*np.sinh(r[:,None])*np.sinh(s)*np.maximum(0,1-U@V.T)
    return 2*np.arcsinh(np.sqrt(H))
def apply(model,U,r):
    A,mode,h=model
    W=U@A.T
    if mode=='split':
        head=W[:,:h]; tail=W[:,h:]
        norm=np.linalg.norm(tail,axis=1)
        rad=np.sqrt(np.maximum(0,1-(head**2).sum(axis=1)))
        if np.any((norm==0)&(rad>1.e-7)): raise ValueError('zero tail image')
        tail*= (rad/np.maximum(norm,1e-100))[:,None]
        return W,r
    norm=np.linalg.norm(W,axis=1)
    if norm.min()<1e-13:raise ValueError('degenerate image')
    return W/norm[:,None],r*norm if mode=='tangent' else r

def spectral(U,k):
    C=U.T@U/len(U)
    l,V=np.linalg.eigh(C)
    l=l[::-1];V=V[:,::-1].T
    delta=max(0,1-l[:k].sum())/k
    W=V[:k]*np.sqrt(1+delta/np.maximum(l[:k],1e-12))[:,None]
    return V[:k],W,l

def orth(A):
    return np.linalg.qr(A.T,mode='reduced')[0].T
def split(V,k,h,g):
    P=V[:h];Z=g.normal(size=(k-h,V.shape[1]))
    return (np.vstack([P,orth(Z-(Z@P.T)@P)]),'split',h)

def shortlists(D,k):
    p=np.argpartition(D,k-1,axis=1)[:,:k]
    return np.take_along_axis(p,np.argsort(np.take_along_axis(D,p,1),axis=1),1)

class Problem:
    def __init__(self,U,r,idx,cut=(5,10)):
        self.U=U;self.r=r; self.q=idx; self.cut=cut
        self.i=np.arange(len(idx))
        self.B=np.sinh((r[idx,None]-r)*.5)**2
        self.W=np.sinh(r[idx,None])*np.sinh(r)*.5
        D=distance(U[idx],r[idx],U,r)
        D[self.i,idx]=np.inf
        self.D=D;self.N=shortlists(D,11)
        self.scale=D[self.i,self.N[:,9]]
        self.true=[]
        for k in cut:
            target=np.zeros_like(D)
            target[self.i[:,None],self.N[:,:k]]=1
            self.true.append(target)
        self.x,self.y=np.triu_indices(10,1)
    def loss(self,flat,dist=1.,rank=0.,order=0.,local=0.,report=False):
        q=self.q; U=self.U; m=len(q);n=len(U);i=self.i;N=self.N
        A=flat.reshape(-1,U.shape[1]);Y=U@A.T;t=np.linalg.norm(Y,axis=1,keepdims=True)
        if t.min()<1e-13: raise FloatingPointError('kernel hit')
        V=Y/t
        H=self.B+self.W*np.maximum(0.,1-V[q]@V.T)
        H[i,q]=1
        D=2*np.arcsinh(np.sqrt(np.maximum(H,1e-28)))
        D[i,q]=np.inf
        E=np.divide(D,self.D,out=np.ones_like(D),where=np.isfinite(self.D))-1
        F=np.hypot(E,.002)
        val=dist*F.sum()/(m*(n-1))
        G=dist/(m*(n-1))*E/F/self.D
        if local:
            a=i[:,None];b=N[:,:10]
            val+=local*F[a,b].mean()
            G[a,b]+=local/(m*10)*E[a,b]/F[a,b]/self.D[a,b]
        details={}
        if rank:
            for k,T in zip(self.cut,self.true):
                margin=.08*self.scale
                J=shortlists(D+margin[:,None]*T,k)
                fac=1/(m*k*margin)
                diff=(D[i[:,None],N[:,:k]].sum(1)-D[i[:,None],J].sum(1))
                missed=k-T[i[:,None],J].sum(1)
                l=fac@(diff+margin*missed)
                details['bound'+str(k)]=l
                val+=rank*l/len(self.cut)
                coeff=rank*fac[:,None]/len(self.cut)
                G[i[:,None],N[:,:k]]+=coeff
                G[i[:,None],J]-=coeff
        if order:
            x,y=self.x,self.y
            a=N[:,x];b=N[:,y]
            margin=.04*self.scale[:,None]
            L=1+(D[i[:,None],a]-D[i[:,None],b])/margin
            l=np.maximum(0,L).mean();val+=order*l;details['boundInv']=l
            v=(L>0)*order/(L.size*margin)
            np.add.at(G,(i[:,None],a),v)
            np.add.at(G,(i[:,None],b),-v)
        if report:return details
        G*= -self.W/np.sqrt(np.maximum(H*(1+H),1e-56))
        B=G.T@V[q];B[q]+=G@V
        grad=((B-V*(B*V).sum(1,keepdims=True))/t).T@U
        return val,grad.ravel()
    def fit(self,A,params,steps):
        params=params.copy()
        reg=params.pop('reg',0)/np.sum(A*A)
        def f(a):
            v,g=self.loss(a,**params)
            diff=a-A.ravel()
            return v+reg*(diff@diff),g+2*reg*diff
        res=minimize(f,A.ravel(),jac=True,method='L-BFGS-B',
                     options=dict(maxiter=steps,maxcor=8,ftol=1e-11,gtol=1e-8))
        return res.x.reshape(A.shape),dict(iterations=res.nit,evals=res.nfev,objective=res.fun,status=res.status)
