"""Continuous exponent selection, with no numerical p-grid for the sweep."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Curves:
    left: np.ndarray
    right: np.ndarray
    loss: np.ndarray     # J
    miss: np.ndarray     # 1-Recall@10
    inv: np.ndarray      # inversions among the original ten
    pairs: int
    events: int
    doubles: int

    def optimum(self,which='loss'):
        y=getattr(self,which)
        ix=np.flatnonzero(y <= y.min()+1e-12)
        # merge adjacent plateaus that have the same objective
        parts=np.split(ix,np.flatnonzero(np.diff(ix)>1)+1)
        a,b=max(((self.left[z[0]],self.right[z[-1]]) for z in parts),key=lambda z:z[1]-z[0])
        return .5*(a+b),a,b

    def at(self,p):
        i=np.searchsorted(self.right,p,side='right').clip(0,len(self.right)-1)
        return np.array([self.loss[i],self.miss[i],self.inv[i]])

def crossings(C,B,L,a,b):
    """Root isolation on [0,1]. Both signs of the angular cosine are allowed.
    Event sign +1 means b is now ahead of a (a's rank increases).
    No equality intervals or endpoint ties assumed. Constant scores are allowed.
    """
    d=C[a]-C[b]; u=B[a]; v=B[b]; x=L[a]; y=L[b]
    def val(t,i):
        return d[i]-u[i]*np.exp(-x[i]*t)+v[i]*np.exp(-y[i]*t)
    start=d-u+v
    end=d-u*np.exp(-x)+v*np.exp(-y)
    if np.any(start==0) or np.any(end==0):
        raise ValueError('Tied endpoints: handle explicitly or perturb data.')
    # Strict interior extrema: x*u exp(-xt) = y*v exp(-yt).
    ok=(u*v>0)&(x!=y)&(x>0)&(y>0)
    crit=np.full(len(a),np.inf)
    crit[ok]=np.log((x[ok]*u[ok])/(y[ok]*v[ok]))/(x[ok]-y[ok])
    mid=np.flatnonzero((crit>0)&(crit<1))
    # Even when a stationary point exists, opposite endpoint signs imply exactly one crossing.
    one=np.flatnonzero(np.signbit(start)!=np.signbit(end))
    two=mid[(np.signbit(start[mid])==np.signbit(end[mid])) &
            (np.signbit(start[mid])!=np.signbit(val(crit[mid],mid))) &
            (val(crit[mid],mid)!=0)]
    idx=np.concatenate([one,two,two])
    lo=np.zeros(len(idx)); hi=np.ones(len(idx))
    hi[len(one):len(one)+len(two)]=crit[two]
    lo[len(one)+len(two):]=crit[two]
    sign=np.signbit(val(lo,idx))
    for _ in range(50):
        t=(lo+hi)*.5
        keep=(np.signbit(val(t,idx))==sign)
        lo[keep]=t[keep];hi[~keep]=t[~keep]
    return idx,(lo+hi)*.5,np.where(sign,1,-1),len(two)

def sweep(C,B,L,N,prune=True):
    """C,B,L shape [number of anchors, corpus size]. N is the original top-10 in order.
    Use C=+inf to exclude self. All other scores are C - B*exp(-L*p).
    """
    m,n=B.shape
    assert N.shape==(m,10)
    # Pairs only between an original positive and a possible predicted positive.
    s0=C-B; s1=C-B*np.exp(-L)
    if prune:
        lim=np.partition(np.maximum(s0,s1),9,axis=1)[:,9]
        cand=np.minimum(s0,s1)<=lim[:,None]+1e-12*(1+abs(lim[:,None]))
    else:
        cand=np.isfinite(C)
    original=np.full((m,n),10,dtype=np.int32)
    original[np.arange(m)[:,None],N]=np.arange(10)
    cand|=(original<10)
    row,col=np.nonzero(cand)
    # Each original-original pair appears once; original indices here are ordered by true rank.
    a,j=np.nonzero(np.arange(10)[:,None]<original[row,col][None,:])
    r=row[j]
    aa=r*n+N[r,a]; bb=r*n+col[j]
    id1=r*10+a; ov=original[r,col[j]]; inside=ov<10
    id2=r*10+ov
    I,t,sgn,ndouble=crossings(C.ravel(),B.ravel(),L.ravel(),aa,bb)
    ahead=(s0.ravel()[bb]<s0.ravel()[aa])
    ranks=1+np.bincount(id1[ahead],minlength=m*10)+np.bincount(id2[inside&~ahead],minlength=m*10)
    inv0=(inside&ahead).sum()
    # Event stream for both ends, grouped first by document to recover its changing rank.
    mask=inside[I]
    docs=np.r_[id1[I],id2[I[mask]]]
    times=np.r_[t,t[mask]]
    delta=np.r_[sgn,-sgn[mask]]
    sort=np.lexsort((times,docs))
    docs=docs[sort]; times=times[sort];delta=delta[sort]
    cs=np.r_[0,np.cumsum(delta)]
    first=np.searchsorted(docs,docs,'left')
    before=ranks[docs]+cs[:-1]-cs[first]
    after=before+delta
    assert np.all(after>=1)
    # Reconcile coincident events, then take totals after each crossing.
    knots,invmap=np.unique(times,return_inverse=True)
    def missed(k):
        relevant=(docs%10)<k
        change=((after>k).astype(int)-(before>k))*relevant
        initial=(ranks.reshape(m,10)[:,:k]>k).sum()
        return (initial+np.r_[0,np.bincount(invmap,change,minlength=len(knots)).cumsum()])/(k*m)
    I10=(inv0+np.r_[0,np.bincount(np.searchsorted(knots,t[mask]),sgn[mask],minlength=len(knots)).cumsum()])/(45*m)
    M10=missed(10)
    J=.4*(missed(5)+M10)+.2*I10
    return Curves(np.r_[0.,knots],np.r_[knots,1.],J,M10,I10,len(aa),len(t),ndouble)

def direct(C,B,L,N,p):
    y=C-B*np.exp(-L*p)
    z=np.take_along_axis(y,N,axis=1)
    x,w=np.triu_indices(10,1)
    I=(z[:,x]>=z[:,w]).mean()
    def miss(k):
        ix=np.argpartition(y,k-1,axis=1)[:,:k]
        return 1-(ix[:,:,None]==N[:,None,:k]).any(2).mean()
    d=miss(10)
    return np.array([.4*(miss(5)+d)+.2*I,d,I])

def prepare(U,r,P,ids):
    V=U@P.T; s=np.linalg.norm(V,axis=1)
    if np.min(s)<1e-12:raise ValueError('zero projection')
    W=V/s[:,None];t=-np.log(np.minimum(s,1.))
    L=t[ids,None]+t[None,:]
    z=W[ids]@W.T;g=U[ids]@U.T
    C=np.broadcast_to(np.cosh(r),(len(ids),len(U))).copy()
    scale=np.tanh(r[ids,None])*np.sinh(r)
    B=scale*z
    orig=C-scale*g
    i=np.arange(len(ids));orig[i,ids]=C[i,ids]=np.inf
    N=np.argpartition(orig,9,axis=1)[:,:10]
    N=np.take_along_axis(N,np.argsort(np.take_along_axis(orig,N,1),1),1)
    ij=(i[:,None],N)
    return (C,B,L,N),(L[ij],z[ij],g[ij],scale[ij]/orig[ij])

def local_fit(L,z,g,w,tol=1.e-8):
    """Relative cosh-score MSE on local edges, globally bounded by Taylor interval tests."""
    l=L.ravel();u=(w*z).ravel();v=(w*g).ravel()
    s=np.exp(-l)
    d=u*(1-s)
    if d@d<1.e-22:return 0.,0.,0.,0.,0.,0
    # Match total amplitude along the two endpoint score vectors (one monotone moment).
    tau=np.clip((d@(u-v))/(d@d),0,1)
    lo,hi=0.,1.
    for _ in range(52):
        p=.5*(lo+hi)
        if d@(u*(-np.expm1(-l*p))) < tau*(d@d):lo=p
        else:hi=p
    moment=(lo+hi)/2
    def fun(p):return np.mean(((u-v)+u*np.expm1(-l*p))**2)
    # |R''| <= M. Taylor centered at t gives a valid interval lower bound.
    M=np.mean(2*l*l*(2*u*u+abs(u*v)))
    best,p=min((fun(x),x) for x in [0.,1.,moment])
    stack=[(0.,1.)];steps=0
    while stack:
        a,b=stack.pop();t=(a+b)/2;h=(b-a)/2;steps+=1
        y=u*np.exp(-l*t)
        err=(u-v)+u*np.expm1(-l*t)
        f=np.mean(err**2);der=-2*np.mean(l*y*err)
        if f<best:best,p=f,t
        if f-h*abs(der)-.5*M*h*h<best-tol:
            stack.extend([(a,t),(t,b)])
        if steps>100000:raise ArithmeticError("budget")
    return moment,p,fun(moment),best,fun(1.),steps
