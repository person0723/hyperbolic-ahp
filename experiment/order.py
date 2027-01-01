import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
import sys

def gram(X):
    return np.outer(X[:,0],X[:,0])-X[:,1:]@X[:,1:].T

def distance(G):
    D=np.arccosh(np.maximum(G,1))
    np.fill_diagonal(D,0)
    return D

def sample(kind,seed,n=72,d=128):
    rng=np.random.default_rng(seed)
    def unit(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
    u=unit(rng.normal(size=(n,d)))
    test=216
    if kind.startswith("clusters"):
        count=int(kind[8:] or 9)
        c=unit(rng.normal(size=(count,d)))
        u=unit(c[np.arange(n)%count]+.45*u)
    r=rng.uniform(2,4,n)
    q=unit(rng.normal(size=(test,d)))
    if kind.startswith('clusters'): q=unit(c[np.arange(test)%count]+.45*q)
    r=np.r_[r,rng.uniform(2,4,test)]
    X=np.column_stack((np.cosh(r),np.sinh(r[:,None])*np.vstack((u,q))))
    return X[:n],X[n:]

def projection(X,k=16,seed=0,eps=.01,op_eps=.01):
    # Squared Frobenius and squared operator excess budgets
    n=X.shape[1]-1
    h=k-1
    assert 0<h and 2*h<=n and eps>=0 and op_eps>=0
    T=X[:,1:]/X[:,:1]
    lam,V=np.linalg.eigh(T.T@T)
    lam=np.maximum(0,lam[::-1]);V=V[:,::-1]
    rng=np.random.default_rng(seed)
    # Rotation pairs. Use distinct directions in the omitted subspace.
    j=rng.choice(np.arange(h,n),size=h,replace=False)
    diff=lam[:h]-lam[j]
    L=lam[h:].sum()
    budget=eps*L*rng.dirichlet(np.ones(h)*2)
    upper=np.maximum(0,(1+op_eps)*lam[h]-lam[j])
    s2=np.minimum(1,np.minimum(budget,upper)/np.maximum(diff,1e-30))
    s=np.sqrt(s2)*rng.choice([-1.,1.],size=h)
    P=V[:,:h]*np.sqrt(1-s2)+V[:,j]*s
    assert abs(P.T@P-np.eye(h)).max()<1e-8
    return P,L,lam[h],diff@s2

def lift(X,Q,P):
    a=X[:,1:]@P; u=Q[:,1:]@P
    r2=np.maximum(0,(X[:,1:]**2).sum(1)-(a*a).sum(1))
    Y=np.column_stack((X[:,0],a,np.sqrt(r2)))
    scale=np.sqrt(1+np.maximum(0,(Q[:,1:]**2).sum(1)-(u*u).sum(1)))
    Z=np.column_stack((Q[:,0],u,np.zeros(len(Q))))/scale[:,None]
    return Y,Z,scale

from scipy.stats._stats import _kendall_dis
import csv
def scores(X,Q):
    return Q[:,:1]@X[:,:1].T-Q[:,1:]@X[:,1:].T

def compare(task):
    kind,seed,equal=task
    n=1024
    X,Q=sample(kind,seed,n=n)
    if equal:
        for v in [X,Q]:
            v[:,0]=np.cosh(3.)
            v[:,1:]*=np.sinh(3.)/np.linalg.norm(v[:,1:],axis=1,keepdims=True)
    g=scores(X,Q)
    true=np.argsort(g,axis=1)
    gs=np.take_along_axis(g,true,axis=1)
    assert np.min(np.diff(gs,axis=1))>0
    delta=np.arccosh(gs[:,10])-np.arccosh(gs[:,9])
    ii=np.arange(len(Q))
    a,b=np.triu_indices(10,1)
    arr=np.arange(n,dtype=np.intp)
    out=[]
    def record(name,h):
        ix=h.argsort(axis=1)
        assert np.min(np.diff(np.take_along_axis(h,ix,axis=1),axis=1))>0
        rank=np.empty_like(ix)
        np.put_along_axis(rank,ix,arr[None,:],axis=1)
        r=np.take_along_axis(rank,true,axis=1)
        # No tied scores. add 1 since the Fenwick tree implementation uses indices 1...n.
        inv=np.array([_kendall_dis(arr,ri) for ri in np.ascontiguousarray(r+1)])
        assert inv[0]==np.sum(np.triu(r[0,:,None]>r[0,None,:],1))
        inside=(r[:,a]<r[:,b]).mean(1)
        wrong=r[:,:10].sum(1)-45
        correct=(r[:,:10]<10).sum(1)
        assert np.all((correct==10)==(wrong==0))
        # Verify equivalence to the score-perturbation criterion on the two boundary documents.
        j,l=true[:,9],true[:,10]
        err=h-g
        boundary=r[:,9]<r[:,10]
        assert np.array_equal(boundary,err[ii,j]-err[ii,l]<gs[:,10]-gs[:,9])
        out.append([kind,seed,equal,name,1-inv.mean()/(n*(n-1)/2),inside.mean(),(r[:,0]<r[:,1]).mean(),boundary.mean(),1-wrong.mean()/(10*(n-10)),wrong.mean(),correct.mean()/10,(r[:,0]==0).mean(),(wrong==0).mean(),(r[:,:10]==arr[:10]).all(1).mean(),(r[:,:10].max(1)<r[:,10:20].min(1)).mean(),(r[:,:10,None]<r[:,None,10:20]).mean(),*[x.mean() for x in np.split(boundary[np.argsort(delta)],4)],*[(r[:,9]<r[:,i-1]).mean() for i in (12,15,20,30,50,100)]])
    def norm(A,P):
        u=A[:,1:]@P
        return np.column_stack((A[:,0],u*(np.linalg.norm(A[:,1:],axis=1)/np.linalg.norm(u,axis=1))[:,None]))
    R=np.random.default_rng(500+seed).normal(size=(128,16))
    V=np.linalg.svd(X[:,1:]/np.linalg.norm(X[:,1:],axis=1,keepdims=True),full_matrices=False)[2][:16].T
    P=projection(X,16,seed+500,0.,0.)[0]
    for name,M in [('RAP',R),('PCA',V),('sameP_norm',P)]:
        record(name,scores(norm(X,M),norm(Q,M)))
    Y,Z,c=lift(X,Q,P)
    record('AHP',scores(Y,Z)*c[:,None])
    for name,eps in [('random1',.01),('random5',.05)]:
        Pr=projection(X,16,seed+500,eps,eps)[0]
        Y,Z,c=lift(X,Q,Pr)
        record(name,scores(Y,Z)*c[:,None])
    record('dot16',Q[:,:1]@X[:,:1].T-(Q[:,1:]@V)@(X[:,1:]@V).T)
    return out
if __name__=='__main__':
    import multiprocessing as mp
    with mp.Pool(4) as pool:
        w=csv.writer(sys.stdout)
        w.writerow('kind seed equal method all_pairs within10 first_vs_second tenth_vs_eleventh cross_all cross_inversions recall10 top1 set10 exact_order10 all_top10_before_next10 cross_next10 gap_q1 gap_q2 gap_q3 gap_q4 tenth_vs_12 tenth_vs_15 tenth_vs_20 tenth_vs_30 tenth_vs_50 tenth_vs_100'.split())
        for rows in pool.imap(compare,[(k,s,e) for s in range(180,190) for e in (0,1) for k in ['uniform','clusters6','clusters','clusters12']]):
            w.writerows(rows); sys.stdout.flush()
