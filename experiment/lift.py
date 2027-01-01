from order import sample, projection, lift, gram, distance, np, sys
def cross(Y,Z):
    return np.arccosh(np.maximum(1,np.outer(Z[:,0],Y[:,0])-Z[:,1:]@Y[:,1:].T))

def bench(task):
    n,kind,seed,equal=task
    X,Q=sample(kind,seed,n=n)
    if equal:
        for v in [X,Q]:
            v[:,0]=np.cosh(3.)
            v[:,1:]*=np.sinh(3.)/np.linalg.norm(v[:,1:],axis=1,keepdims=True)
    a=cross(X,Q);gi=np.cosh(a)
    i=a.argsort(1)[:,:10]
    out=[]
    def record(method,ds,adj,fr='',op='',normerr='',guarantee=''):
        pred=ds.argsort(1)[:,:10]
        out.append([n,kind,seed,equal,method,np.mean(i[:,0]==pred[:,0]),(i[:,:,None]==pred[:,None,:]).any(2).mean(),np.mean(abs(ds-a)),np.mean(abs(adj-a)),fr,op,normerr,guarantee])
    def rap(v,M):
        s=v[:,1:]@M
        return np.column_stack((v[:,0],s*(np.linalg.norm(v[:,1:],axis=1)/np.linalg.norm(s,axis=1))[:,None]))
    for method,M in [('RAP',np.random.default_rng(500+seed).normal(size=(128,16))),('PCA',np.linalg.svd(X[:,1:]/np.linalg.norm(X[:,1:],axis=1,keepdims=True),full_matrices=False)[2][:16].T)]:
        ds=cross(rap(X,M),rap(Q,M));record(method,ds,ds)
    for name,eps in [('exact15',0.),('random1',.01),('random5',.05)]:
        P,lb,oplb,inc=projection(X,16,seed+500,eps,eps)
        Y,Z,t=lift(X,Q,P)
        ds=cross(Y,Z)
        gh=np.cosh(ds)*t[:,None]
        direct=np.outer(Q[:,0],X[:,0])-(Q[:,1:]@P)@(X[:,1:]@P).T
        assert abs(direct-gh).max()<1e-8
        assert np.array_equal(np.sort(np.argpartition(direct,9,axis=1)[:,:10]),np.sort(ds.argsort(1)[:,:10]))
        T=X[:,1:]/X[:,:1]
        R=T-(T@P)@P.T
        fr=(R*R).sum()/lb;op=np.linalg.eigvalsh(R.T@R)[-1]/oplb
        assert fr<=1+eps+1e-8 and op<=1+eps+1e-8 and abs(fr-1-inc/lb)<1e-8
        normerr=max(abs(np.sum(Y[:,1:]**2,axis=1)+1-Y[:,0]**2).max(),abs(np.sum(Z[:,1:]**2,axis=1)+1-Z[:,0]**2).max())
        # scores lie in [gh - u*v, gh+u*v] by Cauchy-Schwarz
        delta=np.outer(np.sqrt(np.maximum(0,t*t-1)),Y[:,-1])
        assert np.max(abs(gi-gh)-delta)<1e-8
        pred=gh.argsort(1)[:,:10]
        low=gh-delta
        upper=np.take_along_axis(gh+delta,pred,axis=1).max(1)
        np.put_along_axis(low,pred,np.inf,axis=1)
        certified=upper<low.min(1)
        assert np.all(np.sort(pred[certified],axis=1)==np.sort(i[certified],axis=1))
        record(name,ds,np.arccosh(np.maximum(1,gh)),fr,op,normerr,np.mean(certified))
    return out

if __name__=='__main__':
    import multiprocessing as mp
    print('n,kind,seed,equal,method,top1,r10,raw_mae,corrected_mae,frob_ratio,op_ratio,norm_error,margin_cert',flush=True)
    with mp.Pool(5) as pool:
        for rows in pool.imap(bench,[(n,k,s,e) for s in range(180,190) for e in [0,1] for n in [72,1024] for k in ['uniform','clusters6','clusters','clusters12']]):
            for row in rows:print(*row,sep=',',flush=True)
