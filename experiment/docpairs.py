from lift import *
import multiprocessing as mp
def test(args):
    n,kind,seed,equal=args
    X,Q=sample(kind,seed,n=n)
    if equal:
        X[:,0]=np.cosh(3.)
        X[:,1:]*=np.sinh(3.)/np.linalg.norm(X[:,1:],axis=1,keepdims=True)
    rng=np.random.default_rng(seed+500)
    P=projection(X,16,seed+500,0,0)[0]
    Y=lift(X,Q,P)[0]
    def norm(M):
        z=X[:,1:]@M
        return np.column_stack([X[:,0],z*(np.linalg.norm(X[:,1:],axis=1)/np.linalg.norm(z,axis=1))[:,None]])
    d=distance(gram(X))
    key=np.triu_indices(n,1)
    def idx(A):
        a=A.copy()
        np.fill_diagonal(a,np.inf)
        return np.argpartition(a,9,axis=1)[:,:10]
    nn=idx(d)
    ans=[]
    for name,Z in [('AHP',Y),('RAP',norm(rng.normal(size=(128,16)))),('PCA',norm(np.linalg.svd(X[:,1:]/np.linalg.norm(X[:,1:],axis=1,keepdims=True),full_matrices=False)[2][:16].T)),('same',norm(P))]:
        dy=distance(gram(Z))
        delta=(dy-d)[key]
        if name=='AHP':assert delta.max()<1e-9
        ae=abs(delta)
        re=ae/d[key]
        r10=(nn[:,:,None]==idx(dy)[:,None,:]).any(2).mean()
        ans.append([n,kind,seed,equal,name,d[key].mean(),dy[key].mean(),ae.mean(),re.mean(),np.quantile(re,.95),r10])
    return ans
if __name__=='__main__':
    import csv
    with mp.Pool(4) as pool,open('docpairs.csv','w') as f:
        w=csv.writer(f)
        for results in pool.imap(test,[(n,k,s,e) for s in range(180,190) for e in [0,1] for n in [72,1024] for k in ['uniform','clusters6','clusters','clusters12']]):
            w.writerows(results);f.flush()
