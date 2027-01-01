"""Conditional draws on one difficult fixed split. Only the test evaluation uses new queries."""
from gaussian import *


def repeat(root, count=4096):
    U, r, _ = dataset('phylo-tree',0,50,12,72,root)
    n = int(.75*len(U))
    ids = np.random.default_rng(72+5090).choice(n,96,replace=False)
    lam, V = spectrum(U[:n],r[:n])
    tr = original(U[:n],r[:n],n,ids)
    h = np.argmin(risk(U[:n],r[:n],V,12,*edges(ids,tr[1])))
    rng = np.random.default_rng(81000)
    test = np.arange(n,len(U))
    te = original(U,r,n,test)
    i, j = edges(test,te[1])
    theory = risk(U,r,V,12,i,j)[h]
    b = np.tanh(r[i])*np.tanh(r[j])
    g = np.sum(U[i]*U[j],axis=1)
    w = b/(1-b*g)
    result = []
    for t in range(count):
        Y = keep_head(U,gaussian_tail(V,h,rng.normal(size=(12,50))),h)
        result.append(np.mean((w*(np.sum(Y[i]*Y[j],axis=1)-g))**2))
    a = np.array(result)
    print('h, predicted, mean, SE, quantiles',h,theory,a.mean(),a.std(ddof=1)/np.sqrt(count),
          np.quantile(a,[.5,.9,.99,.999,1.]))
    pd.DataFrame(dict(draw=range(count),local_score_mse=a)).to_csv('repeat.csv',index=False)


if __name__ == '__main__':
    repeat(sys.argv[1] if len(sys.argv)>1 else '../../data')
