"""Deploy the deterministic two-candidate comparison or a random spectrum sketch."""
from study import np, original, measure, spectrum, project, allocation
from spectral import keep_head, sketch, gaussian_tail


def train(U, r, k, method='TwoJ', seed=0):
    """Use unit directions, strictly positive curvature-normalized radii, full rank."""
    n, d = U.shape
    if not 2 <= k < d or not np.allclose(np.linalg.norm(U,axis=1), 1.) or not np.all(r>0):
        raise ValueError('Check k, unit rows and positive radii')
    lam, V = spectrum(U,r)
    if lam[-1] <= 0:
        raise ValueError('Restrict to the positive spectral support before fitting')
    h = allocation(lam,k,np.inf)[0]
    if method == 'HeadGauss':
        A = np.random.default_rng(seed).normal(size=(k,d))
        return gaussian_tail(V,h,A), h
    if method == 'Unbiased':
        return sketch(lam,V,k,np.inf,np.random.default_rng(seed+60000))[0], 0
    if method != 'TwoJ' or n < 12:
        raise ValueError('Use HeadGauss, Unbiased or TwoJ (at least 12 documents)')
    ids = np.random.default_rng(seed+5090).choice(n,min(n,96),replace=False)
    gold = original(U,r,n,ids)
    A = V[:,:k].T
    def score(t):
        return measure(transform(U,(A,t)),r,n,ids,gold)['J']
    return A, min([0,h],key=score)


def transform(U, model):
    A,h = model
    return keep_head(U,A,h) if h else project(U,A)


if __name__ == '__main__':
    from study import dataset, pd
    ref = pd.read_csv('holdout.csv')
    for name in ['cluster','tree','fixed']:
        U,r,_ = dataset(name,1536,64,16,70,None)
        test = np.arange(1536,len(U))
        gold = original(U,r,1536,test)
        for method in ['TwoJ','Unbiased','HeadGauss']:
            model = train(U[:1536],r[:1536],16,method,70)
            z = measure(transform(U,model),r,1536,test,gold)
            if method != 'HeadGauss':  # Gaussian draw in study was drawn by dataio.
                row = ref[(ref.name==name)&(ref.seed==70)&(ref.method==method)].iloc[0]
                assert abs(z['rec10']-row.rec10) < 1.e-10
            print(name,method,z['rec10'])
