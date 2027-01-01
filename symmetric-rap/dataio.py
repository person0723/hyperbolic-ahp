from pathlib import Path
import numpy as np
from hashlib import sha256
from urllib.request import urlopen

sources={
 'mammal':('poincare_vectors.bin','321b94059b78892c37b8219a7477aa871417d22024155a53ca25a528aec42474'),
 'bio-diseasome':('bio-diseasome.npy','e900efc26b208e81364317dd0da24d0ca1f9dc46ff64929cedca87c66acd1ee1'),
 'ca-CSphd':('ca-CSphd.npy','09fdff256a198a8d0096ef4e1c6377be2d3ddc06200df7fd2c2939db453828d9'),
 'phylo-tree':('phylo-tree.npy','b4ab2584d288f5c69f436607ba5baa1925322ee0425e9757f4abc44b356837e5')}
def real(name,root):
    file,digest=sources[name]
    path=Path(root)/file
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        url=('piskvorky/gensim/develop/gensim/test/test_data/'+file if name=='mammal'
             else 'HazyResearch/HoroPCA/main/data/embeddings/'+name+'_50_poincare.npy')
        b=urlopen('https://raw.githubusercontent.com/'+url,timeout=45).read()
        if sha256(b).hexdigest()!=digest: raise ValueError('Remote data changed: '+name)
        path.write_bytes(b)
    assert sha256(path.read_bytes()).hexdigest()==digest
    if name!='mammal':
        x=np.load(path,allow_pickle=False)
    else:
        with path.open('rb') as f:
            n,d=map(int,f.readline().split()); x=np.empty((n,d))
            for i in range(n):
                while (c:=f.read(1))!=b' ':
                    if not c: raise EOFError
                x[i]=np.frombuffer(f.read(4*d),'<f4')
    t=np.linalg.norm(x,axis=1)
    assert t.min()>0 and t.max()<1
    return x/t[:,None],2*np.arctanh(t)

def unit(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True)
def dataset(name,n,d,k,seed,root):
    g=np.random.default_rng(seed)
    if name in sources:
        u,r=real(name,root)
        p=g.permutation(len(r))
        return u[p],r[p],g.normal(size=(k,d))/np.sqrt(k)
    m=n+min(384,max(128,n//3))
    if name in ('varied','fixed'):
        u=unit(g.normal(size=(n,d)));r=g.uniform(.5,3.5,n)
        a=g.normal(size=(k,d))/np.sqrt(k)
        u=np.vstack([u,unit(g.normal(size=(m-n,d)))])
        r=np.r_[r,g.uniform(.5,3.5,m-n)]
        if name=='fixed':r[:]=r[:n].mean()
        return u,r,a
    if name=='anisotropic':
        u=unit(g.normal(size=(m,d))*np.exp(np.linspace(0,-4,d)))@np.linalg.qr(g.normal(size=(d,d)))[0]
        r=g.uniform(.5,3.5,m)
    elif name=='cluster':
        centers=unit(g.normal(size=(8,d)))
        z=g.integers(8,size=m)
        u=unit(centers[z]+.48*g.normal(size=(m,d))/np.sqrt(d))
        r=np.maximum(.3,np.linspace(1.3,4.1,8)[z]+.32*g.normal(size=m))
    elif name=='tree':
        # 4-ary paths with shared prefixes and random depth
        p=g.integers(0,4,(m,4)); depth=g.integers(1,5,m)
        u=np.zeros((m,d)); j=np.zeros(m,int)
        for t in range(4):
            j=4*j+p[:,t]
            u+=(depth>t)[:,None]*.67**t*unit(g.normal(size=(4**(t+1),d)))[j]
        u=unit(u+.14*unit(g.normal(size=(m,d))))
        r=.9*depth+g.uniform(.1,.45,m)
    else: raise ValueError(name)
    return u,r,g.normal(size=(k,d))/np.sqrt(k)
