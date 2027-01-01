"""A posteriori objective and parameter bounds, using only the closed formula and moments."""
from closed import formula
from experiments import prepare,dataset,sources
import numpy as np
import pandas as pd

def posterior(L,z,g,w,p):
    u=w*z;v=w*g
    ell=L
    y=u*np.exp(-p*L)
    err=(u-v)+u*np.expm1(-L*p)
    R=np.mean(err**2)
    grad=-2*np.mean(L*y*err)
    hess=2*np.mean(L**2*y*(2*y-v))
    lower=np.sqrt(np.mean((L*u*np.exp(-L))**2))
    rad=2*np.sqrt(R)/lower if lower>0 else 1.
    a=max(0.,p-rad);b=min(1.,p+rad)
    def min_second(a,b):
        # R''(q)=2 mean L^2 (2 y^2 - v y); extremum at y=v/4.
        ya=u*np.exp(-a*ell);yb=u*np.exp(-b*ell)
        closest=np.clip(v/4,np.minimum(ya,yb),np.maximum(ya,yb))
        return 2*np.mean(L**2*closest*(2*closest-v))
    m=min_second(a,b)
    parts=1
    if m<=0:
        # Derivative sign exclusion. Does not alter p or measure any retrieval scores.
        parts=32
        edges=np.linspace(a,b,parts+1)
        keep=[]
        for left,right in zip(edges[:-1],edges[1:]):
            t=.5*(left+right)
            yt=u*np.exp(-t*L)
            derivative=-2*np.mean(L*yt*((u-v)+u*np.expm1(-t*L)))
            largest=abs(u)*np.exp(-left*L)
            lip=2*np.mean(L**2*largest*(2*largest+abs(v)))
            if abs(derivative)<=.5*(right-left)*lip:
                keep.extend([left,right])
        if a==0 and -2*np.mean(L*u*(u-v))>=0:keep.append(0.)
        if b==1 and -2*np.mean(L*u*np.exp(-L)*(u*np.exp(-L)-v))<=0:keep.append(1.)
        if not keep: raise ArithmeticError('stationarity exclusion')
        a=min(keep+[p]);b=max(keep+[p])
        m=min_second(a,b)
    slope=abs(grad)
    if (p==0 and grad>=0) or (p==1 and grad<=0):slope=0.
    width=min(rad,1.,slope/m) if m>0 else min(rad,1.)
    gap=min(R,.5*slope*slope/m) if m>0 else R
    return dict(m=m,parts=parts,grad=grad,hess=hess,risk=R,p_bound=width,gap_bound=gap,radius=rad)

def certify_edges(L,z,g,w):
    p,*_=formula(L,z,g,w)
    r=posterior(L,z,g,w,p)
    p1=np.clip(p-r['grad']/r['hess'],0.,1.) if r['hess']>0 else p
    a=posterior(L,z,g,w,p1)
    if a['risk']>r['risk']:p1=p;a=r
    return dict(p=p,**r,p1=p1,**{'post_'+k:v for k,v in a.items()})

def run(root):
    rows=[]
    tab=pd.read_csv('closed.csv')
    for row in tab.itertuples():
        seed,name=row.seed,row.name
        n,d,k=(0,10,5) if name=='mammal' else ((0,50,12) if name in sources else (1536,64,16))
        U,r,_=dataset(name,n,d,k,seed,root)
        if name in sources:n=int(.75*len(r))
        T=U[:n]*np.tanh(r[:n,None])
        P=np.linalg.eigh(T.T@T)[1][:,::-1][:,:k-1].T
        ids=np.random.default_rng(seed+5090).choice(n,96,replace=False)
        data,loc=prepare(U[:n],r[:n],P,ids)
        a=certify_edges(*loc)
        assert np.isclose(a['p'],row.p)
        for prefix in ['','post_']:
            assert a[prefix+'risk']-row.local_rmse**2<=a[prefix+'gap_bound']+1.e-10,(name,seed,prefix,a,row.local_rmse**2)
            if a[prefix+'m']>0:
                p0=a['p' if not prefix else 'p1']
                # Allow for the 1e-8 gap in the independent interval optimizer.
                assert abs(p0-row.p_local)<=a[prefix+'p_bound']+np.sqrt(2.01e-8/a[prefix+'m'])+1e-8
        rows.append(dict(name=name,seed=seed,**a))
    t=pd.DataFrame(rows);t.to_csv('certificates.csv',index=False)
    print(t.groupby('name')[['m','p_bound','gap_bound','post_p_bound','post_gap_bound']].max().to_string())
    print(t[['m','p_bound','gap_bound','post_p_bound','post_gap_bound']].describe().to_string())
if __name__=='__main__':
    import sys
    run(sys.argv[1] if len(sys.argv)>1 else '../../data')
