"""Paired RAP pilot. Run with Python 3 and NumPy. IDs start at zero."""
import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
def save(name,header,rows):
    with (out/name).open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f); w.writerow(header.split()); w.writerows(rows)
def unit(X):
    return X/np.linalg.norm(X,axis=1,keepdims=True)
def distances(r,U):
    # Half-distance identity, verified against ambient Lorentz products.
    h=np.sinh(r)
    sq=np.sinh((r[:,None]-r)/2)**2+np.outer(h,h)*(1-U@U.T)/2
    np.fill_diagonal(sq,0)
    D=2*np.arcsinh(np.sqrt(sq))
    X=h[:,None]*U
    L=np.outer(np.cosh(r),np.cosh(r))-X@X.T
    np.fill_diagonal(L,1)
    assert np.allclose(D,np.arccosh(L),rtol=1e-9,atol=1e-10)
    assert np.all(D[ij]>0)
    return D
def knn(D):
    B=D.copy()
    np.fill_diagonal(B,np.inf)
    order=np.argsort(B,axis=1,kind='stable')
    assert np.all(order[:,-1]==np.arange(n))
    assert np.all(np.diff(np.sort(B,axis=1)[:,:6],axis=1)>0)
    return order[:,:5]
n,d,k=128,32,8
ij=np.triu_indices(n,1)
runs=[]; points=[]; arrays={}
for seed in (0,1,2):
    rng=np.random.Generator(np.random.PCG64(seed))
    U=unit(rng.standard_normal((n,d)))
    R=rng.uniform(.5,3.5,n)
    A=rng.standard_normal((k,d))/np.sqrt(k)
    W=U@A.T
    V=unit(W)
    arrays.update({f's{seed}_U':U,f's{seed}_A':A,f's{seed}_V':V})
    for group,r in [('varied',R),('fixed',np.full(n,R.mean()))]:
        key=f's{seed}_{group}_'
        D=distances(r,U)
        N=knn(D)
        arrays[key+'r']=r
        arrays[key+'D']=D
        for method,rp in [('RAP',r),('Tangent',r*np.linalg.norm(W,axis=1))]:
            if method=='Tangent':
                assert np.allclose(rp[:,None]*V,(r[:,None]*U)@A.T)
            B=distances(rp,V)
            M=knn(B)
            arrays[key+method+'_D']=B
            arrays[key+method+'_r']=rp
            errors=np.abs(B[ij]/D[ij]-1)
            counts=np.array([len(set(a)&set(b)) for a,b in zip(N,M)])
            runs.append([seed,group,method,r.mean(),errors.mean(),counts.sum()/640,counts.sum()])
            for i in range(n):
                points.append([seed,group,method,i,r[i],rp[i],*N[i],*M[i],counts[i]/5])
            if seed==0 and group=='fixed' and method=='RAP':
                # Select the smallest original 5/6 gap that crosses the cutoff.
                cases=[]
                for i in range(n):
                    a,b=np.argsort(D[i])[5:7] # self at index 0
                    if a not in M[i] and b in M[i]:
                        cases.append((D[i,b]-D[i,a],i,a,b))
                gap,i,a,b=min(cases)
                print('failure',gap,i,a,b,N[i],M[i],r[i],counts[i])
                rows=[[i,j,r[j],D[i,j],int((D[i]<D[i,j]).sum()),B[i,j],int((B[i]<B[i,j]).sum())] for j in np.argsort(D[i])[1:]]
                print(rows[4:6])
                save('failure.csv','query candidate radius original_distance original_rank RAP_distance RAP_rank',rows)
save('runs.csv','seed group method mean_radius MRD recall5 retained_of_640',runs)
save('neighbors.csv','seed group method id radius projected_radius orig1 orig2 orig3 orig4 orig5 new1 new2 new3 new4 new5 recall5',points)
np.savez_compressed(out/'pilot_data.npz',**arrays)
summary=[]
for g in ['varied','fixed']:
    for m in ['RAP','Tangent']:
        x=np.array([z[4:6] for z in runs if z[1:3]==[g,m]])
        summary.append([g,m,x[:,0].mean(),x[:,0].std(ddof=1),x[:,1].mean(),x[:,1].std(ddof=1)])
save('summary.csv','group method MRD_mean MRD_sample_sd recall5_mean recall5_sample_sd',summary)
