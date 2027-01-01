"""Subsequent splits for checking the near-parallel numerical fix and a second k."""
from gaussian import *


def confirm(root):
    rows = []
    for name in ['phylo-tree','ca-CSphd','tree','cluster','anisotropic']:
        for seed in range(85,88):
            rows.extend(trial_gauss(name,seed,root,n=1024,d=64,k=8))
    z = pd.DataFrame(rows)
    z.to_csv('confirm.csv',index=False)
    for w in [z[z.h==0],z[z.h==z.pick]]:
        print(w.groupby('name')[['h','test_expect','mrd','local10','rec10']].mean().to_string())
    for m in [2,3,4,5,8,10,16]:
        gaps = [1.e-2,1.e-6,1.e-12]
        print('m, relative MSE at three gaps, limit:',m,
              [scalar_risk(t,m)/t**2 for t in gaps],(4*m-1)/((m-2)*(m-4)) if m>4 else 'inf')


if __name__ == '__main__':
    confirm(sys.argv[1] if len(sys.argv)>1 else '../../data')
