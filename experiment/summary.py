import csv,numpy as np
rows=list(csv.DictReader(open("order.csv")))
metrics=list(rows[0])[4:]
with open("summary.csv","w") as file:
 w=csv.writer(file)
 w.writerow(['equal','kind','method']+metrics)
 for kind in ['all','uniform','clusters6','clusters','clusters12']:
  for e in '01':
   for m in ['RAP','PCA','sameP_norm','AHP','random1','random5','dot16']:
    data=[r for r in rows if r['equal']==e and r['method']==m and (kind=='all' or r['kind']==kind)]
    assert len(data)==(40 if kind=='all' else 10)
    z=np.array([[float(r[i]) for i in metrics] for r in data]).mean(0)
    w.writerow([e,kind,m]+list(z))
    if kind=='all' or m in ['RAP','AHP']: print(kind,e,m,' '.join(f'{a*(1 if i==5 else 100):.3f}' for i,a in enumerate(z)))
from scipy.stats import t
with open("seed_intervals.csv","w") as f:
 w=csv.writer(f)
 w.writerow(['equal','method','metric','mean','lower','upper'])
 for e in '01':
  def byseed(m):
   return np.array([np.array([[float(r[i]) for i in metrics] for r in rows if r['equal']==e and r['method']==m and int(r['seed'])==s]).mean(0) for s in range(180,190)])
  z=byseed('AHP')
  for m in ['AHP','RAP','sameP_norm','random1','random5','dot16']:
   obs=z if m=='AHP' else z-byseed(m)
   for label,x in zip(metrics,obs.T):
    mu=x.mean()
    h=t.ppf(.975,9)*x.std(ddof=1)/np.sqrt(len(x))
    w.writerow([e,'AHP' if m=='AHP' else 'AHP minus '+m,label,mu,mu-h,mu+h])
