"""Prospective confirmation: big cluster, seeds 2,3,4. Run after fullpool.py."""
from fullpool import run
from run import case
import pandas as pd
rows=[]
for seed in (2,3,4):
    full=run(seed)
    rows.append(dict(method='Full',**full))
    for a in case('cluster',20000,128,32,seed,1,'../data','scale'):
        if a['side']=='new':
            rows.append({k:a[k] for k in ['method','seed','fit_s','rec5','rec10','inv10','mrd','local10','worst']})
    pd.DataFrame(rows).to_csv('confirm.csv',index=False)
