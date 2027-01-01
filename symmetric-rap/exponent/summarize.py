"""Summary stats. Tables have one unit per dataset and seed, not per pair."""
import pandas as pd
import numpy as np
a=pd.read_csv('results.csv');b=pd.read_csv('closed.csv');c=pd.read_csv('certificates.csv')
assert len(a)==360 and len(b)==len(c)==45
key=['name','seed']
x=a[a.method=='Local'].merge(b,on=key,suffixes=('_localfit','_closed'))
assert np.max(abs(x.p_localfit-x.p_local))<1e-11
b['method']='Closed'
d=pd.concat([a,b],ignore_index=True)
summary=d.groupby(['name','method'])[['p','rec5','rec10','inv10','mrd','raw_mrd','local10','J']].agg(['mean','std'])
summary.to_csv('by_dataset.csv')
print(d.groupby('method')[['p','rec5','rec10','inv10','J','mrd','raw_mrd','local10']].mean().round(6).to_string())
print(d.groupby(['name','method']).p.mean().unstack()[['Closed','Local','Grid','ExactJ','ExactR']].to_string(float_format=lambda v:f'{v:.6g}'))
for metric in ['J','rec10','inv10']:
 z=a.pivot(index=key,columns='method',values=metric)
 y=z.ExactJ-z.Grid
 print(metric,'J-grid',y.mean(),(y>1e-12).sum(),(y<-1e-12).sum(),(y.abs()<1e-12).sum(),'dataset differences',y.groupby(level=0).mean().round(5).to_dict())
print('max raw p difference',abs(b.p-b.p_local).max(),'mean',abs(b.p-b.p_local).mean())
print('postbounds',c[['p_bound','post_p_bound','gap_bound','post_gap_bound']].max())
print('number of cases using sign exclusions',sum(c.parts>1))
print(a.query("method=='ExactJ'")[['root_seconds','comparisons','events','double_roots']].describe().round(4))
print('test J, R10 by name')
print(d.groupby(['name','method']).rec10.mean().unstack()[['Grid','Closed','ExactJ','ExactR']].round(5))
