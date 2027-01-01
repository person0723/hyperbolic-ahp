import csv, numpy as np
a=list(csv.reader(open('docpairs.csv')))
for n in ['72','1024']:
 for e in '01':
    print(n,e)
    for m in ('AHP','RAP','PCA','same'):
        for kind in (['all','uniform','clusters6','clusters','clusters12'] if m in ('AHP','RAP') and n=='1024' and e=='0' else ['all']):
            z=np.array([r[5:] for r in a if r[0]==n and r[3]==e and r[4]==m and (kind=='all' or r[1]==kind)],float)
            print(m,kind,len(z),np.round(z.mean(0),5))
