from pathlib import Path
import pandas as pd
import numpy as np

def read(f):return pd.read_csv(f+'.csv')
groups=['varied','fixed','anisotropic','cluster','tree','ca-CSphd','bio-diseasome','phylo-tree','mammal']
labels=['变半径','固定半径','各向异性','聚类','层级','ca-CSphd','bio-diseasome','phylo-tree','mammal']
label=dict(zip(groups,labels))
methods=['Gaussian','Tangent','Orthogonal','PCA','Trace','Split','Dist','Joint','Prox']
cols=['mrd','local10','rec5','rec10','inv10','worst']
dest=Path('tables');dest.mkdir(exist_ok=True)
def table(name,header,rows):
    cols='l'+'r'*(len(header)-1)
    assert all(len(r)==len(header) for r in rows)
    out=[r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+cols+r'@{}}\toprule',
         ' & '.join(header)+r'\\\midrule']
    for row in rows:
        out.append(' & '.join(map(str,row))+r'\\')
    out.append(r'\bottomrule\end{tabular*}')
    (dest/(name+'.tex')).write_text('\n'.join(out)+'\n',encoding='utf8')
def pc(x): return f'{x*100:.2f}'
def pair(r):return f'{r.mrd*100:.2f} / {r.rec10*100:.1f}'
def avg(t):return t.groupby(['name','method']).mean(numeric_only=True)
def rows(t,names,keys):
    a=avg(t)
    return [[label[n]]+[pair(a.loc[n,key]) for key in keys] for n in names]
def metric(t,keys,columns=cols):
    a=t.groupby('method').mean(numeric_only=True)
    return [[key]+[pc(a.loc[key,j]) for j in columns] for key in keys]
small=read('small');main=read('main');sel=read('selection')
db=main.query('side=="db"');new=main.query('side=="new"')
for file in ['small','main','scale','extra']:
    t=read(file)
    t.groupby(['name','n','d','k','c','side','method'])[cols+['fit_s','batched_us']].agg(['mean','std']).to_csv(dest/(file+'_summary.csv'))
for filename,names,keys in [('front',['cluster','fixed','ca-CSphd'],['Gaussian','PCA','Dist','Joint']),
                            ('syn',groups[:5],['Gaussian','PCA','Trace','Dist','Joint']),
                            ('real',groups[5:],['Gaussian','PCA','Trace','Dist','Joint'])]:
    table(filename,['数据']+keys,rows(new,names,keys))
stdcols=['方法','MRD','Local10','R5','R10','逆序率','最大误差']
for name in groups[:2]:
    t=small.query('side=="db" and name==@name')
    table('small'+name,stdcols,metric(t,methods))
table('macro',stdcols,metric(new,methods))
a=avg(new)
b=avg(db)
table('overfit',['Joint','训练 R10','库内 R10','新 R10','训练逆序','新逆序','漏召上界'],[
 [label[n]]+[pc(x) for x in [a.loc[n,'Joint'].fit_rec10,b.loc[n,'Joint'].rec10,a.loc[n,'Joint'].rec10,
 a.loc[n,'Joint'].fit_inv10,a.loc[n,'Joint'].inv10]]+[f"{a.loc[n,'Joint'].bound10:.3f}"] for n in groups])
a=pd.concat([new.query('seed<3'),read('ablation').query('side=="new"')])
names=['varied','fixed','cluster','bio-diseasome']
t=avg(a);keys=['Dist','Local','Set','Joint','Rank','JointO']
table('ablate',['损失版本']+list(map(label.get,names)),[
 [k]+[f'{t.loc[n,k].rec10*100:.1f} / {t.loc[n,k].inv10*100:.1f}' for n in names] for k in keys])
s=pd.concat([sel,sel.query('pickD==1').assign(method='Select-D'),sel.query('pickJ==1').assign(method='Select-J')])
s.groupby(['name','method'])[cols+['J']].agg(['mean','std']).to_csv(dest/'selection_summary.csv')
table('selected',['方法','MRD','Local10','R5','R10','逆序率','J'],metric(s,['Gaussian','Orthogonal','PCA','Trace','Freq','Radial','Dist','Joint','Prox','Select-D','Select-J'],cols[:5]+['J']))
table('pick',['数据','Gaussian','PCA','Joint','Select-D','Select-J'],rows(s,groups,['Gaussian','PCA','Joint','Select-D','Select-J']))
tab=[]
for n in groups:
    t=new.query('name==@n')
    x=t.pivot(index='seed',columns='method',values='rec10')
    dif=x.Joint-x.PCA
    z=t.pivot(index='seed',columns='method',values='mrd')
    tab.append([label[n],pc(dif.mean()),pc(dif.std()),(dif>0).sum(),pc((z.Joint-z.PCA).mean()),pc((z.Joint-z.PCA).std())])
table('paired',['Joint 减 PCA','R10 差','标准差','胜次 / 5','MRD 差','标准差'],tab)
extra=read('extra').query("side=='new'")
scale=read('scale').query("side=='new'")
keys=['Gaussian','Orthogonal','Trace','Split','Joint']
tab=[]
for (n,k,c),x in extra.groupby(['name','k','c']):
    z=x.groupby('method').mean(numeric_only=True)
    tab.append([label[n],str(k),f'{c:g}']+[pc(z.loc[key,'rec10']) for key in keys])
table('ratios',['数据','k','c']+keys,tab)
table('scale',['数据']+keys,rows(scale,['cluster','anisotropic','tree'],keys))
lat=read('latency').query("d==64")
x=new.query('d==64').groupby('method').fit_s.median()
table('runtime',['方法','拟合 ms','单条 μs','批量 μs / 点'],[
 [k,f'{1000*x[k]:.2f}' if k!='Gaussian' else f'{lat.draw_us.mean()/1000:.3f}']+
 [f'{lat[(lat.method==k)&(lat.batch==z)].us_each.iloc[0]:.3f}' for z in [1,1024]] for k in ['Gaussian','Orthogonal','PCA','Joint']])
if Path('fullpool.csv').exists():
    f=read('fullpool')
    a=scale.query('name=="cluster"')
    t=pd.concat([a,f.assign(method='Full')])
    table('pool',['方法','MRD','Local10','R5','R10','逆序率','拟合秒'],[
       [k]+[pc(v) for v in t[t.method==k][cols[:5]].mean()]+[f'{t[t.method==k].fit_s.mean():.3f}'] for k in ['Orthogonal','Split','Joint','Full']])
if Path('confirm.csv').exists():
    a=read('confirm')
    keys=['Gaussian','Orthogonal','PCA','Split','Joint','Full']
    table('confirm',['方法','种子 2','种子 3','种子 4','平均 R10','平均 MRD','平均逆序'],[
        [k]+[pc(x) for x in a[a.method==k].sort_values('seed').rec10]+
        [pc(x) for x in a[a.method==k][['rec10','mrd','inv10']].mean()] for k in keys])
