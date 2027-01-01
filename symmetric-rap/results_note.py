from pathlib import Path
import pandas as pd

p=Path('bridge.md')
head=p.read_text(encoding='utf8').split('## 4. 配对结果')[0].rstrip()
out=[head,'','## 4. 配对结果','','所有表格均以百分数表示。除 Recall 外，误差与逆序越低越好。','']
keys=['Gaussian','Orthogonal','PCA','Joint','Full','AHP','Norm','Endpoint','Bridge']
for suffix,title in [('', '初测，种子 30 至 32'),('_holdout','复测，种子 40 至 42')]:
    a=pd.read_csv('paired'+suffix+'.csv')
    b=pd.read_csv('bridge'+suffix+'.csv')
    assert len(a)==162 and len(b)==81
    endpoints=b[b.method!='Bridge'].copy()
    chosen=endpoints.loc[endpoints.groupby(['name','seed']).fit_J.idxmin()].copy()
    chosen['method']='Endpoint'
    t=pd.concat([a,b.query('method!="AHP"'),chosen])
    assert not t.duplicated(['name','seed','method']).any()
    out+=['### '+title,'','| 方法 | Recall@5 | Recall@10 | 前十逆序率 | 第 10 与 11 名换位率 | 原始 MRD | 校正 MRD |','|---|---:|---:|---:|---:|---:|---:|']
    x=t.groupby('method')[['rec5','rec10','inv10','swap10','raw_mrd','mrd']].mean()*100
    for k in keys:out.append('| '+k+' | '+' | '.join(f'{z:.2f}' for z in x.loc[k])+' |')
    out+=['','各组新查询 Recall@10 及库内选出的三个指数','','| 数据 | PCA | Full | AHP | Norm | Bridge | p |','|---|---:|---:|---:|---:|---:|---|']
    y=t.groupby(['name','method']).rec10.mean().unstack()*100
    for n in y.index:
        v=b[(b.method=='Bridge')&(b.name==n)].sort_values('seed').p
        out.append('| '+n+' | '+' | '.join(f'{y.loc[n,k]:.2f}' for k in ['PCA','Full','AHP','Norm','Bridge'])+' | '+', '.join(f'{p:g}' for p in v)+' |')
    out.append('')
if '## 5. ' in p.read_text(encoding='utf8'):out.append('## 5. '+p.read_text(encoding='utf8').split('## 5. ')[1])
p.write_text(chr(10).join(out).rstrip()+chr(10),encoding='utf8')
