from study import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

z = pd.read_csv('holdout.csv')
g = pd.read_csv('gaussian.csv')
keys = ['name','seed']
assert len(z) == 45*33 and not z.duplicated(keys+['method']).any()
assert len(g.groupby(keys)) == 45
sel = g[g.h == g.pick].copy()
sel['method'] = 'LocalGauss'
sel['fit_ms'] = sel.select_ms
assert len(sel) == 45
items = ['rec5','rec10','mrd','local10','inv10','J','swap10']
for tag, part in [('Gaussian',g[g.h==0]), ('HeadGauss',g[g.h==g.proxy_h])]:
    a = z[z.method==tag].set_index(keys)
    b = part.set_index(keys)
    assert np.max(abs(a.loc[b.index,items].values-b[items].values)) < 1.e-7
assert (g.groupby(keys).pred.min()-sel.set_index(keys).pred).abs().max() < 1.e-10
best = g.groupby(keys).test_expect.min()
print('new query expected optimum vs chosen',best.mean(),sel.test_expect.mean())
print('test-optimal h hits',np.isclose(best.sort_index(),sel.set_index(keys).test_expect.sort_index(),rtol=1.e-10).sum())
x = pd.concat([z,sel], ignore_index=True)
by = x.groupby(['name','method'])[items+['fit_ms','batch_us']].agg(['mean','std'])
by.to_csv('by_dataset.csv')
macro = x.groupby('method')[items+['fit_ms','batch_us']].mean()
macro.to_csv('macro.csv')
print(macro.loc[['Gaussian','HeadGauss','LocalGauss','Unbiased','BothJ','BothD','TwoJ','PCA','Trace','Full','ExactJ']].round(6).to_string())
names = ['varied','fixed','cluster','tree','anisotropic','mammal','bio-diseasome','ca-CSphd','phylo-tree']
labels = ['Isotropic','Fixed radius','Clusters','Hierarchy','Anisotropic','Mammal','Bio-diseasome','CA-CSphd','Phylo-tree']
colors = ['#265b96','#009588','#b14f23','#5a4285']
methods = ['HeadGauss','Unbiased','TwoJ','BothJ']
fig, axes = plt.subplots(1,2,figsize=(11,5.8),sharey=True)
for p,(ax,metric,title) in enumerate(zip(axes,['mrd','rec10'],['Distance error reduction','Recall@10 gain'])):
    t = x.pivot_table(index='name',columns='method',values=metric).loc[names]
    y = np.arange(len(t))[::-1]
    ax.axvline(0,lw=1,color='#485162')
    for j,(m,c) in enumerate(zip(methods,colors)):
        v = (t[m]-t.Gaussian)*(-100 if not p else 100)
        ax.scatter(v,y+.16*(1.5-j),s=33,color=c,label=m,zorder=3)
    ax.set_yticks(y,labels)
    ax.set_title(title,loc='left',fontweight='bold',fontsize=13,pad=12)
    ax.set_xlabel('Percentage points vs Gaussian RAP',labelpad=9)
    ax.grid(axis='x',color='#d9dfe5',lw=.7)
    ax.axhline(3.5,color='#b1bcc8',ls='--',lw=.8)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=8)
    ax.set_ylim(-.6,len(y)-.4)
fig.subplots_adjust(left=.16, right=.97, bottom=.14, top=.79,wspace=.1)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.52,.93))
fig.suptitle('Spectral corrections on held-out queries  /  5 splits per dataset',x=.035,ha='left',fontsize=15,fontweight='bold',y=.98)
fig.savefig('comparison.png',dpi=160)
