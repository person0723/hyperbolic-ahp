import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
t=pd.read_csv('main.csv').query("side=='new'")
fig,axes=plt.subplots(1,2,figsize=(7.0,2.48),layout='constrained')
colors=['#56697c','#827fa0','#00766c','#3188ae','#bf5315','#9b3c60']
for ax,name,title in zip(axes,['cluster','fixed'],['Clustered directions','Fixed radius']):
    z=t[t.name==name].groupby('method').mean(numeric_only=True)*100
    for j,key in enumerate(['Gaussian','Orthogonal','PCA','Trace','Joint','Dist']):
        a=z.loc[key]
        ax.scatter(a.mrd,a.rec10,s=31,color=colors[j],marker='o' if key!='Trace' else 'x',zorder=3)
        offset=[(-43,-4),(-34,5),(5,0),(-1,6),(5,-3),(-4,6)] if name=='cluster' else [(-45,-3),(4,0),(7,0),(0,-13),(-22,-11),(6,3)]
        ax.annotate(key,(a.mrd,a.rec10),xytext=offset[j],textcoords='offset points',fontsize=8,color=colors[j],weight='bold')
    ax.set_title(title,loc='left',fontsize=10,color='#142d43',fontweight='bold')
    ax.set_xlabel('MRD (%)',fontsize=8)
    ax.set_ylabel('Recall@10 (%)',fontsize=8)
    ax.set_xlim((1.5,5.5) if name=='cluster' else (4.6,5.94))
    ax.set_ylim((26,69) if name=='cluster' else (10,20))
    ax.grid(axis='y',color='#dfe6ef',lw=.6);ax.spines[['right','top']].set_visible(False)
    ax.tick_params(labelsize=8);ax.spines[['bottom','left']].set_color('#aabac8')
fig.savefig('tables/tradeoff.pdf')
