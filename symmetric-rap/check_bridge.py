"""Freeze the bridge protocol and repeat with three fresh seeds."""
import paired,bridge
import pandas as pd
from dataio import sources

if __name__=='__main__':
    bridge.run(40,'bridge_holdout.csv')
    rows=[]
    for name in ['varied','fixed','cluster','tree','anisotropic',*sources]:
        for seed in range(40,43):
            rows.extend(paired.experiment(name,seed))
        print('paired',name,flush=True)
    ref=pd.DataFrame(rows)
    ref.to_csv('paired_holdout.csv',index=False)
    br=pd.read_csv('bridge_holdout.csv')
    a=br.query("method=='AHP'").set_index(['name','seed']).sort_index()
    b=ref.query("method=='AHP'").set_index(['name','seed']).sort_index()
    assert (a.rec10-b.rec10).abs().max()<1e-9
    print(pd.concat([ref,br.query("method!='AHP'")]).groupby('method')[['rec5','rec10','inv10','mrd','raw_mrd']].mean())
