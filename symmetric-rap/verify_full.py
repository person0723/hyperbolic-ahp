from fullpool import run
import pandas as pd
import numpy as np
if __name__=='__main__':
    a=run(2,save_model=True)
    b=pd.read_csv('confirm.csv').query('method=="Full" and seed==2').iloc[0]
    assert max(abs(a[k]-b[k]) for k in ['rec10','mrd','local10','inv10'])<1.e-7
    print('Replication passed')
