import sys
import pandas as pd
if __name__=='__main__':
 t=pd.read_csv(sys.argv[1]+'.csv')
 print(t.groupby(['name','n','method','side'])[['mrd','rec10','inv10','local10']].mean().unstack().round(4).to_string())
