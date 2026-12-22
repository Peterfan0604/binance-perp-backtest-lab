import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab5 as Z
rng=np.random.default_rng(0); v=[]; m=[]
for _ in range(400):
    a=Z.autocorr(pd.Series(np.exp(np.cumsum(rng.normal(0,.02,1300))))); v.append(a.iloc[-1]); m.append(a.max())
v,m=np.array(v),np.array(m); print("純雜訊:單日看 平均 %.4f 標準差 %.4f(理論 0.0364)≥0.10 的比例 %.2f%%;連看 2 年曾經碰到 ≥0.10 的比例 %.1f%%"%(v.mean(),v.std(),100*(v>=.1).mean(),100*(m>=.1).mean()))
