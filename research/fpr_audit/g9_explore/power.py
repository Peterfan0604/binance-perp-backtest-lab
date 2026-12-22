import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, soxl_lab4 as M, soxl_lab as L
from scipy.optimize import brentq
fr=M.frames(); b=M.book(fr,M.R); v=b.net[b.i>=len(fr[0])].to_numpy(); rng=np.random.default_rng(0)
print("R 2010-26: n",len(v),"PF",round(L.pf(v),2),"每年",round(len(v)/16.78,1))
sh=lambda pf: v+brentq(lambda c:L.pf(v+c)-pf,-.05,.05)
def draws(x,n,reps=6000):
    s=x[rng.integers(0,len(x),(reps,n))]; g=np.clip(s,0,None).sum(1); l=-np.clip(s,None,0).sum(1); return g/np.maximum(l,1e-9)
X={p:sh(p) for p in (1.0,1.5,2.0)}
def power(lo,hi,n):
    a,c=draws(X[lo],n),draws(X[hi],n); return np.mean(c>np.quantile(a,.95)), .5*(np.mean(c>np.sqrt(lo*hi))+np.mean(a<=np.sqrt(lo*hi)))
for lo,hi in ((1.5,2.0),(1.0,2.0)):
    print(f"PF {lo} vs {hi}:"," ".join(f"n{n}({n/10.5:.0f}年): 檢定力 {p:.0%} 猜對率 {a:.0%}" for n in (20,53,84,105,200,300,450,600) for p,a in [power(lo,hi,n)]))
