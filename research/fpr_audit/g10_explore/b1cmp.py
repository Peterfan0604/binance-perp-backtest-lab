import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab5 as Z
f=Z.frames()[1]; w=Z.core(f)[0]; x=pd.Series(Z.account(w,*Z.market(f))[0],index=f.index)
b=pd.read_csv("research_out/soxl_lab/g8_trades.csv"); print("g8 欄位",list(b.columns)); b=b[(b.strat=="B1")&(b.venue=="etf")]; d=pd.to_datetime(b.day); print("B1 筆數",len(b),d.min().date(),d.max().date())
S=lambda v:v.mean()/v.std()*252**.5; rng=np.random.default_rng(0)
for c in (.0020,.0014):
    y=(b.gross-b.fund-c).set_axis(d).groupby(level=0).sum().reindex(x.index).fillna(0); m=x.index<=d.max(); a,e=x[m].to_numpy(),y[m].to_numpy(); n=len(a); s=rng.integers(0,n-60,(3000,n//60+1)); i=(s[:,:,None]+np.arange(60)).reshape(3000,-1)[:,:n]; SS=lambda v:v[i].mean(1)/v[i].std(1)*252**.5
    t=a-a.mean()+.6*a.std()/252**.5; q,q6=SS(a)-SS(e),SS(t)-SS(e); mdd=lambda v:float((np.maximum.accumulate(np.maximum(np.cumsum(v),0))-np.cumsum(v)).max()); k=(x.index[m]>="2024-01-01")
    print(f"來回 {c:.2%}: B1 S{S(e):+.2f} MAR{e.sum()/(n/252)/mdd(e):+.2f} PF{e[e>0].sum()/-e[e<0].sum():.2f}|核心原值 S{S(a):+.2f},差 {q.mean():+.2f} ± {q.std():.2f}(≤0 {np.mean(q<=0):.0%})|核心降到 0.6,差 {q6.mean():+.2f} ± {q6.std():.2f}(≤0 {np.mean(q6<=0):.0%})|2024 起:核心 {S(a[k]):+.2f}、B1 {S(e[k]):+.2f}|兩者日相關 {np.corrcoef(a,e)[0,1]:+.2f}")
