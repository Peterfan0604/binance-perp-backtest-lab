import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, soxl_lab as L, soxl_lab4 as M, soxl_lab5 as Z
fr=Z.frames(); fr[0]=fr[0][fr[0].index>="1995-06-01"]
for nm,f in zip(("1995-2010","2010-2026"),fr):
    r,d=Z.market(f); w=np.zeros(len(f))
    for s,e,x,mh in M.legs(f,M.R):
        for i,j in zip(*M.fast(f,e,x,mh,s)): w[i:j]+=s
    x,H=Z.account(.25*w,r,d,band=.9); q=Z.rate(x,H); ep=Z.episodes(x,H); e=np.cumsum(ep); c=(np.maximum.accumulate(np.maximum(e,0))-e).max(); print(f"規則 R 25% 名目 {nm}: 年化 {q['ann']:+.1%} 逐日回撤 {q['mdd']:.1%}(只看平倉 {c:.1%},含盤中 {Z.intraday_mdd(f,x,H):.1%}) S{q['sharpe']:+.2f} MAR{q['mar']:+.2f} PF{q['pf']:.2f} 筆數 {q['n']}")
