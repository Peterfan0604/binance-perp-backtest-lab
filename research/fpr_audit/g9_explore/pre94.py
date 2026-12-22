import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab3 as G, soxl_lab4 as M, soxl_lab as L
chips=["INTC","AMD","TXN","AMAT","ADI","KLAC","MU","LRCX","TER"]; P=pd.DataFrame({c:G.rd(c).close for c in chips}); P=P[(P.index>="1980-01-01")&(P.index<="1994-05-03")]
r=P.pct_change(fill_method=None); print("檔數 by 年:",r.notna().sum(axis=1).groupby(r.index.year).median().astype(int).to_dict()); ew=(1+r.clip(-.5,1).mean(axis=1).fillna(0)).cumprod()
x=np.log(ew).diff(); print("日報酬一階自相關 by 期:",{f"{a}-{b}":round(float(x[(x.index.year>=a)&(x.index.year<=b)].autocorr()),3) for a,b in((1980,1984),(1985,1989),(1990,1994))}, "| ^SOX:",{f"{a}-{b}":round(float(np.log(G.rd('^SOX').close).diff().loc[str(a):str(b)].autocorr()),3) for a,b in((1995,1999),(2000,2004),(2005,2009),(2010,2014),(2015,2019),(2020,2023),(2024,2026))})
f=M.more(G.feats(ew,ew,ew,ew,ew*np.nan)); f=G.with_px(f,G.synth3(ew,G.rd("^IRX").close.reindex(ew.index,method="ffill")/100))
for nm,key in (("C",M.C),("R",M.R)):
    b=M.book([f],key); s=M.summary(b); M.show(f"{nm} 1980–1994 等權個股",s); print("      timing null",M.timing_null(f,key,b)); y=b.day.dt.year; print("      by period:",{f"{a}-{z}":(round(L.pf(b.net[(y>=a)&(y<=z)]),2),int(((y>=a)&(y<=z)).sum())) for a,z in((1980,1984),(1985,1989),(1990,1994))})
