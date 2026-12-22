import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab3 as G, soxl_lab5 as Z
ch=pd.DataFrame({c:G.rd(c).close for c in ("INTC","AMD","TXN","AMAT","ADI","KLAC","MU","LRCX","TER")}); ch=ch[(ch.index>="1980-01-01")&(ch.index<="1994-05-03")]; e=(1+ch.pct_change(fill_method=None).clip(-.5,1).mean(axis=1).fillna(0)).cumprod()
g=Z.indicators(e,e,e,e*0+10.); g["px"]=G.synth3(e,G.rd("^IRX").close.reindex(e.index,method="ffill")/100); fr=[g]+Z.frames(); W=[Z.core(f) for f in fr]; mk=[Z.market(f) for f in fr]
wa,wb=np.concatenate([w[1] for w in W]),np.concatenate([w[2] for w in W]); r=np.concatenate([m[0] for m in mk]); d=np.concatenate([m[1] for m in mk]); idx=np.concatenate([f.index.to_numpy() for f in fr]); n=[len(f) for f in fr]; seg=[slice(0,n[0]),slice(n[0]+260,n[0]+n[1]),slice(n[0]+n[1],sum(n))]
va,vb=Z.account(wa,r,d)[0],Z.account(wb,r,d)[0]
def on(v,yrs,minact=0):
    k=int(252*yrs); c=np.r_[0,np.cumsum(v)]; t=np.arange(len(v)); s=c[t+1]-c[np.maximum(t+1-k,0)]; return np.where(t<k,True,s>0) if yrs else np.ones(len(v),bool)
def show(nm,w):
    x,H=Z.account(w,r,d); o=[Z.rate(x[s]) for s in seg]; print(f"{nm:34s} "+" | ".join(f"{l} S{q['sharpe']:+.2f} 年化{q['ann']:+.1%} 回撤{q['mdd']:.0%} MAR{q['mar']:+.2f}" for l,q in zip(("1980–94","1995–2010","2010–26"),o)))
show("不設停用",wa+wb)
for y in (1,2,3,4,5): show(f"各家族看自己近 {y} 年虛擬損益",wa*on(va,y)+wb*on(vb,y))
for y in (2,3): oo=on(va,y); print(f"   近 {y} 年規則:A 開啟比例",[round(float(oo[s].mean()),2) for s in seg],"B",[round(float(on(vb,y)[s].mean()),2) for s in seg])
lr=np.concatenate([np.log(f.c).diff().fillna(0).to_numpy() for f in fr]); s=pd.Series(lr); 
for y in (2,3,5):
    ac=s.rolling(252*y).corr(s.shift(1)).to_numpy(); show(f"A 只在近 {y} 年一階自相關 < 0.10",np.where(np.nan_to_num(ac,nan=1)<.10,wa,0)+wb)
