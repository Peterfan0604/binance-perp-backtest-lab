import sys,os,time; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_fetch, soxl_lab as L, soxl_lab3 as G, soxl_lab4 as M, soxl_lab5 as Z
p=None
if False:
    x=soxl_fetch.yahoo("%5EVXO","1d",period1=0,period2=int(time.time())); x.to_csv(p,index=False)
V=pd.read_csv(os.path.join(G.DIR,"fred_VXOCLS.csv"),parse_dates=["day"]).set_index("day").close; print("VXO",V.index[0].date(),V.index[-1].date(),len(V)); print(V.loc["1987-10-12":"1987-10-23"].round(1).to_dict())
C=["INTC","AMD","TXN","AMAT","ADI","KLAC","MU","LRCX","TER"]; D={c:G.rd(c) for c in C}; idx=D["INTC"].index; idx=idx[(idx>="1980-01-01")&(idx<="1995-06-01")]
def ser(col): return pd.DataFrame({c:(D[c][col]/D[c].close.shift(1)-1).reindex(idx) for c in C}).clip(-.6,1).mean(axis=1)
rc,rh,rl=ser("close").fillna(0),ser("high"),ser("low"); c=(1+rc).cumprod(); h,l=np.maximum(c.shift(1)*(1+rh),c).fillna(c),np.minimum(c.shift(1)*(1+rl),c).fillna(c)
def core_on(c,h,l,v,a,b,nm):
    f=Z.indicators(h,l,c,v.reindex(c.index).ffill().fillna(10)); f["px"]=G.synth3(c,G.rd("^IRX").close.reindex(c.index,method="ffill")/100); f=G.cut(f,a,b); w,wa,wb=Z.core(f); r,d=Z.market(f); x,H=Z.account(w,r,d); q=Z.rate(x); print(f"{nm:34s} {a}~{b} S{q['sharpe']:+.2f} 年化{q['ann']:+.1%} 回撤{q['mdd']:.0%}"); return f,w,wa,wb,x,H,r
f,w,wa,wb,x,H,r=core_on(c,h,l,V,"1986-01-02","1990-01-01","9 檔半導體(VXO)"); k=slice("1987-10-12","1987-10-23"); s=pd.DataFrame(dict(A=wa,B=wb,target=w,held=H,SOXL3=r,pnl=x),index=f.index); s["VXO"]=V.reindex(s.index); print(s.loc[k].round(3).to_string())
for t in ("^GSPC","^NDX"):
    y=G.rd(t); f,w,wa,wb,x,H,r=core_on(y.close,y.high,y.low,V,"1986-01-02","1990-01-01",t+"(VXO)"); s=pd.DataFrame(dict(target=w,held=H,r3=r,pnl=x),index=f.index); print(s.loc["1987-10-15":"1987-10-21"].round(3).to_string())
print("— 1990-01 ~ 1995-05(VIX)"); VX=G.rd("^VIX").close
core_on(c,h,l,VX,"1990-01-02","1995-05-31","9 檔半導體")
for t in ("^NDX","^GSPC","^RUT","^DJI"): y=G.rd(t); core_on(y.close,y.high,y.low,VX,"1990-01-02" if t!="^DJI" else "1992-06-01","1995-05-31",t)
