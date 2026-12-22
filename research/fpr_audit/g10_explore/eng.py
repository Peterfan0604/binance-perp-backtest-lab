import sys,os; B="C:/Users/peter/Documents/Claude/Projects/Financial Analysis/binanceTradeGUI/backtst"; sys.path.insert(0,B); os.chdir(B)
import numpy as np, pandas as pd, soxl_lab as L, soxl_lab3 as G, soxl_lab4 as M
C1=L.COST["base"]/2; F=G.FUND_DAY
fr=M.frames(); OLD,NEW=fr
VIX=G.rd("^VIX").close
for f in fr: f["vix"]=VIX.reindex(f.index).ffill(); f["sd"]=3*f.rv20/252**.5
def trades_of(f,name):
    if name in("R","C"): key=M.R if name=="R" else M.C; lg=M.legs(f,key)
    elif name=="P1": e,x=G.p1(f); lg=[(1,e,x,10)]
    elif name=="P2": e,x=G.p2(f); lg=[(1,e,x,10**9)]
    elif name=="T200": lg=[(1,f.c>f.sma200,f.c<f.sma200,10**9)]
    else: raise KeyError(name)
    T=[(i,j,s) for s,e,x,mh in lg for i,j in zip(*M.fast(f,e,x,mh,s))]; return sorted(T)
def pnl(f,T,size="fix",tgt=.02,cap=1.0,cost=C1):
    px=f.px.to_numpy(float); sd=f.sd.to_numpy(float); cal=np.r_[0,np.diff(f.index.to_numpy()).astype("timedelta64[D]").astype(int)]; out=np.zeros(len(f)); tr=[]
    for i,j,s in T:
        q=1.0 if size=="fix" else min(cap,tgt/sd[i]) if np.isfinite(sd[i]) else 0
        d=s*np.diff(px[i:j+1])/px[i]*q; d=d-(F*cal[i+1:j+1]*q if s>0 else 0); out[i+1:j+1]+=d; out[i]-=cost*q; out[j]-=cost*q*px[j]/px[i]; tr.append((i,j,s,q,d.sum()-cost*q*(1+px[j]/px[i])))
    return pd.Series(out,index=f.index),pd.DataFrame(tr,columns=["i","j","s","q","net"])
def stat(x,tr=None):
    x=x.to_numpy(); y=len(x)/252; a=x.sum()/y; e=np.cumsum(x); m=(np.maximum.accumulate(np.maximum(e,0))-e).max(); s=x.mean()/x.std()*252**.5 if x.std()>0 else 0
    return dict(ann=a,vol=x.std()*252**.5,sharpe=s,mdd=m,mar=a/m if m>0 else np.nan,**(dict(n=len(tr),pf=L.pf(tr.net)) if tr is not None else {}))
def show(nm,d): print(f"  {nm:30s} 年化 {d['ann']:+6.1%} 波動 {d['vol']:5.1%} Sharpe {d['sharpe']:+.2f} 回撤 {d['mdd']:5.1%} MAR {d['mar']:+.2f}"+(f" n={d['n']} PF={d['pf']:.2f}" if 'n' in d else ""))
