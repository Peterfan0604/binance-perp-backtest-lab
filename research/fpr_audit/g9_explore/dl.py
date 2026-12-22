import pandas as pd, numpy as np
COST=.0014; STRESS=.0030; FUND=.00013*3
def load(start="2010-03-11"):
    a=pd.read_csv("yf/SOXL.csv").set_index("day"); x=pd.read_csv("yf/SOXX.csv").set_index("day"); v=pd.read_csv("yf/_VIX.csv").set_index("day")
    q=pd.read_csv("yf/QQQ.csv").set_index("day"); s=pd.read_csv("yf/SPY.csv").set_index("day")
    d=a[["open","high","low","close"]].copy(); d["x"]=x.close; d["xo"]=x.open; d["xh"]=x.high; d["xl"]=x.low; d["vix"]=v.close.reindex(d.index).ffill(); d["q"]=q.close; d["s"]=s.close
    full=pd.DataFrame(dict(x=x.close,h=x.high,l=x.low)); 
    f=pd.DataFrame(index=full.index)
    for n in (5,10,20,50,100,150,200): f[f"sma{n}"]=full.x.rolling(n).mean()
    r=np.log(full.x).diff(); 
    for n in (10,20,60): f[f"rv{n}"]=r.rolling(n).std()*252**.5
    f["rvp"]=f.rv20.rolling(756,min_periods=252).rank(pct=True)
    for n in (10,20,50,100,250): f[f"hh{n}"]=full.x.rolling(n).max(); f[f"ll{n}"]=full.x.rolling(n).min()
    for n in (3,5,10,21,63,126,252): f[f"m{n}"]=full.x/full.x.shift(n)-1
    dl=full.x.diff(); up=dl.clip(lower=0).ewm(alpha=.5,adjust=False).mean(); dn=(-dl.clip(upper=0)).ewm(alpha=.5,adjust=False).mean(); f["rsi2"]=100*up/(up+dn)
    f["ibs"]=(full.x-full.l)/(full.h-full.l).replace(0,np.nan)
    d=d.join(f); return d[d.index>=start]
def sim(px,enter,leave,side,maxhold=10**9,stop=None,dates=None,trail=None,hi=None,lo=None):
    n=len(px); T=[]; i=0
    while i<n-1:
        if not enter[i]: i+=1; continue
        e=px[i]; best=e; j=i+1
        while j<n:
            best=max(best,px[j]) if side>0 else min(best,px[j])
            tr=trail is not None and ((px[j]<best*(1-trail)) if side>0 else (px[j]>best*(1+trail)))
            sl=stop is not None and side*(px[j]/e-1)<=-stop
            if leave[j] or j-i>=maxhold or tr or sl or j==n-1: break
            j+=1
        T.append((i,j,side,side*(px[j]/e-1))); i=j if not enter[j] or True else j
        if j==n-1: break
    t=pd.DataFrame(T,columns=["i","j","side","gross"]); 
    if dates is not None and len(t):
        a=pd.to_datetime(np.asarray(dates)[t.i]); b=pd.to_datetime(np.asarray(dates)[t.j]); t["d0"]=a; t["d1"]=b; t["days"]=(b-a).days
        t["fund"]=np.where(t.side>0,FUND*t.days,0.)
    return t
def pf(x): 
    l=-x[x<0].sum(); return x[x>0].sum()/l if l>0 else np.inf
def rep(nm,t,yrs,show=True):
    if len(t)<5: print(f"{nm:46s} n={len(t)}"); return
    x=(t.gross-t.fund-COST).to_numpy(); xs=(t.gross-t.fund-STRESS).to_numpy(); s=np.sort(x); h=t.d0.dt.year.to_numpy()
    seg=" ".join(f"{a%100}-{b%100}:{pf(x[(h>=a)&(h<=b)]):.1f}({((h>=a)&(h<=b)).sum()})" for a,b in((2010,2014),(2015,2019),(2020,2022),(2023,2026)))
    print(f"{nm:46s} n={len(x):3d} ({len(x)/yrs:.1f}/y) PF={pf(x):5.2f} str={pf(xs):5.2f} win={np.mean(x>0):.0%} mean={x.mean():+.1%} SNR={x.mean()/x.std():+.2f} t={x.mean()/x.std()*len(x)**.5:+.1f} -top2 PF={pf(s[:-2]):.2f} worst={x.min():+.0%} hold={t.days.mean():.0f}d inmkt={t.days.sum()/365.25/yrs:.0%} | {seg}")
