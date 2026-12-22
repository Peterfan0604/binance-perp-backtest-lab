import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab3 as G, soxl_lab as L
fs,fr=G.index_frame("^SOX",*G.SEALED),G.etf_frame("SOXX","SOXL",*G.SEEN)
def ex(f):
    f=f.copy(); f["sma50"]=f.c.rolling(50).mean(); f["sl200"]=f.sma200-f.sma200.shift(20); f["dd"]=f.c/f.c.rolling(252,min_periods=100).max()-1; f["m126"]=f.c/f.c.shift(126)-1; f["rv60"]=np.log(f.c).diff().rolling(60).std()*252**.5; return f
def full(t,a,b,etf=None):
    x=G.cut(G.rd(t),"1900",b); v,r=(G.rd(k).close.reindex(x.index).ffill() for k in("^VIX","^IRX")); f=G.feats(x.open,x.high,x.low,x.close,v)
    f=G.with_px(f,G.synth3(f.c,r.fillna(0)/100)) if etf is None else f
    if etf: y=G.rd(etf); f=f.join(y[["close","low","open"]].rename(columns=dict(close="yc",low="yl",open="yo")),how="inner") if False else G.with_px(ex(f).join(y[["close","low","open"]].rename(columns=dict(close="yc",low="yl",open="yo")),how="inner"),0); f["px"],f["px_lo"],f["px_op"]=f.yc,f.yl,f.yo
    else: f=ex(f)
    return G.cut(f,a,b)
A=full("^SOX",*G.SEALED); B=full("SOXX",*G.SEEN,etf="SOXL")
ERA=[("94-99","1994","1999"),("00-03","2000","2003"),("04-07","2004","2007"),("08-10","2008","2010-03-10"),("10-14","2010-03-11","2014"),("15-19","2015","2019"),("20-22","2020","2022"),("23-26","2023","2026")]
def go(nm,rule,mh=10,**k):
    ts=[G.sim(f,*rule(f),maxhold=mh,**k) for f in (A,B)]; t=pd.concat(ts); x=pd.Series(L.net(t,"base"),index=pd.to_datetime(t.day)); 
    out=[]
    for n,a,b in ERA:
        q=x[(x.index>=a)&(x.index<=(b+"-12-31" if len(b)==4 else b))]; out.append(f"{n} {L.pf(q):5.2f}({len(q):3d})" if len(q) else f"{n}   -  (  0)")
    pa,pb=(L.pf(L.net(q,"base")) for q in ts); print(f"{nm:44s} all PF {L.pf(x):.2f} n{len(x):4d} t{x.mean()/x.std()*len(x)**.5:+.1f} snr{x.mean()/x.std():+.2f} | old {pa:.2f} new {pb:.2f} | "+"  ".join(out))
E=lambda f,i=.2,v=20:(f.ibs<i)&(f.vix>v)
X=lambda f:f.rsi2>50
print("P1 split by long-term state")
go("P1",lambda f:(E(f),X(f)))
go("P1 & c>SMA200",lambda f:(E(f)&(f.c>f.sma200),X(f)))
go("P1 & c<SMA200",lambda f:(E(f)&(f.c<=f.sma200),X(f)))
go("P1 & SMA200 rising",lambda f:(E(f)&(f.sl200>0),X(f)))
go("P1 & SMA200 falling",lambda f:(E(f)&(f.sl200<=0),X(f)))
go("P1 & 6m mom>0",lambda f:(E(f)&(f.m126>0),X(f)))
go("P1 & drawdown > -20%",lambda f:(E(f)&(f.dd>-.2),X(f)))
go("P1 & drawdown < -30%",lambda f:(E(f)&(f.dd<-.3),X(f)))
print("no-VIX in uptrend"); 
go("ibs<.2 & c>SMA200 (any VIX)",lambda f:((f.ibs<.2)&(f.c>f.sma200),X(f)))
go("ibs<.2 & c>SMA200 & VIX<20",lambda f:((f.ibs<.2)&(f.c>f.sma200)&(f.vix<=20),X(f)))
go("rsi2<10 & c>SMA200",lambda f:((f.rsi2<10)&(f.c>f.sma200),X(f)))
go("rsi2<10 & c>SMA200 & vix>20",lambda f:((f.rsi2<10)&(f.c>f.sma200)&(f.vix>20),X(f)))
print("P2 family, both eras")
for s in (100,150,200,250):
    for q in (.30,.35,.40,.50):
        go(f"c>SMA{s} & rv20<{q}; exit c<SMA or rv>{q+.05:.2f}",lambda f,s=s,q=q:((f.c>f.c.rolling(s).mean() if s!=200 else f.c>f.sma200)&(f.rv20<q),(f.c<(f.c.rolling(s).mean() if s!=200 else f.sma200))|(f.rv20>q+.05)),mh=10**9)
go("c>SMA200 only",lambda f:(f.c>f.sma200,f.c<f.sma200),mh=10**9)
