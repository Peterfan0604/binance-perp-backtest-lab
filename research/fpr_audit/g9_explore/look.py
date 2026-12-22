import sys,os; sys.path.insert(0,os.getcwd()); sys.path.insert(0,os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp"))
import numpy as np, pandas as pd
from scan import *
FR=frames(); 
def mk(f): return dict(px=f.px.to_numpy(float),day=f.index.to_numpy().astype("datetime64[D]").astype(int))
b=lambda s:s.fillna(False).to_numpy(bool)
def ev(nm,ent,ex,side,mh=10,show=False,lag=0):
    out=[];T=[]
    for f in FR:
        P=mk(f); n=len(f); e=b(ent(f)); xx=b(ex(f)) if ex else np.zeros(n,bool)
        if lag: e=np.r_[[False]*lag,e[:-lag]]; xx=np.r_[[False]*lag,xx[:-lag]]
        nx=nxt(xx,True); I,v=trades(P,e,nx,mh,side); J=np.minimum(np.minimum(nx[I],I+mh),n-1); lo=f.px.to_numpy()
        y=f.index.year.to_numpy()[I]; out.append((y,v)); T.append(pd.DataFrame(dict(d0=f.index[I],d1=f.index[J],net=v,vix=f.vix.to_numpy()[I])))
    y=np.r_[out[0][0],out[1][0]]; v=np.r_[out[0][1],out[1][1]]; t=pd.concat(T,ignore_index=True)
    er="  ".join(f"{a}-{z}:{pf(v[(y>=a)&(y<=z)]):.1f}({((y>=a)&(y<=z)).sum()})" for a,z in((1994,1999),(2000,2003),(2004,2007),(2008,2010),(2011,2014),(2015,2019),(2020,2022),(2023,2026)))
    s=np.sort(v); print(f"{nm:46s} old {pf(out[0][1]):.2f}({len(out[0][1])}) new {pf(out[1][1]):.2f}({len(out[1][1])}) all {pf(v):.2f} t{v.mean()/v.std()*len(v)**.5:+.1f} snr{v.mean()/v.std():+.2f} mean{v.mean():+.1%} win{(v>0).mean():.0%} worst{v.min():+.0%} trim5% {pf(s[:-max(1,int(np.ceil(.05*len(s))))]):.2f} | {er}")
    if show: print(t[t.d0>="2022"].round(3).to_string())
    return t
if __name__=="__main__":
    print("SHORT: sharp rally inside a downtrend"); z=lambda f,n:np.log(f.c).diff().rolling(n).sum()/(f.rv20/252**.5*n**.5)
    dn=lambda f:f.c<f.sma200; X5=lambda f:f.c<f.sma5
    for k in (.75,1.,1.25,1.5,1.75): ev(f"z3>{k} & <SMA200; exit <SMA5",lambda f:(z(f,3)>k)&dn(f),X5,-1)
    for n in (2,4,5,7,10): ev(f"z{n}>1.25 & <SMA200; exit <SMA5",lambda f:(z(f,n)>1.25)&dn(f),X5,-1)
    for nm,x in (("rsi2<50",lambda f:f.rsi2<50),("rsi2<30",lambda f:f.rsi2<30),("<SMA10",lambda f:f.c<f.sma10),("first down",lambda f:f.r1<0)): ev(f"z3>1.25 & <SMA200; exit {nm}",lambda f:(z(f,3)>1.25)&dn(f),x,-1)
    for h in (1,3,5,10): ev(f"z3>1.25 & <SMA200; hold {h}",lambda f:(z(f,3)>1.25)&dn(f),None,-1,mh=h)
    for nm,r in (("<SMA100",lambda f:f.c<f.c.rolling(100).mean()),("<SMA150",lambda f:f.c<f.c.rolling(150).mean()),("<SMA250",lambda f:f.c<f.c.rolling(250).mean()),("dd<-20%",lambda f:f.dd<-.2),("dd<-30%",lambda f:f.dd<-.3),("any trend",lambda f:f.c>0),(">SMA200",lambda f:f.c>f.sma200)): ev(f"z3>1.25 & {nm}; exit <SMA5",lambda f:(z(f,3)>1.25)&r(f),X5,-1)
    ev("z3>1.25 & <SMA200; one day late",lambda f:(z(f,3)>1.25)&dn(f),X5,-1,lag=1)
    ev("z3>1.25 & <SMA200; exit <SMA5",lambda f:(z(f,3)>1.25)&dn(f),X5,-1,show=True)
