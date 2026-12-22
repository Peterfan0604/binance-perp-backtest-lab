import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from p1size import *
import soxl_lab2 as L2
RE,PE=np.load(os.path.join(H,"RE.npy")),np.load(os.path.join(H,"PE.npy")); sc=lambda w:w/np.std(net_sim(w)[0][a0:])*.006; base=(sc(RE)+sc(PE))/2; o0,h0=net_sim(base); bx=pd.Series(o0[off:],index=NEW.index); ep=episodes(o0,h0,off,N)
f=NEW; y=G.rd("SOXL"); d=pd.DataFrame(dict(open=y.open,high=y.high,low=y.low,close=y.close)).reindex(f.index); sd=f.sd.shift(1)
def b1(k=1.,look=14,cost=.0020):
    t=L2.b1_daily(d,k,look).set_index("day"); q=np.minimum(1,.02/sd.reindex(t.index)); return ((t.gross-t.fund-cost)*q).dropna()
def on(cost,flt=None):
    r=d.open/d.close.shift(1)-1; q=np.minimum(1,.02/sd); m=pd.Series(True,index=f.index) if flt is None else flt.shift(1).fillna(False).astype(bool); return ((r-cost-2*L.FUND_EST)*q)[m].dropna()
def rep(nm,tr):
    x=tr.reindex(f.index).fillna(0); s=x.mean()/x.std()*252**.5; e=x.cumsum(); m=(np.maximum(e.cummax(),0)-e).max(); print(f"{nm:44s} S{s:+.2f} MAR{x.sum()/(len(x)/252)/m:+.2f} PF{L.pf(tr):.2f} n{len(tr)} 與 R+P1 相關 {x.corr(bx):+.2f}",end=" | ")
    for y_ in (.25,.5,1.0):
        z=x/x.std()*bx.std()*y_; c=bx+z; e=c.cumsum(); m=(np.maximum(e.cummax(),0)-e).max(); v=np.r_[ep,(tr/x.std()*bx.std()*y_).to_numpy()]; print(f"加{y_}倍風險: S{c.mean()/c.std()*252**.5:.2f} MAR{c.sum()/(len(c)/252)/m:.2f} PF{L.pf(v):.2f}",end="; ")
    print()
e=bx.cumsum(); print(f"基準 R+P1 2010–26: S{bx.mean()/bx.std()*252**.5:.2f} MAR{bx.sum()/(len(bx)/252)/(np.maximum(e.cummax(),0)-e).max():.2f} PF{L.pf(ep):.2f} n{len(ep)}")
for c in (.0014,.0020): rep(f"B1 觸帶突破 成本{c:.2%}",b1(cost=c))
rep("B1 帶寬 1.5 成本0.20%",b1(1.5)); rep("B1 只在 VIX>20",b1()[lambda s:f.vix.shift(1).reindex(s.index)>20])
for c in (.0014,.0006): rep(f"隔夜每晚做多 成本{c:.2%}",on(c))
rep("隔夜 只在 SMA200 上 成本0.14%",on(.0014,f.c>f.sma200)); rep("隔夜 SMA200 上 且 z3<0 成本0.14%",on(.0014,(f.c>f.sma200)&(f.z3<0)))
