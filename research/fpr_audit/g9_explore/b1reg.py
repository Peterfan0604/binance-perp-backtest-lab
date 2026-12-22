import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab as L, soxl_lab3 as G
t=pd.read_csv("research_out/soxl_lab/g8_trades.csv"); b=t[(t.strat=="B1")].copy(); b["day"]=pd.to_datetime(b.day)
f=G.etf_frame("SOXX","SOXL","2010-03-11","2026-12-21"); f["dd"]=f.c/f.c.rolling(252,min_periods=60).max()-1
prev=f[["vix","rv20","dd"]].shift(1); prev["up"]=(f.c>f.sma200).shift(1)
sig=(f.yc/f.yo-1).abs().rolling(14).mean().shift(1); prev["sig"]=sig
j=b.join(prev,on="day"); j["net"]=j.gross-j.fund-.0020
def s(q): x=q.net.to_numpy(); return f"PF {L.pf(x):.2f} n{len(x)} mean {x.mean():+.2%} snr {x.mean()/x.std():+.3f} t{x.mean()/x.std()*len(x)**.5:+.1f}"
for v in ("etf","perp"):
    q=j[j.venue==v]; print("==",v,"cost 0.20%",s(q))
    if v=="etf":
        for c,bins in (("vix",(0,15,20,25,30,99)),("rv20",(0,.2,.3,.4,.5,.7,2)),("dd",(-1,-.4,-.3,-.2,-.1,.01)),("sig",(0,.015,.025,.035,.05,.2))):
            print(c," | ".join(f"({a},{z}] {s(q[(q[c]>a)&(q[c]<=z)])}" for a,z in zip(bins[:-1],bins[1:]) if ((q[c]>a)&(q[c]<=z)).sum()>10))
        print("rv20>.5 & dd<-.2:",s(q[(q.rv20>.5)&(q.dd<-.2)])); print("below SMA200:",s(q[q.up==False]),"| above:",s(q[q.up==True]))
