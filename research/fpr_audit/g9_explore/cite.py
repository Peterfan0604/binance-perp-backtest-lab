import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab3 as G, soxl_lab4 as M, soxl_lab as L, qr_data
fr=M.frames(); n0=len(fr[0]); P=lambda v:round(float(L.pf(np.asarray(v))),2)
print("公開指標換一個(SMA200、SMA5 出場)PF 1994-2010 / 2010-2026:",{o:(P(b.net[b.i<n0]),P(b.net[b.i>=n0]),int((b.i>=n0).sum())) for o in M.OSC for b in [M.book(fr,(o,"200","sma5"))]})
for mh in (10,10**6):
    r=[M.pnl(f,[(s,e,x,mh) for s,e,x,_ in M.legs(f,M.C)]) for f in fr]; print("C 持有上限",mh,[P(v) for v in r],[len(v) for v in r])
y=G.rd("SOXL"); g=M.more(G.feats(y.open,y.high,y.low,y.close,y.close*np.nan)); g=G.with_px(g,g.c,y.low,y.open,hi=y.high); g=G.cut(g,*G.SEEN)
for nm,k in (("C",M.C),("R",M.R)): b=M.book([g],k); print(f"訊號用 SOXL 自己: {nm} n{len(b)} PF {P(b.net)} 多 {P(b.net[b.side>0])} 空 {P(b.net[b.side<0])}")
b=M.book(fr,M.C); x=b[b.i>=n0]; print("C 2010-26 最差三筆:",x.nsmallest(3,"net")[["day","out","side","net"]].round(3).values.tolist())
b=M.book(fr,M.R); x=b[b.i>=n0]; print("R 2010-26 最差三筆:",x.nsmallest(3,"net")[["day","out","side","net"]].round(3).values.tolist(),"最後一筆:",x.tail(1)[["day","out","side","net"]].round(3).values.tolist())
print("C 停損 2010-26:",{s:P(np.concatenate([L.net(t,"base") for sd,e,z,mh in M.legs(fr[1],M.C) for t in [G.sim(fr[1],e,z,maxhold=mh,side=sd,stop=s)] if len(t)])) for s in(.2,.25,.3)}," R:",{s:P(np.concatenate([L.net(t,"base") for sd,e,z,mh in M.legs(fr[1],M.R) for t in [G.sim(fr[1],e,z,maxhold=mh,side=sd,stop=s)] if len(t)])) for s in(.2,.25,.3)})
