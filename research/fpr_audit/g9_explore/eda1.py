import pandas as pd, numpy as np
V="vision/"
k=pd.read_pickle(V+"klines_SOXLUSDT_1m.pkl").set_index("open_time"); i=pd.read_pickle(V+"indexPriceKlines_SOXLUSDT_1m.pkl").set_index("open_time")
m=pd.read_pickle(V+"markPriceKlines_SOXLUSDT_1m.pkl").set_index("open_time")
d=pd.DataFrame(dict(c=k.close,o=k.open,h=k.high,l=k.low,qv=k.quote_volume,n=k["count"],ic=i.close,io=i.open,mc=m.close)).dropna(subset=["c"])
ts=pd.to_datetime(d.index,unit="ms",utc=True).tz_convert("America/New_York"); d["ny"]=ts
d["dow"]=ts.dayofweek; d["hm"]=ts.hour*60+ts.minute
def sess(dow,hm):
    s=np.full(len(dow),"closed",object)
    wk=(dow<5)
    s[wk&(hm>=570)&(hm<960)]="RTH"; s[wk&(hm>=240)&(hm<570)]="pre"; s[wk&(hm>=960)&(hm<1200)]="post"
    s[((dow<4)|(dow==6))&(hm>=1200)]="ovn"; s[wk&(hm<240)]="ovn"
    return s
d["s"]=sess(d.dow.to_numpy(),d.hm.to_numpy())
d["basis"]=d.c/d.ic-1
d["im"]=(d.ic!=d.ic.shift(1))
g=d.groupby("s")
print("minutes, share of minutes index moved, basis mean/std/abs quantiles, 1m ret std, quote vol/min median")
for s,x in g:
    print(f"{s:7s} n={len(x):6d} idxmove={x.im.mean():.1%} basis mean={x.basis.mean():+.3%} sd={x.basis.std():.3%} |b| 50/90/99={x.basis.abs().quantile(.5):.3%}/{x.basis.abs().quantile(.9):.3%}/{x.basis.abs().quantile(.99):.3%} r1sd={np.log(x.c/x.o).std():.3%} qv={x.qv.median():,.0f} trades/min={x.n.median():.0f} mark-idx sd={(x.mc/x.ic-1).std():.3%}")
print(d.groupby("s").apply(lambda x: x.groupby(x.ny.dt.strftime('%Y-%m')).basis.std().map('{:.2%}'.format)).unstack(0) if False else "")
t=d.pivot_table(index=d.ny.dt.strftime('%Y-%m'),columns="s",values="basis",aggfunc="std"); print((t*100).round(3))
t=d.pivot_table(index=d.ny.dt.strftime('%Y-%m'),columns="s",values="im",aggfunc="mean"); print((t*100).round(1))
print(d.pivot_table(index=d.ny.dt.strftime('%Y-%m'),columns="s",values="qv",aggfunc="median").round(0))
d.to_pickle("soxl1m.pkl")
dd=d[d.s=="RTH"].groupby(d.ny.dt.date).agg(o=("c","first"),c=("c","last"))
print("daily sd RTH", np.log(dd.c/dd.o).std())
print(d.groupby(d.ny.dt.strftime('%Y-%m')).c.agg(["first","last","min","max"]))
