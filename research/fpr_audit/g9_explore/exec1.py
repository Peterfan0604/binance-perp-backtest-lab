from dl import *; from base import ny,V
d=load("2026-05-15"); k=pd.read_pickle(V+"klines_SOXLUSDT_1m.pkl"); ts=ny(k.open_time); k.index=ts
half={"2026-11-27","2026-12-24","2026-07-03"}
rows=[]
for day in d.index:
    c=16*60 if day not in half else 13*60; t0=pd.Timestamp(day,tz="America/New_York")+pd.Timedelta(minutes=c)
    if t0 not in k.index: continue
    g=lambda m,f="close": k[f].get(t0+pd.Timedelta(minutes=m),np.nan)
    rows.append(dict(day=day,off=d.close[day],p1559=g(-1),o1600=g(0,"open"),c1600=g(0),c1605=g(5),c1615=g(15),c1630=g(30),vwap5=np.nanmean([ (g(m,"high")+g(m,"low")+g(m))/3 for m in range(0,5)]),ibs=d.ibs[day],vix=d.vix[day],qv5=sum(g(m,"quote_volume") for m in range(5))))
p=pd.DataFrame(rows).set_index("day")
for c in ("p1559","o1600","c1600","vwap5","c1605","c1615","c1630"): p["d_"+c]=p[c]/p.off-1
s=(p.ibs<.2)&(p.vix>20); s2=p.ibs<.2
cols=[c for c in p.columns if c.startswith("d_")]
for nm,m in (("all days",p.off>0),("ibs<.2",s2),("ibs<.2 & vix>20",s),("ibs>.8",p.ibs>.8)):
    print(f"{nm:18s} n={m.sum():3d} "+"  ".join(f"{c[2:]} {p[m][c].mean():+.2%}±{p[m][c].std():.2%}" for c in cols),f" 5-min USDT vol median {p[m].qv5.median():,.0f}")
print(p[s][["off","ibs","vix"]+cols].round(4).to_string())
