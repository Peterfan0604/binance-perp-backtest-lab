import pandas as pd, numpy as np
B="C:/Users/peter/Documents/Claude/Projects/Financial Analysis/binanceTradeGUI/backtst/spot_cache/soxl/"
x=pd.read_csv(B+"yf_SOXL_1h_ext.csv"); t=pd.to_datetime(x.ts,unit="s",utc=True).dt.tz_convert("America/New_York"); x["day"]=t.dt.date; x["h"]=t.dt.hour; x["m"]=t.dt.minute
g=lambda h,c,m=None: x[(x.h==h)&((x.m==m) if m is not None else True)].groupby("day")[c].first()
print(x.groupby("h").size().to_dict())
P=pd.DataFrame(dict(o4=g(4,"open"),c4=g(4,"close"),o7=g(7,"open"),o930=g(9,"open",30),c15=g(15,"close"),c19=g(19,"close"))); P["pc"]=P.c19.shift(1); P=P[P.index<pd.Timestamp("2026-05-15").date()]
def ev(nm,sig,fwd,cost=.0014):
    z=pd.DataFrame(dict(s=sig,f=fwd)).replace([np.inf,-np.inf],np.nan).dropna(); med=z.s.abs().rolling(20).median().shift(1)
    for lab,q in (("all",z),("|sig|>=20d median",z[z.s.abs()>=med])):
        r=np.sign(q.s)*q.f-cost; 
        if len(r)<20: continue
        pf=r[r>0].sum()/-r[r<0].sum(); print(f"{nm:34s} {lab:18s} n={len(r)} net={r.mean():+.3%} SNR={r.mean()/r.std():+.3f} t={r.mean()/r.std()*len(r)**.5:+.1f} PF={pf:.2f}")
ev("ETF 20:00→4:00 ⇒ 4:00open→9:30",np.log(P.o4/P.pc),P.o930/P.o4-1)
ev("ETF 20:00→5:00 ⇒ 5:00→9:30",np.log(P.c4/P.pc),P.o930/P.c4-1)
