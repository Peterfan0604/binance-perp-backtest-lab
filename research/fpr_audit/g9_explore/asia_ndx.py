import pandas as pd, numpy as np, sys
B="C:/Users/peter/Documents/Claude/Projects/Financial Analysis/binanceTradeGUI/backtst"
sys.path.insert(0,B); import os; os.chdir(B); import soxl_lab2 as M
m=M.load_ndx()[["open_time","open","close"]]; t=pd.DatetimeIndex(pd.to_datetime(m.open_time,unit="ms",utc=True)).tz_convert("America/New_York")
c=pd.Series(m.close.to_numpy("float64"),index=t); del m
keep=c.index.hour*60+c.index.minute; c=c[np.isin(keep%30,(0,29))|True]
days=pd.DatetimeIndex(sorted(set(c.index.normalize()))); days=days[days.dayofweek<5]
def at(mins,tol="12min"): return np.log(c.reindex(days+pd.to_timedelta(mins,unit="min"),method="ffill",tolerance=pd.Timedelta(tol)).to_numpy())
P=pd.DataFrame({"p20":at(-241),"m0":at(-1),"m4":at(239),"m930":at(569),"m16":at(959)},index=days)
P.to_pickle(os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","ndx_marks.pkl"))
def ev(nm,sig,fwd,cost,yrs=None):
    z=pd.DataFrame(dict(s=sig,f=fwd)).replace([np.inf,-np.inf],np.nan).dropna(); med=z.s.abs().rolling(20).median().shift(1)
    for lab,q in (("all",z),("|sig|>=20d median",z[z.s.abs()>=med])):
        r=np.sign(q.s)*q.f-cost; pf=r[r>0].sum()/-r[r<0].sum(); print(f"{nm:34s} {lab:18s} n={len(r)} mean={r.mean():+.4%} SNR={r.mean()/r.std():+.3f} t={r.mean()/r.std()*len(r)**.5:+.1f} PF={pf:.2f} | by period:",{f"{a}-{b}":round(float(r[(r.index.year>=a)&(r.index.year<=b)].mean()/r[(r.index.year>=a)&(r.index.year<=b)].std()),3) for a,b in((2010,2013),(2014,2017),(2018,2020),(2021,2023),(2024,2025),(2026,2026))})
ev("NDX 20:00→4:00 ⇒ 4:00→9:30 (gross)",P.m4-P.p20,P.m930-P.m4,0)
ev("NDX 0:00→4:00 ⇒ 4:00→9:30 (gross)",P.m4-P.m0,P.m930-P.m4,0)
ev("NDX 16→4:00 ⇒ 4:00→9:30 (gross)",P.m4-P.m16.shift(1),P.m930-P.m4,0)
