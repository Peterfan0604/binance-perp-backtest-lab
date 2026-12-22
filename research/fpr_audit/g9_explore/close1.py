from base import *
import sys
HALF={"2026-11-27","2026-12-24","2026-07-02x"}
def table(sym):
    k=pd.read_pickle(V+f"klines_{sym}_1m.pkl"); ts=ny(k.open_time); k.index=ts
    days=[x for x in pd.DatetimeIndex(sorted(set(ts.normalize()))) if x.dayofweek<5 and x.strftime("%Y-%m-%d") not in HALF|{"2026-05-25","2026-06-19","2026-07-03","2026-09-07","2026-11-26"}]
    c=k.close; o=k.open; rows=[]
    for x in days:
        t0=x+pd.Timedelta(hours=16); r=k.loc[x+pd.Timedelta(minutes=570):t0-pd.Timedelta(minutes=2)]
        if len(r)<380 or t0+pd.Timedelta(minutes=241) not in k.index: continue
        p=c[t0-pd.Timedelta(minutes=2)]
        d=dict(day=x,hi=r.high.max(),lo=r.low.min(),p=p,open=r.open.iloc[0],p1530=c[t0-pd.Timedelta(minutes=31)],p1500=c[t0-pd.Timedelta(minutes=61)],e=o[t0-pd.Timedelta(minutes=1)],e2=c[t0-pd.Timedelta(minutes=1)])
        for m in (0,1,2,4,9,14,29,59,119,239): d[f"x{m+1}"]=c[t0+pd.Timedelta(minutes=m)]
        rows.append(d)
    q=pd.DataFrame(rows).set_index("day"); q["pc"]=q.e2.shift(1); q["ibs"]=(q.p-q.lo)/(q.hi-q.lo); q["r_day"]=q.p/q.pc-1; q["r30"]=q.p/q.p1530-1; q["r60"]=q.p/q.p1500-1; return q
def pf(x): 
    l=-x[x<0].sum(); return x[x>0].sum()/l if l>0 else np.inf
def show(sym,q,cost=.0014):
    print(f"--- {sym} days={len(q)}  signal known 15:59:00, enter 15:59→16:00 minute close, exit N min after 16:00; net cost {cost:.2%}")
    for nm,sg in (("fade day return",-np.sign(q.r_day)),("fade last30m",-np.sign(q.r30)),("fade last60m",-np.sign(q.r60)),("fade IBS extremes(.2/.8)",np.where(q.ibs<.2,1,np.where(q.ibs>.8,-1,0))),("fade |day|>2x median",np.where(q.r_day.abs()>q.r_day.abs().median(),-np.sign(q.r_day),0))):
        sg=np.asarray(sg,float); out=[]
        for m in (1,2,3,5,10,15,30,60,120,240):
            x=(sg*(q[f"x{m}"]/q.e2-1)-cost)[sg!=0]; x=x[np.isfinite(x)]; h=len(x)//2
            out.append(f"{m}m {x.mean():+.2%} PF{pf(x):.2f}({pf(x[:h]):.1f}/{pf(x[h:]):.1f}) t{x.mean()/x.std()*len(x)**.5:+.1f}")
        print(f"{nm:26s} n={int((sg!=0).sum())} "+" | ".join(out))
if __name__=="__main__":
    for s in sys.argv[1:]: show(s,table(s))
