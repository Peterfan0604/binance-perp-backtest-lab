from base import *
import glob,os
rows=[]
for s in ["SOXLUSDT","SOXSUSDT","QQQUSDT","SPYUSDT","NVDAUSDT","MUUSDT","SNDKUSDT","AMDUSDT","INTCUSDT","AVGOUSDT","TSMUSDT","MRVLUSDT","ARMUSDT","TQQQUSDT","MSTRUSDT"]:
    k=pd.read_pickle(V+f"klines_{s}_1m.pkl"); ts=ny(k.open_time); c=pd.Series(np.log(k.close.to_numpy()),index=ts)
    for fri in pd.date_range("2026-05-15","2026-12-18",freq="W-FRI",tz="America/New_York"):
        g=lambda h,m=0,dd=0: c.reindex([fri+pd.Timedelta(days=dd,hours=h,minutes=m)],method="ffill",tolerance=pd.Timedelta("10min")).iloc[0]
        rows.append(dict(sym=s,fri=fri,f16=g(16),f20=g(20),s12=g(12,0,2),s1755=g(17,55,2),s1830=g(18,30,2),s1955=g(19,55,2),s2030=g(20,30,2),m4=g(4,0,3),m0930=g(9,30,3),m16=g(16,0,3)))
w=pd.DataFrame(rows)
def rep(nm,x,y,df):
    z=pd.DataFrame(dict(x=x,y=y,f=df.fri,s=df.sym)).dropna(); z=z[np.isfinite(z.x)&np.isfinite(z.y)]
    z["g"]=-np.sign(z.x)*z.y
    so=z[z.s=="SOXLUSDT"]; wk=z.groupby("f").g.mean()
    print(f"{nm:40s} SOXL n={len(so)} corr={np.corrcoef(so.x,so.y)[0,1]:+.2f} fade {so.g.mean():+.2%} SNR {so.g.mean()/so.g.std():+.2f} | pooled n={len(z)} corr={np.corrcoef(z.x,z.y)[0,1]:+.2f} weekend-mean fade {wk.mean():+.2%} t={wk.mean()/wk.std()*np.sqrt(len(wk)):+.1f} ({len(wk)} wk)")
rep("Fri20→Sun17:55 ⇒ 17:55→18:30",w.s1755-w.f20,w.s1830-w.s1755,w)
rep("Fri20→Sun17:55 ⇒ 17:55→20:30",w.s1755-w.f20,w.s2030-w.s1755,w)
rep("Fri20→Sun17:55 ⇒ 17:55→Mon4:00",w.s1755-w.f20,w.m4-w.s1755,w)
rep("Fri20→Sun17:55 ⇒ 17:55→Mon9:30",w.s1755-w.f20,w.m0930-w.s1755,w)
rep("Fri20→Sun19:55 ⇒ 19:55→20:30",w.s1955-w.f20,w.s2030-w.s1955,w)
rep("Fri20→Sun19:55 ⇒ 19:55→Mon9:30",w.s1955-w.f20,w.m0930-w.s1955,w)
rep("Fri20→Sun12:00 ⇒ 12:00→17:55",w.s12-w.f20,w.s1755-w.s12,w)
rep("Fri16→Fri20 ⇒ Fri20→Sun17:55",w.f20-w.f16,w.s1755-w.f20,w)
rep("Sun17:55→18:30 ⇒ 18:30→20:30",w.s1830-w.s1755,w.s2030-w.s1830,w)
rep("Sun17:55→20:30 ⇒ 20:30→Mon9:30",w.s2030-w.s1755,w.m0930-w.s2030,w)
rep("Fri20→Mon9:30 ⇒ Mon9:30→16",w.m0930-w.f20,w.m16-w.m0930,w)
so=w[w.sym=="SOXLUSDT"]; print("SOXL sd: weekend",(so.s1755-so.f20).std().round(4)," Sun17:55→Mon9:30",(so.m0930-so.s1755).std().round(4))
print("SOXL mean weekend",(so.s1755-so.f20).mean(),"SNR",(so.s1755-so.f20).mean()/(so.s1755-so.f20).std())
