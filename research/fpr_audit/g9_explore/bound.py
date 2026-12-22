from base import *
d=pd.read_pickle("soxl1m.pkl"); d.index=pd.DatetimeIndex(d.ny); c=d.c
days=pd.DatetimeIndex(sorted({x for x in d.index.normalize() if x.dayofweek<5}))
def at(day,mins): 
    t=day+pd.Timedelta(minutes=mins); return t
marks={"p20":-240,"m0":0,"m2":120,"m4":240,"m7":420,"m930":570,"m1000":600,"m1030":630,"m12":720,"m14":840,"m15":900,"m1530":930,"m1550":950,"m16":960,"m1630":990,"m18":1080,"m1959":1199}
P=pd.DataFrame({k:np.log(c.reindex([ (x+pd.Timedelta(minutes=v)) for x in days],method="ffill",tolerance=pd.Timedelta("10min")).to_numpy()) for k,v in marks.items()},index=days)
P["n930"]=P.m930.shift(-1); P["n4"]=P.m4.shift(-1)
prev16=P.m16.shift(1); P["prev16"]=prev16
def rep(name,x,y):
    ok=x.notna()&y.notna()&np.isfinite(x)&np.isfinite(y); x,y=x[ok],y[ok]; n=len(x)
    r=np.corrcoef(x,y)[0,1]; s=np.sign(x)*y; h=n//2
    big=np.abs(x)>=np.abs(x).median(); sb=s[big]
    print(f"{name:42s} n={n} corr={r:+.2f} t={r*np.sqrt(n-2)/np.sqrt(1-r*r):+.1f} | follow: {s.mean():+.2%} SNR {s.mean()/s.std():+.2f} (1st half {s.iloc[:h].mean()/s.iloc[:h].std():+.2f}, 2nd {s.iloc[h:].mean()/s.iloc[h:].std():+.2f}) big-half SNR {sb.mean()/sb.std():+.2f}")
a=lambda p,q: P[q]-P[p]
rep("prev16→15:30  ⇒ 15:30→16:00",a("prev16","m1530"),a("m1530","m16"))
rep("prev16→15:50  ⇒ 15:50→16:00",a("prev16","m1550"),a("m1550","m16"))
rep("prev16→15:00  ⇒ 15:00→16:00",a("prev16","m15"),a("m15","m16"))
rep("15:30→16:00 ⇒ 16:00→16:30",a("m1530","m16"),a("m16","m1630"))
rep("15:30→16:00 ⇒ 16:00→next 9:30",a("m1530","m16"),a("m16","n930"))
rep("prev16→16:00 ⇒ 16:00→next 9:30",a("prev16","m16"),a("m16","n930"))
rep("prev16→16:00 ⇒ 16:00→next 4:00",a("prev16","m16"),a("m16","n4"))
rep("9:30→16:00 ⇒ 16:00→next 9:30",a("m930","m16"),a("m16","n930"))
rep("prev16→9:30 ⇒ 9:30→16:00",a("prev16","m930"),a("m930","m16"))
rep("prev16→9:30 ⇒ 9:30→10:00",a("prev16","m930"),a("m930","m1000"))
rep("9:30→10:00 ⇒ 10:00→16:00",a("m930","m1000"),a("m1000","m16"))
rep("9:30→10:30 ⇒ 10:30→16:00",a("m930","m1030"),a("m1030","m16"))
rep("prev16→10:00 ⇒ 15:30→16:00",a("prev16","m1000"),a("m1530","m16"))
rep("20:00→4:00 ⇒ 4:00→9:30",a("p20","m4"),a("m4","m930"))
rep("prev16→20:00 ⇒ 20:00→4:00",P.p20-P.prev16,a("p20","m4"))
rep("4:00→7:00 ⇒ 7:00→9:30",a("m4","m7"),a("m7","m930"))
rep("0:00→4:00 ⇒ 4:00→9:30",a("m0","m4"),a("m4","m930"))
print("unconditional mean by window (SNR):")
for p,q in (("prev16","p20"),("p20","m0"),("m0","m2"),("m2","m4"),("m4","m7"),("m7","m930"),("m930","m1000"),("m1000","m12"),("m12","m14"),("m14","m1530"),("m1530","m16"),("m16","m18"),("m18","m1959")):
    x=(P[q]-P[p]).dropna(); print(f"  {p}->{q}: {x.mean():+.2%} sd {x.std():.2%} SNR {x.mean()/x.std():+.2f} t={x.mean()/x.std()*np.sqrt(len(x)):+.1f}")
