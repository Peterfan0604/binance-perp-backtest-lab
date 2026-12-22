from dl import *
d=load(); px=d.close.to_numpy(); op=d.open.to_numpy(); hi=d.high.to_numpy(); lo=d.low.to_numpy(); D=np.array(d.index); yrs=(pd.Timestamp(D[-1])-pd.Timestamp(D[0])).days/365.25
A=lambda s: np.asarray(s.fillna(False),bool)
E=A((d.rsi2<10)&(d.vix>20)); X=A(d.rsi2>50)
def sim2(E,X,mh=10,stop=None,entry="close",exit_="close"):
    n=len(px); T=[]; i=0
    while i<n-2:
        if not E[i]: i+=1; continue
        e=px[i] if entry=="close" else op[i+1]; j=i+1; out=None
        while True:
            if stop and lo[j]<=e*(1-stop): out=min(op[j],e*(1-stop)); break
            if X[j] or j-i>=mh or j==n-1: out=px[j] if (exit_=="close" or j==n-1) else op[j+1]; break
            j+=1
        T.append((i,j,1,out/e-1)); i=j if (not E[j] or True) else j
        if j>=n-2: break
    t=pd.DataFrame(T,columns=["i","j","side","gross"]); a=pd.to_datetime(D[t.i]); b=pd.to_datetime(D[t.j]); t["d0"]=a;t["d1"]=b;t["days"]=(b-a).days;t["fund"]=FUND*t.days; return t
print("execution / stop structure for the same rule")
for en,ex in (("close","close"),("open","close"),("close","open"),("open","open")): rep(f"entry@{en} exit@{ex}",sim2(E,X,entry=en,exit_=ex),yrs)
for s in (.10,.15,.20,.25,.30): rep(f"close/close + hard stop {s:.0%}",sim2(E,X,stop=s),yrs)
for mh in (3,5,10,20): rep(f"max hold {mh}",sim2(E,X,mh=mh),yrs)
print("\nVIX measured relative instead of absolute level:")
vm=d.vix/d.vix.rolling(60).mean(); vp=d.vix.rolling(252).rank(pct=True)
for nm,c in (("vix>60d mean",vm>1),("vix>1.1x60d mean",vm>1.1),("vix>1.2x60d mean",vm>1.2),("vix pct252>.5",vp>.5),("vix pct252>.7",vp>.7),("soxx rv20>.30",d.rv20>.30),("soxx rv20>.35",d.rv20>.35),("rv pct>.6",d.rvp>.6)): rep("rsi2<10 & "+nm,sim2(A((d.rsi2<10)&c),X),yrs)
print("\nother oversold measures with VIX>20, exit rsi2>50:")
z=lambda n: d[f"m{n}"]/(d.rv20/252**.5*n**.5)
for nm,c in (("m3 z<-1",z(3)<-1),("m3 z<-1.25",z(3)<-1.25),("m5 z<-1",z(5)<-1),("m5 z<-1.5",z(5)<-1.5),("m10 z<-1.5",z(10)<-1.5),("ibs<.1",d.ibs<.1),("ibs<.2",d.ibs<.2),("3 down closes",(d.x.diff()<0)&(d.x.diff().shift(1)<0)&(d.x.diff().shift(2)<0)),("x<=10d low",d.x<=d.ll10),("x<=20d low",d.x<=d.ll20)): rep(nm+" & VIX>20",sim2(A(c&(d.vix>20)),X),yrs)
