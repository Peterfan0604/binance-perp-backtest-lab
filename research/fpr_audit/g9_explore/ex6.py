from dl import *
d=load(); D=np.array(d.index); yrs=(pd.Timestamp(D[-1])-pd.Timestamp(D[0])).days/365.25
A=lambda s: np.asarray(s.fillna(False),bool)
px,op,hi,lo=(d[c].to_numpy() for c in("close","open","high","low"))
def sim3(E,X,mh=10,stop=None,entry="close",ex="close",P=(px,op,hi,lo)):
    px,op,hi,lo=P; n=len(px); T=[]; i=0
    while i<n-2:
        if not E[i]: i+=1; continue
        e=px[i] if entry=="close" else op[i+1]; j=i+1; why="sig"
        while True:
            if stop and lo[j]<=e*(1-stop): out=min(op[j],e*(1-stop)); why="stop"; break
            if X[j] or j-i>=mh or j==n-1: out=px[j] if (ex=="close" or j==n-1) else op[j+1]; break
            j+=1
        T.append((i,j,1,out/e-1,why)); i=j
        if why=="stop" : i=j
    t=pd.DataFrame(T,columns=["i","j","side","gross","why"]); a=pd.to_datetime(D[t.i]); b=pd.to_datetime(D[t.j]); t["d0"]=a;t["d1"]=b;t["days"]=(b-a).days;t["fund"]=FUND*t.days; return t
E=A((d.ibs<.2)&(d.vix>20)); X=A(d.rsi2>50)
print("S1 execution variants")
for en,ex in (("close","close"),("open","close"),("close","open"),("open","open")): rep(f"entry@{en} exit@{ex}",sim3(E,X,entry=en,ex=ex),yrs)
for s in (.15,.20,.25,.30,.35): rep(f"hard stop -{s:.0%}",sim3(E,X,stop=s),yrs)
t=sim3(E,X); x=(t.gross-t.fund-COST); print("no-stop MAE quantiles:",np.round(np.quantile([lo[a+1:b+1].min()/px[a]-1 for a,b in zip(t.i,t.j)],[0,.01,.05,.1,.25,.5]),3))
print("by year:",{int(y):(len(g),round(float(pf(g.to_numpy())),2)) for y,g in x.groupby(t.d0.dt.year)})
print("by weekday of entry:",{int(y):(len(g),round(float(pf(g.to_numpy())),2)) for y,g in x.groupby(t.d0.dt.dayofweek)})
s=pd.read_csv("yf/_SOX.csv").set_index("day"); s=s[s.index>="2010-01-04"]
q=pd.DataFrame(index=s.index); q["c"]=s.close; q["ibs"]=(s.close-s.low)/(s.high-s.low).replace(0,np.nan); q["vix"]=d.vix.reindex(q.index)
dl_=s.close.diff(); up=dl_.clip(lower=0).ewm(alpha=.5,adjust=False).mean(); dn=(-dl_.clip(upper=0)).ewm(alpha=.5,adjust=False).mean(); q["rsi2"]=100*up/(up+dn)
r=s.close.pct_change(); syn=(1+3*r-.0003).cumprod(); q["px"]=syn; q=q[q.index.isin(d.index)]
rr=pd.DataFrame(dict(a=np.log(d.close).diff(),b=np.log(q.px).diff())).dropna(); print("\nSOXL vs synthetic 3x^SOX: daily corr %.4f beta %.3f  annual tracking diff %.1f%%"%(rr.corr().iloc[0,1],np.polyfit(rr.b,rr.a,1)[0],(rr.a-rr.b).mean()*25200))
P=(q.px.to_numpy(),)*4; D=np.array(q.index)
rep("S1 on synthetic (signals+price from ^SOX)",sim3(A((q.ibs<.2)&(q.vix>20)),A(q.rsi2>50),P=P),yrs)
agree=(E[d.index.isin(q.index)]==A((q.ibs<.2)&(q.vix>20))).mean(); print("signal agreement SOXX vs ^SOX:",round(agree,3))
