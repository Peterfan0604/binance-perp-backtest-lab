import sys,os; sys.path.insert(0,os.getcwd()); sys.path.insert(0,os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp"))
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from anat import *
print("P1 by drawdown from 252d high (sensitivity of the filter; all SEEN data)")
for w in (126,252,504):
    for k in (-.10,-.15,-.20,-.25,-.30,-.40):
        go(f"P1 & dd{w}>{k:.0%}",lambda f,w=w,k=k:(E(f)&(f.c/f.c.rolling(w,min_periods=60).max()-1>k),X(f)))
print("drawdown bands"); 
for a,b in ((-.05,0.01),(-.10,-.05),(-.15,-.10),(-.20,-.15),(-.25,-.20),(-.30,-.25),(-.40,-.30),(-.9,-.40)): go(f"P1 dd in [{a:.0%},{b:.0%})",lambda f,a=a,b=b:(E(f)&(f.dd>=a)&(f.dd<b),X(f)))
print("P1' = dd252>-20%: other knobs")
D=lambda f:f.dd>-.2
for i in (.1,.15,.25,.3): go(f"P1' ibs<{i}",lambda f,i=i:(E(f,i)&D(f),X(f)))
for v in (15,18,22,25,30): go(f"P1' vix>{v}",lambda f,v=v:(E(f,.2,v)&D(f),X(f)))
for n,x in (("rsi2>30",lambda f:f.rsi2>30),("rsi2>70",lambda f:f.rsi2>70),("up close",lambda f:f.c.diff()>0),(">SMA5",lambda f:f.c>f.sma5)): go(f"P1' exit {n}",lambda f,x=x:(E(f)&D(f),x(f)))
go("P1' next-day close entry",lambda f:(E(f)&D(f),X(f)),lag=1)
for s in (.2,.25,.3): go(f"P1' stop {s:.0%}",lambda f:(E(f)&D(f),X(f)),stop=s)
f=B; t=G.sim(f,*(E(f)&D(f),X(f))); t=t[pd.to_datetime(t.day)>="2025-01-01"]; print(t.assign(net=L.net(t,"base")).round(3)[["day","out","hold","net","mae"]].to_string())
print("now: SOXX dd252 %.1f%%  rv20 %.0f%%  VIX %.1f  c/SMA200 %.2f"%(B.dd.iloc[-1]*100,B.rv20.iloc[-1]*100,B.vix.iloc[-1],B.c.iloc[-1]/B.sma200.iloc[-1]))
