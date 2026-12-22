import sys,os; sys.path.insert(0,os.getcwd()); sys.path.insert(0,os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp"))
import numpy as np, pandas as pd
from scan import *
FR=frames(); PP=[prep(f) for f in FR]; rows=[]
for s,r,side,x,R in scan(PP):
    (a,u),(b_,v)=R
    if len(u)<30 or len(v)<30: continue
    T=lambda w: w.mean()/w.std()*len(w)**.5
    rows.append((s,r,side,x,len(u),pf(u),T(u),len(v),pf(v),T(v)))
d=pd.DataFrame(rows,columns="sig reg side exit n_old pf_old t_old n_new pf_new t_new".split()); d.to_pickle(os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","cross.pkl")); print("rules",len(d))
short=~d.exit.isin(["<sma50","<sma200",">sma50",">sma20","h20"])
trend=((d.side>0)&d.reg.str.contains("up200"))|((d.side<0)&d.reg.str.contains("dn200"))
pull=trend&(((d.side>0)&d.sig.isin(["rsi2<5","rsi2<10","rsi2<20","ibs<.1","ibs<.2","z3<-1.25","z5<-1.5","dn3","ll10","ll20"]))|((d.side<0)&d.sig.isin(["rsi2>95","rsi2>90","rsi2>80","ibs>.9","ibs>.8","z3>1.25","z5>1.5","up3","hh10","hh20"])))
def q(m,sel,out,nm):
    z=d[m]; 
    for k in (20,50,100):
        w=z.sort_values(sel,ascending=False).head(k); print(f"  {nm:34s} top{k:<4d} by {sel}: picked-era PF median {w['pf_old' if sel.endswith('old') else 'pf_new'].median():.2f} -> other-era PF median {w[out].median():.2f} (25-75% {w[out].quantile(.25):.2f}-{w[out].quantile(.75):.2f}), share>=2 {np.mean(w[out]>=2):.0%}, share>1 {np.mean(w[out]>1):.0%}")
print("select on 1994-2010, judge on 2010-2026"); q(short,"t_old","pf_new","all, hold<=10d"); q(short&pull,"t_old","pf_new","trend pullback, hold<=10d")
print("select on 2010-2026, judge on 1994-2010"); q(short,"t_new","pf_old","all, hold<=10d"); q(short&pull,"t_new","pf_old","trend pullback, hold<=10d")
for a,b in (("old","new"),("new","old")):
    for nm,m in (("all",short),("pullback",short&pull)):
        z=d[m&(d["pf_"+a].between(2,3.2))&(d["t_"+a]>=3.2)]; print(f"  looks like R in {a} era ({nm}): {len(z)} rules -> PF in {b} era median {z['pf_'+b].median():.2f} (25-75% {z['pf_'+b].quantile(.25):.2f}-{z['pf_'+b].quantile(.75):.2f}) >=2 {np.mean(z['pf_'+b]>=2):.0%}")
