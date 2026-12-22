import sys,os; sys.path.insert(0,os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp"))
from wfsym import *
C=fam(); print("WFS split by era x side (OOS)")
for met,K in (("t",1),("t",5),("t",15),("minpf",1),("minpf",5),("minpf",15)):
    o,_=wf(C,2003,K,met); n=o[:,0]>=off; print(f"{met}{K:<3d}"," | ".join(f"{l} {e} {pf(o[(o[:,2]==s)&(n==z)][:,1]):.2f}(n{((o[:,2]==s)&(n==z)).sum()})" for s,l in ((1,'long'),(-1,'short')) for z,e in ((False,'03-10'),(True,'10-26'))))
print("\nrule by sub-era, long / short"); ER=((1994,1999),(2000,2003),(2004,2007),(2008,2010),(2011,2014),(2015,2019),(2020,2022),(2023,2026))
for nm,I,V,S in C:
    if nm in(("rsi5","200","sma5"),("rsi5","200","rsi50"),("rsi5","200","flip"),("rsi5","200&50","rsi50"),("z3","200","sma5"),("z3","200","rsi50"),("rsi10","200","rsi50"),("rsi10","200&50","rsi50")):
        for s,l in ((1,"L"),(-1,"S")):
            m=S==s; v=V[m]; y=yr[I[m]]; a=I[m]<off; print(f"{'/'.join(nm):18s}{l} old {pf(v[a]):5.2f}({a.sum():3d}) new {pf(v[~a]):5.2f}({(~a).sum():3d}) t_new {v[~a].mean()/v[~a].std()*(~a).sum()**.5:+.1f} worst {v.min():+.0%} | "+" ".join(f"{p%100:02d}-{q%100:02d}:{pf(v[(y>=p)&(y<=q)]):.1f}({((y>=p)&(y<=q)).sum()})" for p,q in ER))
