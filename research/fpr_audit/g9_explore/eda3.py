import pandas as pd, numpy as np
d=pd.read_pickle("soxl1m.pkl")
r=np.log(d.c).diff(); ri=np.log(d.ic).diff(); b=np.log(d.c/d.ic)
for s in ("RTH","pre","post","ovn","closed"):
    k=(d.s==s)
    for per,mask in (("5-8月",d.ny<"2026-09-01"),("9-12月",d.ny>="2026-09-01")):
        q=k&mask; out=[]
        for h in (1,5,15,60):
            fp=np.log(d.c).shift(-h)-np.log(d.c); fi=np.log(d.ic).shift(-h)-np.log(d.ic)
            ok=q&fp.notna()&(d.s.shift(-h)==s)
            x=b[ok]-b[ok].mean(); out.append(f"h{h}: perp {np.cov(x,fp[ok])[0,1]/x.var():+.2f} idx {np.cov(x,fi[ok])[0,1]/x.var():+.2f}")
        print(s,per,q.sum()," | ".join(out))
