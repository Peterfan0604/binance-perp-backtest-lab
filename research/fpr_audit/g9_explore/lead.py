from base import *
C=closes(); L=np.log(C).ffill(limit=5); R=L.diff().fillna(0).astype("float32"); ts=ny(R.index); s,hm,dow=sess(ts)
half=np.asarray(ts<pd.Timestamp("2026-09-01",tz="America/New_York"))
y=L["SOXL"]
X=[]; names=[]
for c in R.columns:
    X+= [R[c], R[c].rolling(5).sum().shift(1)]; names+=[c+"_1",c+"_5"]
X=np.column_stack([np.nan_to_num(np.asarray(x,float)) for x in X])
print("session  h   IS_R2  OOS_R2  OOS corr  | mean |pred|, top1% |pred| signed gross ret, n, tstat")
for se in ("RTH","pre","post","ovn","closed"):
    for h in (1,5,15):
        fy=(y.shift(-h)-y).to_numpy(); 
        same=np.r_[s[h:]==s[:-h],np.zeros(h,bool)]
        ok=(s==se)&np.isfinite(fy)&same
        tr,te=ok&half,ok&~half
        mu,sd=X[tr].mean(0),X[tr].std(0)+1e-9; Z=(X-mu)/sd
        lam=len(X[tr])*.01; A=Z[tr].T@Z[tr]+lam*np.eye(Z.shape[1]); b=np.linalg.solve(A,Z[tr].T@(fy[tr]-fy[tr].mean()))
        p1,p2=Z[tr]@b,Z[te]@b; r2=lambda p,f:1-((f-p)**2).sum()/((f-f.mean())**2).sum()
        q=np.quantile(np.abs(p2),.99); m=np.abs(p2)>=q; g=np.sign(p2[m])*fy[te][m]
        g0=g[::1]
        print(f"{se:7s} {h:3d} {r2(p1,fy[tr]-fy[tr].mean()):+.4f} {r2(p2,fy[te]-fy[te].mean()):+.4f} {np.corrcoef(p2,fy[te])[0,1]:+.3f} | {np.abs(p2).mean():.3%} {g.mean():+.3%} sd {g.std():.3%} n={m.sum()} t={g.mean()/g.std()*np.sqrt(m.sum()/h):+.1f}")
        if h==1:
            o=np.argsort(-np.abs(b))[:5]; print("      top:", ", ".join(f"{names[i]} {b[i]*1e4:+.1f}bp" for i in o))
