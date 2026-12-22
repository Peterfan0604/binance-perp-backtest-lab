from base import *
d=pd.read_pickle("soxl1m.pkl"); s=d.s.to_numpy(); c,h,l,o,ic=(d[k].to_numpy() for k in("c","h","l","o","ic"))
n=len(d); half=np.asarray(d.ny<pd.Timestamp("2026-09-01",tz="America/New_York"))
def run(ref,x,k,seg,fee_in=.0002,fee_out=.0005+.0002,tick=.01):
    rows=[]; t=1
    idx=np.where(np.r_[False,np.isfinite(ref[:-1])])[0]
    lb=np.r_[np.nan,ref[:-1]]*(1-x); us=np.r_[np.nan,ref[:-1]]*(1+x)
    hitb=(l<=lb-tick); hits=(h>=us+tick)
    ev=np.where((hitb|hits)&seg)[0]; last=-1
    for i in ev:
        if i<=last or i+k>=n: continue
        side=1 if hitb[i] else -1
        px=min(lb[i],o[i]) if side>0 else max(us[i],o[i])
        ex=c[i+k]; rows.append((i,side,side*(ex/px-1)-fee_in-fee_out)); last=i+k
    return np.array(rows) if rows else np.zeros((0,3))
def pf(x): 
    L=-x[x<0].sum(); return x[x>0].sum()/L if L>0 else np.inf
for nm,ref in (("index",ic),("own close",c)):
    print("ref",nm)
    for grp,seg in (("RTH",s=="RTH"),("pre/post/ovn",np.isin(s,("pre","post","ovn"))),("closed",s=="closed")):
        for x in (.005,.01,.015,.02,.03):
            for k in (5,30):
                r=run(ref,x,k,seg)
                if len(r)<15: continue
                a=half[r[:,0].astype(int)]
                y=r[:,2]; f=lambda q: f"n{len(q)} {q.mean():+.2%} PF{pf(q):.2f}" if len(q)>5 else "-"
                print(f"  {grp:13s} x={x:.1%} hold={k:3d}m: all {f(y)} t={y.mean()/y.std()*np.sqrt(len(y)):+.1f} | 1st {f(y[a])} | 2nd {f(y[~a])}")
