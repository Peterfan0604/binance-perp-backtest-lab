import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab as L, soxl_lab3 as G, soxl_lab4 as M, soxl_lab5 as Z
fr=Z.frames(); fr[0]=fr[0][fr[0].index>="1995-06-01"]
def realised(w,ret,days,band=.25,cost=Z.C1):
    h=0.; u=0.; fee=0.; out=[]
    for t in range(len(w)):
        g=h*ret[t]; u+=g; fee+=max(h,0)*Z.FUND*days[t]; h*=1+ret[t]
        if (w[t]==0 and h) or w[t]*h<0 or abs(w[t]-h)>band*max(abs(w[t]),abs(h),1e-12):
            c=abs(w[t]-h)*cost
            if h and (abs(w[t])<abs(h) or w[t]*h<0):
                s=1. if w[t]*h<=0 else 1-abs(w[t]/h); cc=abs(h)*s*cost; out.append(u*s-fee*s-cc); u*=1-s; fee*=1-s; fee+=c-cc
            else: fee+=c
            h=w[t]
    if h: out.append(u-fee)
    return np.array(out)
for nm,f in zip(("1995–2010","2010–2026"),fr):
    r,d=Z.market(f); w,wa,wb=Z.core(f); x,H=Z.account(w,r,d); q=realised(w,r,d); assert abs(q.sum()-x.sum())<.02*abs(x.sum())+.01,(q.sum(),x.sum())
    k=Z.scale(f.sd); px=f.px.to_numpy(); T=[]
    def tr(lg,wt):
        for s,e,l,mh in lg:
            I,J=M.fast(f,e,l,mh,s); dd=(f.index[J]-f.index[I]).days.to_numpy(); T.append(wt*k[I]*(s*(px[J]/px[I]-1)-Z.FUND*dd*(s>0)-2*Z.C1))
    for key in M.FAMILY: tr(M.legs(f,key),1/144)
    a=np.concatenate(T); T=[]
    for v,o,xx in Z.PANIC: tr([(1,M.OSC[o][0](f)&(f.vix>v),M.EXIT[xx][0](f) if M.EXIT[xx][0] else None,M.EXIT[xx][2])],1.23/216)
    b=np.concatenate(T); both=np.r_[a,b]
    print(f"{nm}: PF 空手到空手 {L.pf(Z.episodes(x,H)):.2f}(n{len(Z.episodes(x,H))})|每次減倉/平倉的已實現損益 {L.pf(q):.2f}(n{len(q)},勝率 {np.mean(q>0):.0%})|360 條規則逐筆 {L.pf(both):.2f}(A {L.pf(a):.2f} n{len(a)} / B {L.pf(b):.2f} n{len(b)})|逐日 {L.pf(x[x!=0]):.2f}")
    q3=realised(w,r,d,cost=.0015); print(f"      來回成本 0.30%:已實現 PF {L.pf(q3):.2f}")
p=Z.perp_table(); r=p.before.pct_change().fillna(0).to_numpy(); q=realised(p.target.to_numpy(),r,np.zeros(len(p))); print(f"永續 7 個月:已實現 PF {L.pf(q):.2f}(n{len(q)},勝率 {np.mean(q>0):.0%})")
