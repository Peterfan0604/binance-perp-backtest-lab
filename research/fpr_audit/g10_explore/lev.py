import sys,os,time; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab5 as Z
fr=Z.frames(); fr[0]=fr[0][fr[0].index>="1995-06-01"]; P=[]
for f in fr:
    w=Z.core(f)[0]; r,d=Z.market(f); x,H=Z.account(w,r,d); P.append((w,r,d,x,H))
def sim(W,R,D,E0,k,mode,cut=0.,floor=5.):
    n,m=W.shape; E=np.full(m,E0,float); h=np.zeros(m); out=np.empty((n,m)); tried=skipped=0; ex=np.zeros(m)
    for t in range(n):
        E+=h*R[t]-np.maximum(h,0)*Z.FUND*D[t]-cut*np.abs(h); h=h*(1+R[t]); dead=E<=.5; E=np.where(dead,0,E); h=np.where(dead,0,h)
        N=k*W[t]*E; mv=((N==0)&(h!=0))|(N*h<0)|(np.abs(N-h)>.25*np.maximum(np.maximum(np.abs(N),np.abs(h)),1e-12)); same=N*h>0
        add=np.where(same,np.maximum(np.abs(N)-np.abs(h),0),np.abs(N)); s=np.sign(N); base=np.where(same,np.abs(h),0)
        if mode=="ideal": tgt=N
        else:
            ok=add>=floor; up=(mode=="round")&(add>=floor/2)&~ok; tgt=np.where(add<=0,N,np.where(ok,N,np.where(up,s*(base+floor),s*base)))
        a=mv&(add>0)&~dead; tried+=a.sum(); skipped+=(a&(add<floor)&~((mode=="round")&(add>=floor/2))).sum() if mode!="ideal" else 0
        tgt=np.where(mv,tgt,h); E-=np.abs(tgt-h)*Z.C1; h=np.where(dead,0,tgt); out[t]=E; ex+=np.abs(h)/np.maximum(E,1e-9)
    return out,skipped/max(tried,1),ex/n
def stat(e,E0):
    g=np.vstack([np.full(e.shape[1],E0),e]); r=np.diff(g,axis=0)/np.maximum(g[:-1],1e-9); dd=(1-g/np.maximum.accumulate(g)).max(0); y=len(e)/252; an=np.maximum(g[-1]/E0,1e-9)**(1/y)-1; return an,dd,r.mean(0)/np.maximum(r.std(0),1e-12)*252**.5
E0=26.; t0=time.time()
print("== 實際歷史,26 USDT 起,複利(1995–2010 | 2010–2026):年化 / 最大回撤 / 比值 / S / 放棄的開倉 / 平均部位")
for mode,nm in (("ideal","沒有最低金額限制"),("skip","不到 5 USDT 就放棄"),("round","湊到 5 USDT")):
    for k in ((1,) if mode=="ideal" else (1,2,3,5)):
        o=[]
        for w,r,d,x,H in P: e,s,ex=sim(w[:,None],r[:,None],d[:,None],E0,k,mode); an,dd,S=stat(e,E0); o.append(f"{an[0]:+5.0%}/{dd[0]:4.0%}/{an[0]/dd[0]:.2f} S{S[0]:.2f} 放棄{s:4.0%} 部位{ex[0]:4.0%}")
        print(f"  {nm} {k} 倍: "+" | ".join(o))
W,R,D=(np.concatenate([p[i] for p in P]) for i in range(3)); X=np.concatenate([p[3] for p in P]); HH=np.concatenate([p[4] for p in P]); cut=.3*X.sum()/np.abs(HH).sum(); rng=np.random.default_rng(7); n=1260; s=rng.integers(0,len(W)-60,(n//60,4000)); i=(s[:,None,:]+np.arange(60)[None,:,None]).reshape(n,-1)
print("== 未來 5 年(60 日一段重抽樣 4,000 條,平均報酬打 7 折),26 USDT 起")
for mode,nm in (("skip","不到 5 就放棄"),("round","湊到 5 USDT")):
    for k in (1,2,3,5,8,12):
        e,sk,ex=sim(W[i],R[i],D[i],E0,k,mode,cut); an,dd,S=stat(e,E0); e1=e[:252]; lo=e.min(0); print(f"  {nm} {k:2d} 倍: 期末中位 {np.median(e[-1]):6.1f} USDT(10–90%:{np.percentile(e[-1],10):.1f}–{np.percentile(e[-1],90):.1f}) 年化中位 {np.median(an):+4.0%} 回撤中位 {np.median(dd):4.0%}|曾剩不到一半 {np.mean(lo<E0/2):4.0%},幾乎賠光(< 5 USDT){np.mean(lo<5):4.0%}|第一年賠錢 {np.mean(e1[-1]<E0):4.0%}|放棄 {sk:.0%}")
print("%.0f 秒"%(time.time()-t0))
