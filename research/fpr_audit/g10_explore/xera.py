import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from combo import *
names,ent,POS=load(); a0=np.searchsorted(days,np.datetime64("1995-06-01")); seg=[slice(a0,off),slice(off,N)]
ok=np.array([k for k,(s,r,d,x) in enumerate(names) if x not in("<sma50","<sma200",">sma50",">sma20","h20") and min((ent[k]<off).sum(),(ent[k]>=off).sum())>=30]); print("持有 10 日內、兩段各 ≥30 筆:",len(ok))
X=np.zeros((N,len(ok)),np.float32)
for a in range(0,len(ok),500):
    p=POS[:,ok[a:a+500]].astype(np.float32); w=p*K_[:,None].astype(np.float32); x=np.zeros_like(w); x[1:]=w[:-1]*ret[1:,None].astype(np.float32)-np.where(w[:-1]>0,w[:-1]*fund[1:,None].astype(np.float32),0); X[:,a:a+500]=x-C1*np.abs(np.diff(p,axis=0,prepend=0))*K_[:,None].astype(np.float32)
def met(x):
    e=np.cumsum(x,0); m=(np.maximum.accumulate(np.maximum(e,0),0)-e).max(0); return x.mean(0)/x.std(0)*252**.5, x.sum(0)/(len(x)/252)/np.maximum(m,1e-9)
for tr,te,l in ((0,1,"用 1995–2010 挑 → 看 2010–2026"),(1,0,"用 2010–2026 挑 → 看 1995–2010")):
    A,B_=X[seg[tr]],X[seg[te]]; sA,mA=met(A); sB,mB=met(B_); sdA=A.std(0); top=np.argsort(-sA)[:300]; Z=A[:,top]/sdA[top]; C=np.corrcoef(Z.T); s=sA[top]
    P=(s[:,None]+s[None,:])/np.sqrt(2+2*C); iu=np.triu_indices(len(top),1); order=np.argsort(-P[iu])
    print(f"== {l}\n  單條 前20名: 當時 S {np.median(sA[top[:20]]):.2f} MAR {np.median(mA[top[:20]]):.2f} → 之後 S {np.median(sB[top[:20]]):.2f} MAR {np.median(mB[top[:20]]):.2f};前100名之後 S {np.median(sB[top[:100]]):.2f} MAR {np.median(mB[top[:100]]):.2f};全部規則 S 中位 {np.median(sB):.2f}")
    for K in (20,200,2000):
        i,j=iu[0][order[:K]],iu[1][order[:K]]; y=(B_[:,top[i]]/sdA[top[i]]+B_[:,top[j]]/sdA[top[j]])/2; s2,m2=met(y); z=(A[:,top[i]]/sdA[top[i]]+A[:,top[j]]/sdA[top[j]])/2; s1,m1=met(z); print(f"  配對 前{K:4d}名: 當時 S {np.median(s1):.2f} MAR {np.median(m1):.2f} → 之後 S {np.median(s2):.2f} MAR {np.median(m2):.2f}(25–75% {np.quantile(m2,.25):.2f}–{np.quantile(m2,.75):.2f}),MAR>0 {np.mean(m2>0):.0%}")
    i,j=iu[0][order[0]],iu[1][order[0]]; print("  第一名配對:",names[ok[top[i]]],names[ok[top[j]]])
