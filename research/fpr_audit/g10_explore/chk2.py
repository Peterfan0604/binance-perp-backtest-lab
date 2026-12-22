import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab as L, soxl_lab3 as G, soxl_lab5 as Z
fr=Z.frames(); fr[0]=fr[0][fr[0].index>="1995-06-01"]; mk=[Z.market(f) for f in fr]; pr=("1995–2010","2010–2026"); X={}
def show(nm,fn):
    o=[]; 
    for k,(f,(r,d)) in enumerate(zip(fr,mk)):
        w=np.nan_to_num(np.asarray(fn(f),float)); x,H=Z.account(w,r,d); q=Z.rate(x); X[(nm,k)]=x; o.append(f"S{q['sharpe']:+.2f} MAR{q['mar']:+.2f} 對帳單PF{L.pf(Z.realised(w,r,d)):.2f}")
    print(f"{nm:34s} "+" | ".join(o))
AB=[Z.averages(f) for f in fr]; it=iter(AB*3)
show("核心",lambda f:Z.core(f)[0]); show("長抱(同樣波動縮放)",lambda f:Z.scale(f.sd)); show("VIX>20/25/30 就抱(平均)",lambda f:Z.scale(f.sd)*np.mean([(f.vix>v) for v in (20,25,30)],0)); show("SMA200 上就抱",lambda f:Z.scale(f.sd)*(f.c>f.sma200))
show("SMA200 上抱一半 + VIX 高抱一半",lambda f:Z.scale(f.sd)*((f.c>f.sma200)*.5+np.mean([(f.vix>v) for v in (20,25,30)],0)*.5))
def bootdiff(a,b,L_=60,reps=3000,seed=0):
    rng=np.random.default_rng(seed); n=len(a); s=rng.integers(0,n-L_,(reps,n//L_+1)); i=(s[:,:,None]+np.arange(L_)).reshape(reps,-1)[:,:n]; S=lambda v:v[i].mean(1)/v[i].std(1)*252**.5; z=S(a)-S(b); return z.mean(),z.std(),(z<=0).mean()
for nm in ("長抱(同樣波動縮放)","VIX>20/25/30 就抱(平均)"):
    for k in (0,1): m,s,p=bootdiff(X[("核心",k)],X[(nm,k)]); print(f"  核心 − {nm} {pr[k]}: S 差 {m:+.2f} ± {s:.2f}(≤0 機率 {p:.0%})")
for k in (0,1):
    x=X[("核心",k)]; s=np.sort(x)[::-1]; y=x.copy(); y[np.argsort(-x)[:10]]=0; q=Z.rate(y); print(f"集中度 {pr[k]}: 最好 10 天占總損益 {s[:10].sum()/x.sum():.0%};去掉後 S{q['sharpe']:+.2f} MAR{q['mar']:+.2f};最差 10 天占 {s[-10:].sum()/x.sum():.0%}")
for t,f in (("^SOX",fr[0]),):
    ac=Z.autocorr(G.rd(t).close,3).reindex(f.index); hit=ac[ac>=.10]; print("停用條款 1995–2010 觸發日:",[str(d.date()) for d in hit.index]," 可計算起始:",ac.first_valid_index().date())
y=pd.Series(np.concatenate([X[("核心",0)],X[("核心",1)]])); r=y.rolling(252).sum().dropna(); print("滾動一年虧錢的比例 %.0f%%,最差一年 %+.1f%%"%(100*(r<0).mean(),100*r.min()))
