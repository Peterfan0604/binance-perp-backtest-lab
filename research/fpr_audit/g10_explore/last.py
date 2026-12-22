import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, soxl_lab as L, soxl_lab4 as M, soxl_lab5 as Z
fr=Z.frames(); fr[0]=fr[0][fr[0].index>="1995-06-01"]; mk=[Z.market(f) for f in fr]; W=[Z.core(f)[0] for f in fr]; X=[Z.account(w,*m)[0] for w,m in zip(W,mk)]; allx=np.concatenate(X)
for y,c in ((16.75,1.),(14.75,1.),(16.75,.7)): q=Z.mar_boot(allx,y,c,reps=1500); print(f"重抽樣 {y} 年、平均報酬 {c:.0%}: MAR 10/50/90% = "+" / ".join("%.2f"%v for v in q["mar"]))
def R(f):
    w=np.zeros(len(f))
    for s,e,x,mh in M.legs(f,M.R):
        for i,j in zip(*M.fast(f,e,x,mh,s)): w[i:j]+=s
    return w
rng=np.random.default_rng(0)
for k,(f,m) in enumerate(zip(fr,mk)):
    w=R(f); 
    for nm,v in (("R 25% 名目",.25*w),("R 同樣波動縮放",w*Z.scale(f.sd))): x,H=Z.account(v,*m,band=.9 if "名目" in nm else .25); q=Z.rate(x,H); print(("1995-2010","2010-2026")[k],nm,f"S{q['sharpe']:+.2f} 年化{q['ann']:+.1%} 回撤{q['mdd']:.1%} MAR{q['mar']:+.2f} 對帳單PF{L.pf(Z.realised(v,*m,band=.9 if '名目' in nm else .25)):.2f} 最差日{x.min():+.1%} 相關{np.corrcoef(x,X[k])[0,1]:.2f}")
    a=X[k]; b=Z.account(.25*w,*m,band=.9)[0]; n=len(a); s=rng.integers(0,n-60,(2000,n//60+1)); i=(s[:,:,None]+np.arange(60)).reshape(2000,-1)[:,:n]; S=lambda v:v[i].mean(1)/v[i].std(1)*252**.5; z=S(a)-S(b); print("   核心 − R 的 S 差 %+.2f ± %.2f"%(z.mean(),z.std()))
