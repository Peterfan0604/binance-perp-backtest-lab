import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from ens2 import *
A0=np.load(os.path.join(H,"fam_SOX.npy")).mean(1); P0=np.load(os.path.join(H,"PANIC216.npy")).astype(float).mean(0)/np.where(K_>0,K_,1)
def line(nm,w,band=.25,cost=C1):
    o,h=net_sim(w,band=band,cost=cost); a,b,c=rate(o,h,a0,off),rate(o,h,off,N),rate(o,h,a0,N); print(f"{nm:44s} 舊 S{a['sharpe']:+.2f} MAR{a['mar']:+.2f} PF{a['pf']:.2f} | 新 S{b['sharpe']:+.2f} MAR{b['mar']:+.2f} PF{b['pf']:.2f} | 全 S{c['sharpe']:+.2f} MAR{c['mar']:+.2f} 年化{c['ann']:+.1%} 回撤{c['mdd']:.1%} 週轉{c['trn']:.0f}x 最大曝險{np.abs(h).max():.2f}"); return o,h
oa=net_sim(A0*K_)[0]; ob=net_sim(P0*K_)[0]; print("A / B 日波動比(等風險時 B 的倍數): 舊 %.2f 新 %.2f 全 %.2f"%tuple(np.std(oa[s])/np.std(ob[s]) for s in (slice(a0,off),slice(off,N),slice(a0,N))))
print("— 權重(A:B)"); 
for r in (.25,.5,.75,1.,1.5,2.): line(f"A×1 + B×{r}",(A0+r*P0)*K_)
print("— 部位縮放(A+B)"); W=A0+P0; sd60=np.concatenate([(3*np.log(c).diff().rolling(60).std().reindex(f.index)).to_numpy() for c,f in zip(CL,fr)])
for nm,k in (("固定名目",np.where(K_>0,.35,0)),("1%/日",np.minimum(1,.01/sd)),("2%/日 上限1",K_),("3%/日 上限1",np.minimum(1,.03/sd)),("2%/日 上限0.5",np.minimum(.5,.02/sd)),("60日波動 2%",np.minimum(1,.02/sd60)),("σ² 反比",np.minimum(1,(.03/sd)**2))): line(nm,np.nan_to_num(W*k))
print("— 再平衡門檻 / 成本 / 粒度")
for b_ in (0,.1,.25,.5,1.): line(f"門檻 {b_:.0%}",W*K_,band=b_)
for c in (.0010,.0015,.0025): line(f"單邊成本 {c:.2%}",W*K_,cost=c)
m=(np.abs(W)).max(); 
for g in (.1,.2,.25,.5): line(f"平均部位四捨五入到 {g}",np.round(W/g)*g*K_)
for th in (.1,.2,.3,.5): line(f"|平均部位| ≥ {th} 才進,全倉 ±1",np.where(np.abs(W)>=th,np.sign(W),0)*K_)
