import os,sys,io,contextlib; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
with contextlib.redirect_stdout(io.StringIO()): from fam3 import *
A_,B_=A0*K_,P0*K_; Z={"拉回A":A_,"恐慌B":B_,"VIX急升(200上)":F["VIX 急升 且 SMA200 上"],"VIX急升(全)":F["VIX 急升 不看趨勢"],"冬半年":F["冬半年(11–4 月)長抱"],"月底月初":F["月底月初家族平均"],"趨勢":F["趨勢家族平均(SMA50–250)"]}
base=nz(A_)+nz(B_)
def pl(w): return net_sim(w)[0]
rng=np.random.default_rng(0)
def boot(x,y,L_=60,reps=1500):
    n=N-a0; x,y=x[a0:],y[a0:]; r=[]
    for _ in range(reps):
        s=rng.integers(0,n-L_,n//L_+1); i=(s[:,None]+np.arange(L_)).ravel()[:n]; f=lambda v:(v[i].mean()/v[i].std()*252**.5); g=lambda v:(lambda e:v[i].sum()/(n/252)/(np.maximum.accumulate(np.maximum(e,0))-e).max())(np.cumsum(v[i])); r.append((f(y)-f(x),g(y)-g(x)))
    r=np.array(r); return (r>0).mean(0),np.median(r,0)
ob=pl(base); show2("核心:A + B(等風險)",base)
for k in list(Z)[2:]:
    w=base+nz(Z[k]); o=show2(f"  + {k}(1/3 風險)",w); p,m=boot(ob,o); print(f"      比核心好的機率:Sharpe {p[0]:.0%} MAR {p[1]:.0%};中位差 {m[0]:+.2f} / {m[1]:+.2f}")
print("— 家族層級完全不挑"); al=["拉回A","恐慌B","VIX急升(全)","冬半年","月底月初","趨勢"]; w6=sum(nz(Z[k]) for k in al); o6=show2("6 個家族全部等風險",w6); p,m=boot(ob,o6); print(f"      比核心好的機率:Sharpe {p[0]:.0%} MAR {p[1]:.0%}")
w4=base+nz(Z["VIX急升(200上)"])+nz(Z["冬半年"])+nz(Z["月底月初"]); o4=show2("A+B+VIX(200上)+冬+月底",w4); p,m=boot(ob,o4); print(f"      比核心好的機率:Sharpe {p[0]:.0%} MAR {p[1]:.0%}")
np.save(os.path.join(H,"core.npy"),base); np.save(os.path.join(H,"six.npy"),w6)
