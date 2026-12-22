import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from ens2 import *
import qr_data
A0=np.load(os.path.join(H,"fam_SOX.npy")).mean(1); P0=np.load(os.path.join(H,"PANIC216.npy")).astype(float).mean(0)/np.where(K_>0,K_,1); DF=(A0+P0)*K_
v=VIX.copy(); V=pd.DataFrame(dict(v=v,m10=v/v.rolling(10).mean(),r2=qr_data.rsi(v,2),r5=v/v.shift(5)-1)); st=(np.sign(v.diff())); V["run"]=st.groupby((st!=st.shift()).cumsum()).cumsum()
VS={"m10>1.05":lambda q:q.m10>1.05,"m10>1.1":lambda q:q.m10>1.10,"m10>1.2":lambda q:q.m10>1.20,"rsi>90":lambda q:q.r2>90,"rsi>95":lambda q:q.r2>95,"5d>+20%":lambda q:q.r5>.2,"3up":lambda q:q.run>=3}
EXV={"sma5":(lambda f:f.c>f.sma5,10),"rsi50":(lambda f:f.rsi2>50,10),"flip":(lambda f:f.r1>0,10),"h1":(None,1),"h3":(None,3),"h5":(None,5),"h10":(None,10)}
def vixfam(tr):
    W=[]
    for s,fs in VS.items():
        for x,(fx,mh) in EXV.items():
            p=np.zeros(N)
            for q,f in enumerate(fr):
                e=fs(V.reindex(f.index)); e=e&(f.c>f.sma200) if tr=="up" else e&(f.c<f.sma200) if tr=="dn" else e
                for i,j in zip(*M.fast(f,e,fx(f) if fx else None,mh,1)): p[i+q*off:j+q*off]=1
            W.append(p)
    return np.array(W)
def show2(nm,w):
    o,h=net_sim(w); a,b,c=rate(o,h,a0,off),rate(o,h,off,N),rate(o,h,a0,N); print(f"{nm:40s} 舊 S{a['sharpe']:+.2f} MAR{a['mar']:+.2f} PF{a['pf']:.2f} | 新 S{b['sharpe']:+.2f} MAR{b['mar']:+.2f} PF{b['pf']:.2f} | 全 S{c['sharpe']:+.2f} MAR{c['mar']:+.2f} PF{c['pf']:.2f}(n{c['n']})"); return o
od=show2("雙家族 DF",DF); nz=lambda w:w/np.std(net_sim(w)[0][a0:])*.006
F={}
for t,l in (("all","VIX 急升 不看趨勢"),("up","VIX 急升 且 SMA200 上"),("dn","VIX 急升 且 SMA200 下")): F[l]=vixfam(t).mean(0)*K_
m=pd.DatetimeIndex(days).month.to_numpy(); nx=np.r_[m[1:],m[-1]]
F["冬半年(11–4 月)長抱"]=np.isin(nx,(11,12,1,2,3,4))*K_; F["夏半年(5–10 月)長抱"]=np.isin(nx,(5,6,7,8,9,10))*K_
F["月底月初家族平均"]=np.mean([tom(a,b) for a in (1,2,3) for b in (2,3,4)],0)
F["趨勢家族平均(SMA50–250)"]=np.mean([np.concatenate([(f.c>c.rolling(n).mean().reindex(f.index)).to_numpy() for f,c in zip(fr,CL)]) for n in (50,100,150,200,250)],0)*K_
for l,w in F.items():
    o=show2(l,w); print("      與 DF 相關 舊 %+.2f 新 %+.2f"%(np.corrcoef(o[a0:off],od[a0:off])[0,1],np.corrcoef(o[off:],od[off:])[0,1])); show2("   DF + 0.5×(等風險)",nz(DF)+.5*nz(w)); show2("   DF + 1×(等風險)",nz(DF)+nz(w))
