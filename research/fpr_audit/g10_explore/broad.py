import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from ens2 import *
RE,PE=np.load(os.path.join(H,"RE.npy")),np.load(os.path.join(H,"PE.npy")); PB=S_["PB144"]
OV={k:v[0] for k,v in M.OSC.items()}; EXL={k:(v[0],v[2]) for k,v in M.EXIT.items()}
def panic(vs=(20,25,30),osc=OV,ex=EXL):
    W=[];nm=[]
    for v in vs:
        for o,fo in osc.items():
            for x,(fx,mh) in ex.items():
                p=np.zeros(N)
                for q,f in enumerate(fr):
                    for i,j in zip(*M.fast(f,fo(f)&(f.vix>v),fx(f) if fx else None,mh,1)): p[i+q*off:j+q*off]=1
                W.append(p*K_); nm.append((v,o,x))
    return np.array(W),nm
W,nm=panic(); np.save(os.path.join(H,"PANIC216.npy"),W.astype(np.float32)); PA=W.mean(0)
sh=[]
for w in W:
    o,h=net_sim(w); sh.append((rate(o,h,a0,off)["sharpe"],rate(o,h,off,N)["sharpe"]))
sh=np.array(sh); print("恐慌家族 216 條:舊 S 中位 %.2f(>0 占 %.0f%%)新 S 中位 %.2f(>0 占 %.0f%%)"%(np.median(sh[:,0]),100*np.mean(sh[:,0]>0),np.median(sh[:,1]),100*np.mean(sh[:,1]>0)))
two("恐慌家族 216 條全部平均",PA)
for v in (20,25,30): two(f"   VIX>{v} 的 72 條",W[[n[0]==v for n in nm]].mean(0))
two("順勢拉回家族 144 條全部平均",PB); s=lambda w:sc_(w)
def sc_(w): return w/np.std(net_sim(w)[0][a0:])*.006
for l,a,b in (("兩個家族都不挑(144 + 216)",PB,PA),("R27 + P27",RE,PE),("R27 + 恐慌 216",RE,PA),("順勢 144 + P27",PB,PE),("單組 R + P1(VIX>25)",S_["R"],p1w(v=25))): two(l,(sc_(a)+sc_(b))/2)
x,y=net_sim(PB)[0],net_sim(PA)[0]; print("兩家族相關 舊 %.2f 新 %.2f"%(np.corrcoef(x[a0:off],y[a0:off])[0,1],np.corrcoef(x[off:],y[off:])[0,1])); np.save(os.path.join(H,"PA.npy"),PA)
