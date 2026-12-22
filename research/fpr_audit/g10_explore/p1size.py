import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from combo import *
a0=np.searchsorted(days,np.datetime64("1995-06-01")); vix=np.r_[OLD.vix,NEW.vix]
def p1w(ibs=.2,v=20,leave=50,size=None,mh=10):
    w=np.zeros(N)
    for q,f in enumerate(fr):
        e=(f.ibs<ibs)&(f.vix>v); x=f.rsi2>leave; k=K_[q*off:q*off+len(f)]; vv=f.vix.to_numpy()
        for i,j in zip(*M.fast(f,e,x,mh,1)): w[i+q*off:j+q*off]=k[i]*(1 if size is None else size(vv[i]))
    return w
def two(nm,w):
    o,h=net_sim(w); a,b,c=rate(o,h,a0,off),rate(o,h,off,N),rate(o,h,a0,N); print(f"{nm:40s} 舊 S{a['sharpe']:+.2f} MAR{a['mar']:+.2f} PF{a['pf']:.2f}(n{a['n']}) | 新 S{b['sharpe']:+.2f} MAR{b['mar']:+.2f} PF{b['pf']:.2f}(n{b['n']}) | 全 S{c['sharpe']:+.2f} MAR{c['mar']:+.2f}"); return o
if __name__=="__main__":
    for v in (15,18,20,22,25,28,30): two(f"P1 VIX>{v}",p1w(v=v))
    for i in (.1,.15,.25,.3): two(f"P1 VIX>25 IBS<{i}",p1w(ibs=i,v=25))
    for l in (30,70): two(f"P1 VIX>25 出場 RSI2>{l}",p1w(v=25,leave=l))
    lin=lambda lo,hi:(lambda v:float(np.clip((v-lo)/(hi-lo),0,1)))
    for lo,hi in ((15,30),(15,35),(18,30),(20,35)): two(f"P1 部位隨 VIX 線性 {lo}→{hi}",p1w(v=lo,size=lin(lo,hi)))
    R=S_["R"]; r=two("R",R); 
    print("— 組合(各自先調成同樣波動)")
    sc=lambda w:w/np.std(net_sim(w)[0][a0:])*.006
    for nm,w in (("P1 VIX>20",p1w()),("P1 VIX>25",p1w(v=25)),("P1 線性 15→30",p1w(v=15,size=lin(15,30))),("P1 線性 15→35",p1w(v=15,size=lin(15,35)))): two("R + "+nm,(sc(R)+sc(w))/2)
