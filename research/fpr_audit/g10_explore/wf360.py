import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from ens2 import *
A=np.load(os.path.join(H,"fam_SOX.npy"))*K_[:,None]; P=np.load(os.path.join(H,"PANIC216.npy")).T.astype(float); 
def pnlm(W): 
    x=np.zeros_like(W); x[1:]=W[:-1]*ret[1:,None]-np.where(W[:-1]>0,W[:-1]*fund[1:,None],0); return x-C1*np.abs(np.diff(W,axis=0,prepend=0))
XA,XP=pnlm(A),pnlm(P); s0=np.searchsorted(days,np.datetime64("2003-01-01"))
def wf(W,X,K):
    w=np.zeros(N)
    for y in range(2003,2027):
        c=np.searchsorted(days,np.datetime64(f"{y}-01-01"))-15; z=X[a0:c]; t=z.mean(0)/np.maximum(z.std(0),1e-9); sel=np.argsort(-t)[:K]; d=yr==y; w[d]=W[d][:,sel].mean(1)
    return w
def r3(nm,w):
    o,h=net_sim(w); a,b,c=rate(o,h,s0,off),rate(o,h,off,N),rate(o,h,s0,N); print(f"{nm:36s} 03–10 S{a['sharpe']:+.2f} MAR{a['mar']:+.2f} | 10–26 S{b['sharpe']:+.2f} MAR{b['mar']:+.2f} | 03–26 S{c['sharpe']:+.2f} MAR{c['mar']:+.2f} PF{c['pf']:.2f}(n{c['n']})"); return o
nz=lambda w:w/np.std(net_sim(w)[0][s0:])*.006
for K in (1,3,10,30,72,216):
    wa,wp=wf(A,XA,min(K,144)),wf(P,XP,K); r3(f"逐年挑 前{K} 條/家族,等風險合併",(nz(wa)+nz(wp))/2)
R1,P1_=S_["R"],p1w(v=25); full=(nz(A.mean(1))+nz(P.mean(1)))/2; one=(nz(R1)+nz(P1_))/2; x,y=r3("兩家族全部平均",full),r3("單組 R + P1(VIX>25)",one); print("單組與家族平均的日損益相關:%.2f"%np.corrcoef(x[s0:],y[s0:])[0,1])
print("單組持倉天數占比 %.0f%%;同時持有兩邊 %.0f%%;方向相反 %.1f%%"%(100*np.mean((R1[a0:]!=0)|(P1_[a0:]!=0)),100*np.mean((R1[a0:]!=0)&(P1_[a0:]!=0)),100*np.mean(R1[a0:]*P1_[a0:]<0)))
