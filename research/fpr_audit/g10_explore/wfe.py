import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from ens import *
def load(): return pd.read_pickle(os.path.join(H,"names.pkl"))+(np.load(os.path.join(H,"pos.npy"),mmap_mode="r"),)
def yearsums(POS,shift=None,starts=range(2003,2027),lag=15,scale=K_):
    cut=[np.searchsorted(days,np.datetime64(f"{y}-01-01"))-lag for y in starts]; R=POS.shape[1]; s1=np.zeros((len(cut),R)); s2=np.zeros((len(cut),R)); act=np.zeros((len(cut),R))
    for a in range(0,R,800):
        p=POS[:,a:a+800].astype(np.float32); w=p*scale[:,None].astype(np.float32); x=np.zeros_like(w); x[1:]=w[:-1]*ret[1:,None].astype(np.float32)-np.where(p[:-1]>0,w[:-1]*fund[1:,None].astype(np.float32),0); dp=np.abs(np.diff(p,axis=0,prepend=0)); x-=C1*dp*scale[:,None].astype(np.float32)
        c1=np.cumsum(x,0); c2=np.cumsum(x*x,0)
        for k,c in enumerate(cut): s1[k,a:a+800]=c1[c-1]; s2[k,a:a+800]=c2[c-1]
    return cut,s1,s2
def net_sim(w,band=.25,cost=C1):
    h=0.; out=np.zeros(N); H_=np.zeros(N)
    for t in range(N):
        g=h*ret[t]-(fund[t]*h if h>0 else 0); out[t]=g; h=h*(1+ret[t]) if h else 0.
        if (w[t]==0 and h!=0) or w[t]*h<0 or abs(w[t]-h)>band*max(abs(w[t]),abs(h),1e-9): out[t]-=abs(w[t]-h)*cost; h=w[t]
        H_[t]=h
    return out,H_
def episodes(out,h,a,b):
    s=np.sign(h); v=[]; cur=0.; on=0
    for t in range(a,b):
        prev=s[t-1] if t>a else 0
        if prev!=0: cur+=out[t]
        if s[t]!=prev:
            if prev!=0: v.append(cur)
            cur=0. if prev!=0 else (out[t] if s[t]!=0 else 0.)
    if s[b-1]!=0: v.append(cur)
    return np.array(v)
def rate(out,h,a,b):
    x=out[a:b]; y=(b-a)/252; e=np.cumsum(x); m=(np.maximum.accumulate(np.maximum(e,0))-e).max(); v=episodes(out,h,a,b); return dict(sharpe=x.mean()/x.std()*252**.5,ann=x.sum()/y,mdd=m,mar=x.sum()/y/m,pf=L.pf(v),n=len(v),expo=np.abs(h[a:b]).mean(),trn=np.abs(np.diff(h[a:b])).sum()/y)
def txt(d): return f"Sharpe {d['sharpe']:+.2f} 年化 {d['ann']:+.1%} 回撤 {d['mdd']:.1%} MAR {d['mar']:+.2f} PF {d['pf']:.2f}(n{d['n']}) 週轉 {d['trn']:.0f}x"
if __name__=="__main__":
    names,ent,POS=load(); starts=list(range(2003,2027)); cut,s1,s2=yearsums(POS,starts=starts); T0=205; ny=np.array([np.searchsorted(e,cut) for e in ent]).T
    a0=np.searchsorted(days,np.datetime64("2003-01-01")); mid=off
    np.savez(os.path.join(H,"ys.npz"),s1=s1,s2=s2,ny=ny,cut=cut)
    for K in (1,5,20,50,100,300,1000):
        w=np.zeros(N)
        for k,y in enumerate(starts):
            n=cut[k]-T0; m=s1[k]/n; v=s2[k]/n-m*m; t=np.where((ny[k]>=30)&(v>0),m/np.sqrt(np.maximum(v,1e-12))*n**.5,-9); sel=np.argsort(-t)[:K]; d=np.where(yr==y)[0]; w[d]=POS[d][:,sel].mean(1)*K_[d]
        w*=1/max(np.abs(w[a0:][w[a0:]!=0]).mean(),1e-9)*.3 if K>1 else 1
        o,h=net_sim(w); print(f"K={K:5d} 2003–26 {txt(rate(o,h,a0,N))} || 03–10 {rate(o,h,a0,mid)['sharpe']:+.2f}/{rate(o,h,a0,mid)['mar']:+.2f} | 10–26 {rate(o,h,mid,N)['sharpe']:+.2f}/{rate(o,h,mid,N)['mar']:+.2f}",flush=True)
