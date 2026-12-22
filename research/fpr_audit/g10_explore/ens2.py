import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from p1size import *
CL=[G.rd("^SOX").close,G.rd("SOXX").close]
def rw(k=1.25,ma=200,ex=5,mh=10,side=(1,-1)):
    w=np.zeros(N)
    for q,(f,c) in enumerate(zip(fr,CL)):
        t,x=c.rolling(ma).mean().reindex(f.index),c.rolling(ex).mean().reindex(f.index); kk=K_[q*off:q*off+len(f)]
        for s,e,l in ((1,(f.c>t)&(f.z3<-k),f.c>x),(-1,(f.c<t)&(f.z3>k),f.c<x)):
            if s in side:
                for i,j in zip(*M.fast(f,e,l,mh,s)): w[i+q*off:j+q*off]=s*kk[i]
    return w
Dk=pd.DatetimeIndex(days); mth=(Dk.year*12+Dk.month).to_numpy(); kth=np.zeros(N,int); eth=np.zeros(N,int); c=0
for t in range(N): c=1 if t==0 or mth[t]!=mth[t-1] else c+1; kth[t]=c
c=0
for t in range(N-1,-1,-1): c=1 if t==N-1 or mth[t]!=mth[t+1] else c+1; eth[t]=c
def tom(a=1,b=3):
    return ((eth<=a)|(kth<=b-1)).astype(float)*K_
if __name__=="__main__":
    RE=np.mean([rw(k,m,e) for k in (1.,1.25,1.5) for m in (150,200,250) for e in (4,5,6)],0); PE=np.mean([p1w(ibs=i,v=v,leave=l) for i in (.1,.2,.3) for v in (20,25,30) for l in (40,50,60)],0)
    np.save(os.path.join(H,"RE.npy"),RE); np.save(os.path.join(H,"PE.npy"),PE)
    two("R 27 格平均",RE); two("P1 27 格平均",PE)
    for a,b in ((1,3),(2,3),(1,2),(1,4),(3,3)): two(f"月底月初 倒數{a}→{b}",tom(a,b))
    sc=lambda w:w/np.std(net_sim(w)[0][a0:])*.006; T=tom(2,3); np.save(os.path.join(H,"TOM.npy"),T)
    o={k:net_sim(w)[0] for k,w in (("R",RE),("P1",PE),("TOM",T))}; d=pd.DataFrame(o); print("相關 舊",d.iloc[a0:off].corr().round(2).values.tolist(),"新",d.iloc[off:].corr().round(2).values.tolist())
    two("R平均 + P1平均",(sc(RE)+sc(PE))/2); two("R平均 + P1平均 + 月底月初",(sc(RE)+sc(PE)+sc(T))/3); two("2R + 2P1 + 1月底",(2*sc(RE)+2*sc(PE)+sc(T))/5)
    two("只用多:R平均多 + P1平均",(sc(np.where(RE>0,RE,0))+sc(PE))/2)
