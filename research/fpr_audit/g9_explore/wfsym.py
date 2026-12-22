import sys,os; sys.path.insert(0,os.getcwd()); sys.path.insert(0,os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp"))
import numpy as np, pandas as pd
from scan import *
FR=frames(); off=len(FR[0]); b=lambda s:s.fillna(False).to_numpy(bool)
days=np.r_[FR[0].index.to_numpy(),FR[1].index.to_numpy()].astype("datetime64[D]"); yr=days.astype("datetime64[Y]").astype(int)+1970
OS={"rsi5":(lambda f:f.rsi2<5,lambda f:f.rsi2>95),"rsi10":(lambda f:f.rsi2<10,lambda f:f.rsi2>90),"ibs10":(lambda f:f.ibs<.1,lambda f:f.ibs>.9),"ibs20":(lambda f:f.ibs<.2,lambda f:f.ibs>.8),"z3":(lambda f:f.z3<-1.25,lambda f:f.z3>1.25),"z5":(lambda f:f.z5<-1.5,lambda f:f.z5>1.5),"3d":(lambda f:f.dn3,lambda f:f.up3),"hl10":(lambda f:f.c<=f.ll10,lambda f:f.c>=f.hh10),"hl20":(lambda f:f.c<=f.ll20,lambda f:f.c>=f.hh20)}
TR={"200":(lambda f:f.c>f.sma200,lambda f:f.c<f.sma200),"200&50":(lambda f:(f.c>f.sma200)&(f.c<f.sma50),lambda f:(f.c<f.sma200)&(f.c>f.sma50))}
EX={"rsi50":(lambda f:f.rsi2>50,lambda f:f.rsi2<50,10),"rsi70":(lambda f:f.rsi2>70,lambda f:f.rsi2<30,10),"sma5":(lambda f:f.c>f.sma5,lambda f:f.c<f.sma5,10),"flip":(lambda f:f.r1>0,lambda f:f.r1<0,10),"h1":(None,None,1),"h3":(None,None,3),"h5":(None,None,5),"h10":(None,None,10)}
def fam(shift=(0,0),sides=(1,-1)):
    C=[]; pre=[]
    for f in FR: pre.append(dict(px=f.px.to_numpy(float),day=f.index.to_numpy().astype("datetime64[D]").astype(int)))
    for o in OS:
        for t in TR:
            for x in EX:
                I=[];V=[];S=[]
                for k,f in enumerate(FR):
                    for sd in sides:
                        q=0 if sd>0 else 1; e=b(OS[o][q](f)&TR[t][q](f)); n=len(f); nx=nxt(b(EX[x][q](f)),True) if EX[x][q] else np.full(n,n)
                        i,v=trades(pre[k],e,nx,EX[x][2],sd,shift[k]); I.append(i+k*off);V.append(v);S.append(np.full(len(v),sd))
                I=np.concatenate(I);V=np.concatenate(V);S=np.concatenate(S); a=np.argsort(I,kind="stable"); C.append(((o,t,x),I[a],V[a],S[a]))
    return C
def st(v): return f"n{len(v)} PF {pf(v):.2f} mean {v.mean():+.2%} snr {v.mean()/v.std():+.2f} t{v.mean()/v.std()*len(v)**.5:+.1f} win {(v>0).mean():.0%}"
def wf(C,start,K,metric):
    out=[];pk=[]
    for Y in range(start,2027):
        c0=np.searchsorted(days,np.datetime64(f"{Y}-01-01"))-15; sc=[]
        for ci,(nm,I,V,S) in enumerate(C):
            v=V[I<c0]
            if len(v)<30: continue
            t=v.mean()/v.std()*len(v)**.5; h=len(v)//2; sc.append((t if metric=="t" else (min(pf(v[:h]),pf(v[h:])) if t>1.5 else -1),ci))
        sc.sort(reverse=True); pk.append((Y,"/".join(C[sc[0][1]][0])))
        for _,ci in sc[:K]:
            nm,I,V,S=C[ci]; m=yr[I]==Y; out+=list(zip(I[m],V[m],S[m]))
    return np.array(out),pk
if __name__=="__main__":
    C=fam(); print("symmetric pullback family:",len(C),"rules")
    P=[(pf(V[I<off]),pf(V[I>=off]),nm,len(V)) for nm,I,V,S in C]; a=np.array([[p[0],p[1]] for p in P]); print("PF distribution over family: old median %.2f (10-90%% %.2f-%.2f), new median %.2f (%.2f-%.2f); share PF>1 both %.0f%%, PF>=2 both %.0f%%"%(np.median(a[:,0]),*np.quantile(a[:,0],[.1,.9]),np.median(a[:,1]),*np.quantile(a[:,1],[.1,.9]),100*(a.min(1)>1).mean(),100*(a.min(1)>=2).mean()))
    for sd,nm in ((1,"long legs"),(-1,"short legs")):
        q=[(pf(V[(I<off)&(S==sd)]),pf(V[(I>=off)&(S==sd)])) for _,I,V,S in C if ((I<off)&(S==sd)).sum()>10 and ((I>=off)&(S==sd)).sum()>10]; q=np.array(q); print(f"  {nm}: median PF old {np.median(q[:,0]):.2f} new {np.median(q[:,1]):.2f}; both>1 {np.mean(q.min(1)>1):.0%}; both>=2 {np.mean(q.min(1)>=2):.0%} of {len(q)}")
    for met in ("t","minpf"):
        for K in (1,5,15,144):
            o,pk=wf(C,2003,K,met); v=o[:,1]; L,S=o[o[:,2]>0][:,1],o[o[:,2]<0][:,1]; n=o[:,0]>=off
            dd=pd.Series(v).groupby(o[:,0]).mean().to_numpy(); print(f"{met:6s} top{K:<4d} OOS03-26 {st(v)} | by-day PF {pf(dd):.2f} t{dd.mean()/dd.std()*len(dd)**.5:+.1f} | long {pf(L):.2f} short {pf(S):.2f} | 03-10 {pf(v[~n]):.2f} 10-26 {pf(v[n]):.2f}")
            if K==1: print("      picks:"," ".join(f"{y}:{p}" for y,p in pk))
    print("\nspecific rules")
    for nm,I,V,S in C:
        if nm in(("rsi5","200","flip"),("rsi5","200","rsi50"),("rsi5","200&50","rsi50"),("z3","200","sma5"),("rsi10","200","flip"),("rsi10","200","sma5")):
            o=I<off; print(nm,"| old",st(V[o]),"| new",st(V[~o]),"| long",f"{pf(V[o&(S>0)]):.2f}/{pf(V[~o&(S>0)]):.2f}","short",f"{pf(V[o&(S<0)]):.2f}/{pf(V[~o&(S<0)]):.2f}")
