import sys,os; sys.path.insert(0,os.getcwd()); sys.path.insert(0,os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp"))
import numpy as np, pandas as pd
from scan import *
FR=frames(); PP=[prep(f) for f in FR]; off=len(FR[0])
days=np.r_[FR[0].index.to_numpy(),FR[1].index.to_numpy()].astype("datetime64[D]"); yr=days.astype("datetime64[Y]").astype(int)+1970
def alltr(shift=(0,0)):
    C=[]
    for s in SIG:
        for r in REG:
            for side,ex in ((1,"xl"),(-1,"xs")):
                for x in PP[0][ex]:
                    I=[];V=[];O=[]
                    for k,P in enumerate(PP):
                        nx,mh=P[ex][x]; i,v=trades(P,P["sig"][s]&P["reg"][r],nx,mh,side,shift[k]); I.append(i+k*off); V.append(v)
                    I=np.concatenate(I); V=np.concatenate(V)
                    if len(V)>=30: C.append(((s,r,side,x),I,V))
    return C
def wfs(C,start=2003,Ks=(1,5,20,100),metric="t",verbose=False):
    res={k:[] for k in Ks}; pick=[]
    for Y in range(start,2027):
        cut0=np.searchsorted(days,np.datetime64(f"{Y}-01-01")); sc=[]
        for ci,(nm,I,V) in enumerate(C):
            lag=260 if nm[3] in("<sma50","<sma200",">sma50",">sma20") else 25
            m=I<cut0-lag; n=m.sum()
            if n<30: continue
            v=V[m]; sd=v.std()
            if metric=="t": q=v.mean()/sd*n**.5
            else: h=n//2; q=min(pf(v[:h]),pf(v[h:])) if v.mean()/sd*n**.5>2 else -1
            sc.append((q,ci))
        sc.sort(reverse=True); pick.append((Y,C[sc[0][1]][0],round(sc[0][0],2)))
        for k in Ks:
            for q,ci in sc[:k]:
                nm,I,V=C[ci]; m=yr[I]==Y; res[k]+= [(i,v,ci) for i,v in zip(I[m],V[m])]
    out={}
    for k in Ks:
        a=np.array([(i,v) for i,v,_ in res[k]]); 
        if not len(a): continue
        dd=pd.Series(a[:,1]).groupby(a[:,0]).mean(); out[k]=(len(a),pf(a[:,1]),len(dd),pf(dd.to_numpy()),dd.mean()/dd.std()*len(dd)**.5,dd.mean())
    return out,pick,res
if __name__=="__main__":
    if sys.argv[1]=="real":
        C=alltr(); print("configs",len(C))
        for met in ("t","minpf"):
            out,pick,res=wfs(C,metric=met); print("== metric",met)
            for k,o in out.items(): print(f"  top{k:<4d} OOS 2003-2026: trades {o[0]} PF {o[1]:.2f} | by entry day: {o[2]} days PF {o[3]:.2f} mean {o[5]:+.2%} t={o[4]:+.1f}")
            for k in (1,20):
                a=pd.DataFrame([(yr[int(i)],v) for i,v,_ in res[k]],columns=["y","v"]); print(f"   top{k} by year:",{int(y):(len(g),round(float(pf(g.v.to_numpy())),1)) for y,g in a.groupby("y")})
            print("   picks:",[(y,"/".join(map(str,n)),q) for y,n,q in pick])
    else:
        rng=np.random.default_rng(int(sys.argv[2]))
        for _ in range(int(sys.argv[3])):
            sh=[int(rng.integers(100,len(P["px"])-100)) for P in PP]; C=alltr(sh)
            o,_,_=wfs(C); print("null", {k:(round(v[1],2),round(v[3],2),round(v[4],1)) for k,v in o.items()},flush=True)
