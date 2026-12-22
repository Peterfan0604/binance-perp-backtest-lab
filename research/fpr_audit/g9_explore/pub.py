import sys,os; sys.path.insert(0,os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp"))
from wfsym import *
rng=np.random.default_rng(5)
def ci(v,reps=10000):
    i=rng.integers(0,len(v),(reps,len(v))); x=v[i]; g=np.clip(x,0,None).sum(1)/np.maximum(np.clip(-x,0,None).sum(1),1e-9); return np.quantile(g,.025),np.quantile(g,.975),(g>=2).mean(),(g>1).mean()
C={nm:(I,V,S) for nm,I,V,S in fam()}
def tnull(k,nm,reps=3000):
    f=FR[k]; px=f.px.to_numpy(float); day=f.index.to_numpy().astype("datetime64[D]").astype(int); I,V,S=C[nm]; m=(I>=off) if k else (I<off); I,V,S=I[m]-k*off,V[m],S[m]
    up=b(f.c>f.sma200); dn=b(f.c<f.sma200); real=pf(V); H=hold[nm][k]; out=[]
    pl,ps=np.where(up)[0],np.where(dn)[0]; pl=pl[pl<len(px)-11]; ps=ps[ps<len(px)-11]; nl,ns=(S>0).sum(),(S<0).sum(); hl,hs=H[S>0],H[S<0]
    for _ in range(reps):
        a=rng.choice(pl,nl); c=a+rng.permutation(hl); x=px[c]/px[a]-1-G.FUND_DAY*(day[c]-day[a])-.0014
        a=rng.choice(ps,ns); c=a+rng.permutation(hs); y=-(px[c]/px[a]-1)-.0014; out.append(pf(np.r_[x,y]))
    return (1+(np.array(out)>=real).sum())/(1+reps),np.median(out)
hold={}
for o in("rsi5","z3"):
    for t in("200","200&50"):
        for x in("sma5","rsi50","flip"):
            hold[(o,t,x)]=[]
            for k,f in enumerate(FR):
                hh=[];ii=[]
                for sd in(1,-1):
                    q=0 if sd>0 else 1; e=b(OS[o][q](f)&TR[t][q](f)); n=len(f); nx=nxt(b(EX[x][q](f)),True); mh=EX[x][2]; en=nxt(e,False); i=0
                    while i<n-1:
                        i=en[i]
                        if i>=n-1: break
                        j=min(nx[i],i+mh,n-1); hh.append(j-i); ii.append(i); i=j
                hold[(o,t,x)].append(np.array(hh)[np.argsort(np.array(ii),kind="stable")])
for nm in (("rsi5","200","sma5"),("rsi5","200","rsi50"),("z3","200","sma5")):
    I,V,S=C[nm]; print("\n##","/".join(nm))
    for k,l in ((0,"1994-2010 合成"),(1,"2010-2026 SOXL")):
        m=(I>=off) if k else (I<off); v=V[m]; s=S[m]; lo,hi,p2,p1=ci(v); pn,med=tnull(k,nm); vs=v-.0016
        print(f" {l}: n{len(v)} PF {pf(v):.2f} [{lo:.2f},{hi:.2f}] P(PF>=2)={p2:.0%} P(PF>1)={p1:.1%} stress {pf(vs):.2f} mean {v.mean():+.2%} win {(v>0).mean():.0%} worst {v.min():+.0%} | long {pf(v[s>0]):.2f}(n{(s>0).sum()}) short {pf(v[s<0]):.2f}(n{(s<0).sum()}) | timing-null p={pn:.4f} (null PF {med:.2f})")
    v=V; lo,hi,p2,p1=ci(v); print(f" 32 年合計: n{len(v)} PF {pf(v):.2f} [{lo:.2f},{hi:.2f}] P(PF>=2)={p2:.0%} t={v.mean()/v.std()*len(v)**.5:+.1f}")
A,B=C[("rsi5","200","sma5")],C[("z3","200","sma5")]; ka=set(zip(A[0],A[2])); kb=set(zip(B[0],B[2])); print("\nentry-day overlap: RSI rule",len(ka),"z3 rule",len(kb),"same day&side",len(ka&kb))
o,_=wf(list((k,*v) for k,v in C.items()),2003,1,"t"); lo,hi,p2,p1=ci(o[:,1]); print(f"walk-forward top1: n{len(o)} PF {pf(o[:,1]):.2f} CI [{lo:.2f},{hi:.2f}] P(PF>=2)={p2:.0%}; stress {pf(o[:,1]-.0016):.2f}")
y=pd.Series(o[:,1],index=yr[o[:,0].astype(int)]); print("  by year:",{int(a):(len(g),round(float(pf(g.to_numpy())),1)) for a,g in y.groupby(level=0)})
f=("rsi5","200","flip"); I,V,S=C[f]; m=(S>0)&(yr[I]>=2006); v=V[m]; lo,hi,p2,_=ci(v); print(f"one-shot pick of 2006 (RSI2<5 & >SMA200 long, exit first up close), 2006-2026: n{len(v)} PF {pf(v):.2f} [{lo:.2f},{hi:.2f}] P(>=2)={p2:.0%}")
