import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab3 as G, itertools, pickle
def frames():
    out=[]
    for t,a,b,etf in (("^SOX",*G.SEALED,None),("SOXX",*G.SEEN,"SOXL")):
        x=G.cut(G.rd(t),"1900",b); v,r=(G.rd(k).close.reindex(x.index).ffill() for k in("^VIX","^IRX")); f=G.feats(x.open,x.high,x.low,x.close,v)
        for n in (10,20,50): f[f"sma{n}"]=f.c.rolling(n).mean()
        for n in (10,20): f[f"hh{n}"]=f.c.rolling(n).max(); f[f"ll{n}"]=f.c.rolling(n).min()
        s=np.log(f.c).diff(); f["z3"]=s.rolling(3).sum()/(f.rv20/252**.5*3**.5); f["z5"]=s.rolling(5).sum()/(f.rv20/252**.5*5**.5); f["dn3"]=((s<0)&(s.shift(1)<0)&(s.shift(2)<0)); f["up3"]=((s>0)&(s.shift(1)>0)&(s.shift(2)>0)); f["r1"]=s
        f["vr"]=f.vix/f.vix.rolling(60).mean()
        if etf: f=f.join(G.rd(etf).close.rename("px"),how="inner")
        else: f["px"]=G.synth3(f.c,r.fillna(0)/100)
        out.append(G.cut(f,a,b))
    return out
SIG={"rsi2<5":lambda f:f.rsi2<5,"rsi2<10":lambda f:f.rsi2<10,"rsi2<20":lambda f:f.rsi2<20,"ibs<.1":lambda f:f.ibs<.1,"ibs<.2":lambda f:f.ibs<.2,"z3<-1.25":lambda f:f.z3<-1.25,"z5<-1.5":lambda f:f.z5<-1.5,"dn3":lambda f:f.dn3,"ll10":lambda f:f.c<=f.ll10,"ll20":lambda f:f.c<=f.ll20,
"rsi2>95":lambda f:f.rsi2>95,"rsi2>90":lambda f:f.rsi2>90,"rsi2>80":lambda f:f.rsi2>80,"ibs>.9":lambda f:f.ibs>.9,"ibs>.8":lambda f:f.ibs>.8,"z3>1.25":lambda f:f.z3>1.25,"z5>1.5":lambda f:f.z5>1.5,"up3":lambda f:f.up3,"hh10":lambda f:f.c>=f.hh10,"hh20":lambda f:f.c>=f.hh20,"any":lambda f:f.c>0}
REG={"all":lambda f:f.c>0,"vix<15":lambda f:f.vix<15,"vix<20":lambda f:f.vix<20,"vix>20":lambda f:f.vix>20,"vix>25":lambda f:f.vix>25,"vix>30":lambda f:f.vix>30,"up200":lambda f:f.c>f.sma200,"dn200":lambda f:f.c<f.sma200,"up50":lambda f:f.c>f.sma50,"dn50":lambda f:f.c<f.sma50,"dd<-30":lambda f:f.dd<-.3,"rv<.35":lambda f:f.rv20<.35,"rv>.5":lambda f:f.rv20>.5,"vr>1.2":lambda f:f.vr>1.2,"vr<.9":lambda f:f.vr<.9,
"up200&vix>20":lambda f:(f.c>f.sma200)&(f.vix>20),"dn200&vix>20":lambda f:(f.c<f.sma200)&(f.vix>20),"dn200&vix>25":lambda f:(f.c<f.sma200)&(f.vix>25),"dn200&up20":lambda f:(f.c<f.sma200)&(f.c>f.sma20),"up200&dn50":lambda f:(f.c>f.sma200)&(f.c<f.sma50),"up200&rv<.35":lambda f:(f.c>f.sma200)&(f.rv20<.35),"dn200&rv>.5":lambda f:(f.c<f.sma200)&(f.rv20>.5)}
EXL={"rsi>50":(lambda f:f.rsi2>50,10),"rsi>70":(lambda f:f.rsi2>70,10),">sma5":(lambda f:f.c>f.sma5,10),"up":(lambda f:f.r1>0,10),"h1":(None,1),"h3":(None,3),"h5":(None,5),"h10":(None,10),"h20":(None,20),"<sma50":(lambda f:f.c<f.sma50,10**6),"<sma200":(lambda f:f.c<f.sma200,10**6)}
EXS={"rsi<50":(lambda f:f.rsi2<50,10),"rsi<30":(lambda f:f.rsi2<30,10),"<sma5":(lambda f:f.c<f.sma5,10),"dn":(lambda f:f.r1<0,10),"h1":(None,1),"h3":(None,3),"h5":(None,5),"h10":(None,10),"h20":(None,20),">sma20":(lambda f:f.c>f.sma20,10**6),">sma50":(lambda f:f.c>f.sma50,10**6)}
def nxt(m,strict):
    n=len(m); a=np.full(n+1,n,int); 
    for i in range(n-1,-1,-1): a[i]=i if m[i] else a[i+1]
    return a[1:] if strict else a[:n]
def prep(f):
    b=lambda s:s.fillna(False).to_numpy(bool); n=len(f)
    return dict(px=f.px.to_numpy(float),day=f.index.to_numpy().astype("datetime64[D]").astype(int),sig={k:b(v(f)) for k,v in SIG.items()},reg={k:b(v(f)) for k,v in REG.items()},xl={k:(nxt(b(v[0](f)),True) if v[0] else np.full(n,n),v[1]) for k,v in EXL.items()},xs={k:(nxt(b(v[0](f)),True) if v[0] else np.full(n,n),v[1]) for k,v in EXS.items()})
def trades(P,e,nx,mh,side,shift=0):
    px,day=P["px"],P["day"]; n=len(px); en=nxt(e,False); I=[];J=[]; i=0
    while i<n-1:
        i=en[i]
        if i>=n-1: break
        j=min(nx[i],i+mh,n-1); I.append(i);J.append(j); i=j
    I=np.array(I,int);J=np.array(J,int)
    if shift: a,b=(I+shift)%n,(I+shift)%n+(J-I); ok=b<n; I,J=a[ok],b[ok]
    return I,side*(px[J]/px[I]-1)-(G.FUND_DAY*(day[J]-day[I]) if side>0 else 0)-.0014
def pf(x):
    l=-x[x<0].sum(); return x[x>0].sum()/l if l>0 else 99.
def scan(PP,shifts=(0,0)):
    out=[]
    for s in SIG:
        for r in REG:
            for side,ex in ((1,"xl"),(-1,"xs")):
                for x in PP[0][ex]:
                    R=[]
                    for P,k in zip(PP,shifts):
                        nx,mh=P[ex][x]; I,v=trades(P,P["sig"][s]&P["reg"][r],nx,mh,side,k); R.append((I,v))
                    out.append((s,r,side,x,R))
    return out
if __name__=="__main__":
    FR=frames(); PP=[prep(f) for f in FR]; mode=sys.argv[1]
    if mode=="real":
        res=scan(PP); rows=[]
        for s,r,side,x,R in res:
            (a,u),(b,v)=R
            if len(u)<30 or len(v)<30: continue
            q=[u[:0]]*4; ya=FR[0].index.year.to_numpy()[a]; yb=FR[1].index.year.to_numpy()[b]
            q=[u[ya<=2002],u[ya>2002],v[yb<=2018],v[yb>2018]]
            w=np.r_[u,v]; rows.append((s,r,side,x,len(u),pf(u),len(v),pf(v),w.mean()/w.std()*len(w)**.5,min(pf(z) if len(z)>=8 else 9 for z in q)))
        d=pd.DataFrame(rows,columns="sig reg side exit n_old pf_old n_new pf_new t minq".split()); d["m"]=d[["pf_old","pf_new"]].min(axis=1)
        d.to_pickle(os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","scan_real.pkl"))
        print("configs with n>=30 in both eras:",len(d)," PF>=2 both:",(d.m>=2).sum()," PF>=1.75 both:",(d.m>=1.75).sum()," PF>=1.5 both:",(d.m>=1.5).sum())
        for sd in (1,-1): print("side",sd,"PF>=2 both:",((d.m>=2)&(d.side==sd)).sum(),"PF>=1.5 both:",((d.m>=1.5)&(d.side==sd)).sum())
        print(d.sort_values("m",ascending=False).head(45).round(2).to_string(index=False))
    else:
        rng=np.random.default_rng(int(sys.argv[2])); reps=int(sys.argv[3])
        for _ in range(reps):
            sh=[int(rng.integers(100,len(P["px"])-100)) for P in PP]; c2=c15=c175=nn=0; best=0; bt=0; s2=0
            for s,r,side,x,R in scan(PP,sh):
                u,v=R[0][1],R[1][1]
                if len(u)<30 or len(v)<30: continue
                nn+=1; a,b=pf(u),pf(v); m=min(a,b); c2+=m>=2; c15+=m>=1.5; c175+=m>=1.75; best=max(best,m); s2+=(m>=2)&(side<0)
                w=np.r_[u,v]; bt=max(bt,w.mean()/w.std()*len(w)**.5)
            print("null",nn,c2,c175,c15,round(best,2),round(bt,2),s2,flush=True)
