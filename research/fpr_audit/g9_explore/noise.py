import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab3 as G, soxl_lab4 as M, soxl_lab as L, qr_data
fr=M.frames(); f=fr[1]; full=G.rd("SOXX").close; full=full[full.index<=f.index[-1]]; n=len(full); r=full.to_numpy(); rng=np.random.default_rng(int(sys.argv[1])); out={"C":[], "R":[]}
s=pd.Series(r); d=s.diff(); up=d.clip(lower=0).ewm(alpha=.5,adjust=False).mean().to_numpy(); dn=(-d.clip(upper=0)).ewm(alpha=.5,adjust=False).mean().to_numpy()
S4=s.rolling(4).sum().shift(1).to_numpy(); S199=s.rolling(199).sum().shift(1).to_numpy(); lr=np.log(s).diff(); 
A19=lr.rolling(19).sum().shift(1).to_numpy(); Q19=(lr**2).rolling(19).sum().shift(1).to_numpy(); p1=s.shift(1).to_numpy(); p3=s.shift(3).to_numpy(); u1=np.r_[np.nan,up[:-1]]; d1=np.r_[np.nan,dn[:-1]]
loc=full.index.get_indexer(f.index); px0=f.px.to_numpy()
for _ in range(int(sys.argv[2])):
    c=r*(1+rng.normal(0,.0022,n)); ch=c-p1; U=.5*np.clip(ch,0,None)+.5*u1; D=.5*np.clip(-ch,0,None)+.5*d1; rsi=100-100/(1+U/np.maximum(D,1e-12)); s5=(S4+c)/5; s200=(S199+c)/200; x=np.log(c/p1); var=(Q19+x*x-(A19+x)**2/20)/19; z=np.log(c/p3)/np.sqrt(3*var)
    g=pd.DataFrame(dict(c=c,rsi2=rsi,sma5=s5,sma200=s200,z3=z),index=full.index).iloc[loc]; px=px0*(1+rng.normal(.0011,.0020,len(px0)))
    for k,key in (("C",M.C),("R",M.R)):
        v=[]
        for sd,e,xx,mh in M.legs(g,key):
            I,J=M.fast(g,e,xx,mh,sd); dd=(g.index[J]-g.index[I]).days.to_numpy(); v.append(sd*(px[J]/px[I]-1)-G.FUND_DAY*dd*(sd>0)-L.COST["base"])
        out[k].append(L.pf(np.concatenate(v)))
for k,v in out.items(): v=np.array(v); print(f"{k} 執行誤差模擬 {len(v)} 次: 中位 PF {np.median(v):.2f} 10–90% {np.quantile(v,.1):.2f}–{np.quantile(v,.9):.2f} ≥2 {np.mean(v>=2):.0%}")
