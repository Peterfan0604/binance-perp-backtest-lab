import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, itertools, soxl_lab3 as G, soxl_lab4 as M, soxl_lab as L
fr=M.frames(); n0=len(fr[0]); f=fr[1]; P=lambda v:round(float(L.pf(np.asarray(v))),2)
B={"C":M.book(fr,M.C),"R":M.book(fr,M.R)}
for k,b in B.items():
    x=b[b.i>=n0]; y=x.day.dt.year; v=x.net; s=np.sort(v.to_numpy())
    print(f"== {k} 2010-2026"," 分期:",{f"{a}-{z}":(P(v[(y>=a)&(y<=z)]),int(((y>=a)&(y<=z)).sum())) for a,z in((2010,2014),(2015,2019),(2020,2026))},"2015+",P(v[y>=2015]),"2018+",P(v[y>=2018]),"| 2015+ 多",P(v[(y>=2015)&(x.side>0)]),"空",P(v[(y>=2015)&(x.side<0)]))
    lo=next(c for c in np.arange(0,.03,.0001) if L.pf(v-c)<2); print("   再多多少來回成本會跌破 2: %.2f%%"%(lo*100)," 去掉最好 2 筆",P(s[:-2])," 5 筆",P(s[:-5]))
def rule(f,osc,thr,ma,ex):
    c=f.c; S=FULL[id(f)][0].rolling(ma).mean().reindex(f.index); E=FULL[id(f)][0].rolling(ex).mean().reindex(f.index)
    if osc=="rsi": a,b=f.rsi2<thr,f.rsi2>100-thr
    else: a,b=f.z3<-thr,f.z3>thr
    out=[]
    for s,e,x in ((1,(c>S)&a,c>E),(-1,(c<S)&b,c<E)):
        I,J=M.fast(f,e,x,10,s); px=f.px.to_numpy(); d=(f.index[J]-f.index[I]).days.to_numpy(); out.append(s*(px[J]/px[I]-1)-G.FUND_DAY*d*(s>0)-L.COST["base"])
    return np.concatenate(out)
FULL={id(fr[0]):(G.rd("^SOX").close,),id(fr[1]):(G.rd("SOXX").close,)}
print("\n核對:",P(rule(f,"rsi",5,200,5)),P(rule(f,"z",1.25,200,5)))
print("C 門檻(2010-26):",{t:P(rule(f,"rsi",t,200,5)) for t in(3,4,4.5,5,5.5,6,7,8,10)}," 出場均線:",{e:P(rule(f,"rsi",5,200,e)) for e in(3,4,5,6,7,8,10)})
print("R 門檻(2010-26):",{t:P(rule(f,"z",t,200,5)) for t in(1,1.1,1.2,1.25,1.3,1.4,1.5,1.75)}," 出場均線:",{e:P(rule(f,"z",1.25,200,e)) for e in(3,4,5,6,7,8,10)})
for nm,osc,T in (("C","rsi",(4,5,6)),("R","z",(1.1,1.25,1.4))):
    for lab,g in (("1994-2010",fr[0]),("2010-2026",fr[1])):
        c=np.array([L.pf(rule(g,osc,t,m,e)) for t in T for m in(150,200,250) for e in(4,5,6)]); print(f"{nm} 緊鄰 27 格 {lab}: 中位 {np.median(c):.2f} 最低 {c.min():.2f} 最高 {c.max():.2f} ≥2 的格數 {(c>=2).sum()}/27")
for nm,osc,T in (("C","rsi",(3,5,7,10)),("R","z",(.9,1.1,1.25,1.4,1.6))):
    for lab,g in (("1994-2010",fr[0]),("2010-2026",fr[1])):
        c=np.array([L.pf(rule(g,osc,t,m,e)) for t in T for m in(100,150,200,250) for e in(3,5,7,10)]); print(f"{nm} 較寬 {len(c)} 格 {lab}: 中位 {np.median(c):.2f} 10–90% {np.quantile(c,.1):.2f}–{np.quantile(c,.9):.2f} ≥2 {np.mean(c>=2):.0%}")
