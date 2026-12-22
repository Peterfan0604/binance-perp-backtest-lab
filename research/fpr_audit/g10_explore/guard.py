import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab as L, soxl_lab3 as G, soxl_lab5 as Z
fr=Z.frames(); fr[0]=fr[0][fr[0].index>="1995-06-01"]; W=[Z.core(f)[0] for f in fr]
V=pd.read_csv(os.path.join(G.DIR,"fred_VXOCLS.csv"),parse_dates=["day"]).set_index("day").close; C=["INTC","AMD","TXN","AMAT","ADI","KLAC","MU","LRCX","TER"]; D={c:G.rd(c) for c in C}; idx=D["INTC"].index; idx=idx[(idx>="1980-01-01")&(idx<="1995-06-01")]
ser=lambda col: pd.DataFrame({c:(D[c][col]/D[c].close.shift(1)-1).reindex(idx) for c in C}).clip(-.6,1).mean(axis=1)
rc=ser("close").fillna(0); c=(1+rc).cumprod(); h,l=np.maximum(c.shift(1)*(1+ser("high")),c).fillna(c),np.minimum(c.shift(1)*(1+ser("low")),c).fillna(c)
def crash(c,h,l):
    f=Z.indicators(h,l,c,V.reindex(c.index).ffill().fillna(10)); f["px"]=G.synth3(c,G.rd("^IRX").close.reindex(c.index,method="ffill")/100); f["lo"],f["hi"]=(f.px.shift(1)*(1+3*(q/c.shift(1)-1)) for q in (l,h)); return G.cut(f,"1986-01-02","1989-12-29")
y=G.rd("^GSPC"); y=y[y.index<="1995-06-01"]; CR={"半導體":crash(c,h,l),"標普":crash(y.close,y.high,y.low)}; CW={k:Z.core(f)[0] for k,f in CR.items()}
def acct(f,w,cap=9.,stop=None,slip=.01,band=.25,cost=Z.C1):
    r,d=Z.market(f); p=f.px.shift(1).to_numpy(); lo,hi=f.lo.to_numpy()/p-1,f.hi.to_numpy()/p-1; w=np.clip(w,-cap,cap); hh=0.; x=np.zeros(len(w)); H=np.zeros(len(w)); n=0
    for t in range(len(w)):
        g=hh*r[t]-max(hh,0)*Z.FUND*d[t]
        if stop and hh and t and ((hh>0 and lo[t]<=-stop) or (hh<0 and hi[t]>=stop)):
            g=-abs(hh)*(stop+slip)-max(hh,0)*Z.FUND*d[t]-abs(hh)*cost; hh=0.; n+=1
        else: hh*=1+r[t]
        if Z.moves(hh,w[t],band): g-=abs(w[t]-hh)*cost; hh=w[t]
        x[t]=g; H[t]=hh
    return x,H,n
def line(nm,**k):
    o=[]; xs=[]; ns=0
    for f,w in zip(fr,W): x,H,n=acct(f,w,**k); xs.append(x); ns+=n; q=Z.rate(x); o.append(f"S{q['sharpe']:+.2f} MAR{q['mar']:+.2f} 回撤{q['mdd']:.0%}")
    t=Z.rate(np.concatenate(xs)); z=[]
    for kk,f in CR.items(): x,H,n=acct(f,CW[kk],**k); s=pd.Series(x,index=f.index); z.append(f"{kk} 10/19 {s['1987-10-19']:+.1%}、10/12–23 {s['1987-10-12':'1987-10-23'].sum():+.1%}")
    print(f"{nm:26s} {o[0]} | {o[1]} | 合計 S{t['sharpe']:+.2f} MAR{t['mar']:+.2f} 年化{t['ann']:+.1%} 停損{ns}次 || 1987:"+";".join(z))
line("無保護")
for c_ in (.6,.5,.4,.3,.25): line(f"上限 {c_:.0%}",cap=c_)
for s_ in (.3,.25,.2,.15,.12,.1): line(f"單日停損 {s_:.0%}(滑價1%)",stop=s_)
line("單日停損 20%(滑價5%)",stop=.2,slip=.05)
for c_ in (.4,.3): 
    for s_ in (.25,.2): line(f"上限 {c_:.0%} + 停損 {s_:.0%}",cap=c_,stop=s_)
print("歷史目標部位絕對值分布(有部位時):",np.round(np.quantile(np.abs(np.concatenate(W))[np.abs(np.concatenate(W))>0],[.5,.9,.99,1]),2))
print("SOXL 單日盤中最低 ≤ −20% 的日子:",[str(i.date()) for i in fr[1].index[(fr[1].lo/fr[1].px.shift(1)-1<=-.20).to_numpy()]])
