import sys,os,io,contextlib; sys.path.insert(0,os.getcwd())
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"lev.py"),encoding="utf-8").read(); a=src.index('print("== 實際歷史'); b=src.index("W,R,D=("); c=src.index('print("== 未來 5 年')
exec(src[:a]); exec(src[b:c])
print("== 未來 5 年、打 7 折、26 USDT 起:有沒有最低金額限制的差別")
for mode,nm,k in (("ideal","沒有最低金額限制",1),("round","湊到 5 USDT",1),("skip","不到 5 就放棄",1),("ideal","沒有最低金額限制",2),("round","湊到 5 USDT",2),("ideal","沒有最低金額限制",3),("round","湊到 5 USDT",3)):
    e,sk,ex=sim(W[i],R[i],D[i],E0,k,mode,cut); an,dd,S=stat(e,E0); print(f"  {k} 倍 {nm:10s}: 期末中位 {np.median(e[-1]):.1f} 年化中位 {np.median(an):+.1%} 回撤中位 {np.median(dd):.1%} S 中位 {np.median(S):.2f} 年化÷回撤中位 {np.median(an/np.maximum(dd,1e-9)):.2f}")
def iso(f,w,L,mmr=.02,band=.25):
    r,d=Z.market(f); lo,hi=Z.swing(f); th=1/L-mmr; h=c=0.; x=np.zeros(len(w)); H=np.zeros(len(w)); liq=0
    for t in range(len(w)):
        x[t]=-max(h,0)*Z.FUND*d[t]; A=abs(h); s=np.sign(h)
        if h and ((s>0 and A*(1+lo[t])/c-1<=-th) or (s<0 and A*(1+hi[t])/c-1>=th)): x[t]+=-c/L-s*(A-c); h=c=0.; liq+=1
        else: x[t]+=h*r[t]; h*=1+r[t]
        if Z.moves(h,w[t],band):
            n=abs(w[t]); A=abs(h); x[t]-=abs(w[t]-h)*Z.C1; c=n if w[t]*h<=0 else c*n/A if n<A else c+n-A; h=w[t]
        H[t]=h
    return x,H,liq
print("== 逐倉高槓桿(實際歷史、1 倍風險):強平次數與績效(1995–2010 | 2010–2026)")
for L in (1.0001,2,3,5,10,20):
    o=[]
    for f,(w,r,d,x0,H0) in zip(fr,P): x,H,q=iso(f,w,L); v=Z.rate(x); o.append(f"S{v['sharpe']:+.2f} 年化{v['ann']:+.1%} 回撤{v['mdd']:.0%} 比值{v['mar']:.2f} 強平{q}次")
    print(f"  逐倉 {L:.0f} 倍(逆向 {1/L-.02:.0%} 強平): "+" | ".join(o))
f=fr[1]; w=P[1][0]; hold=[]; c=None
print("核心持有期間 SOXL 相對平均進場價曾逆向超過 10% / 20% / 33% 的持倉段比例:",end=" ")
r,d=Z.market(f); lo,hi=Z.swing(f); h=c=0.; worst=0.; W_=[]
for t in range(len(w)):
    if h:
        A=abs(h); worst=max(worst,-(A*(1+lo[t])/c-1) if h>0 else A*(1+hi[t])/c-1); h*=1+r[t]
    if Z.moves(h,w[t],.25):
        n=abs(w[t]); A=abs(h)
        if h and w[t]*h<=0: W_.append(worst); worst=0.
        c=n if w[t]*h<=0 else c*n/A if n<A else c+n-A; h=w[t]
W_=np.array(W_); print(" / ".join(f"{np.mean(W_>=q):.0%}" for q in (.10,.20,.33)),f"(共 {len(W_)} 段)")
print("最大目標部位(占權益,1 倍):",f"{np.abs(P[0][0]).max():.0%} / {np.abs(P[1][0]).max():.0%}")
