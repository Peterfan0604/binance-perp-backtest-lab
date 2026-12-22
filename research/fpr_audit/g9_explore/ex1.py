from dl import *
d=load(); px=d.close.to_numpy(); D=d.index; yrs=(pd.Timestamp(D[-1])-pd.Timestamp(D[0])).days/365.25
print(len(d),D[0],D[-1])
A=lambda s: np.asarray(s.fillna(False) if s.dtype==bool else s,bool)
print("== F1 trend with hysteresis (long)")
for n in (50,100,200):
    for b in (0,.02,.05):
        rep(f"L x>SMA{n}*(1+{b})",sim(px,A(d.x>d[f'sma{n}']*(1+b)),A(d.x<d[f'sma{n}']*(1-b)),1,dates=D),yrs)
print("== F2 + vol filter")
for n in (100,200):
    for v in (.25,.30,.35,.40):
        rep(f"L x>SMA{n} & rv20<{v} ; exit x<SMA or rv>{v+.05:.2f}",sim(px,A((d.x>d[f'sma{n}'])&(d.rv20<v)),A((d.x<d[f'sma{n}'])|(d.rv20>v+.05)),1,dates=D),yrs)
print("== F3 Donchian (long)")
for a,b in ((20,10),(50,20),(100,50),(250,100)):
    rep(f"L {a}d high, exit {b}d low",sim(px,A(d.x>=d[f'hh{a}']),A(d.x<=d[f'll{b}']),1,dates=D),yrs)
print("== F4 short")
for n in (50,100,200):
    rep(f"S x<SMA{n}",sim(px,A(d.x<d[f'sma{n}']),A(d.x>d[f'sma{n}']),-1,dates=D),yrs)
for a,b in ((20,10),(50,20),(100,50)):
    rep(f"S {a}d low, exit {b}d high",sim(px,A(d.x<=d[f'll{a}']),A(d.x>=d[f'hh{b}']),-1,dates=D),yrs)
for v in (.3,.4,.5):
    rep(f"S x<SMA50 & rv20>{v}",sim(px,A((d.x<d.sma50)&(d.rv20>v)),A((d.x>d.sma50)),-1,dates=D),yrs)
print("== F5/F7 mean reversion, long")
for nm,e,l,mh in (("rsi2<10 up200; exit>SMA5",(d.x>d.sma200)&(d.rsi2<10),d.x>d.sma5,10),("rsi2<5 up200; exit>SMA5",(d.x>d.sma200)&(d.rsi2<5),d.x>d.sma5,10),("rsi2<5 any; exit>SMA5",d.rsi2<5,d.x>d.sma5,10),
    ("rsi2<5 any; exit>SMA20 max20",d.rsi2<5,d.x>d.sma20,20),("m5<-10%; hold10",d.m5<-.10,d.x>1e9,10),("m5<-8%&vix>25; hold10",(d.m5<-.08)&(d.vix>25),d.x>1e9,10),("vix>30&rsi2<10;>SMA10",(d.vix>30)&(d.rsi2<10),d.x>d.sma10,15),("ibs<.15 up200; ibs>.8",(d.x>d.sma200)&(d.ibs<.15),d.ibs>.8,5)):
    rep("L "+nm,sim(px,A(e),A(l),1,maxhold=mh,dates=D),yrs)
print("== mean reversion, short")
for nm,e,l,mh in (("rsi2>90 dn200; exit<SMA5",(d.x<d.sma200)&(d.rsi2>90),d.x<d.sma5,10),("rsi2>95 dn200",(d.x<d.sma200)&(d.rsi2>95),d.x<d.sma5,10),("rsi2>95 any",d.rsi2>95,d.x<d.sma5,10)):
    rep("S "+nm,sim(px,A(e),A(l),-1,maxhold=mh,dates=D),yrs)
print("== F6 pullback entry + trend exit")
for nm,e,l in (("up200, rsi2<10 → exit x<SMA200",(d.x>d.sma200)&(d.rsi2<10),d.x<d.sma200),("up200&rv<.35, rsi2<10 → exit x<SMA100",(d.x>d.sma200)&(d.rv20<.35)&(d.rsi2<10),d.x<d.sma100),("up200,x<SMA20 → exit x<SMA200",(d.x>d.sma200)&(d.x<d.sma20),d.x<d.sma200)):
    rep("L "+nm,sim(px,A(e),A(l),1,dates=D),yrs)
