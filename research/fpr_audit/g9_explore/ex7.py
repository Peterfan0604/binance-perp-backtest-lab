from dl import *
d=load(); px=d.close.to_numpy(); D=np.array(d.index); yrs=(pd.Timestamp(D[-1])-pd.Timestamp(D[0])).days/365.25
A=lambda s: np.asarray(s.fillna(False),bool); F=lambda e,x,s=1,**k: sim(px,A(e),A(x),s,dates=D,**k)
v=d.vix; vm10=v.rolling(10).mean(); vmax=v.rolling(20).max(); dd=d.x/d.x.rolling(126).max()-1
print("S4: calm uptrend (vol-drag threshold) neighbours")
for a in (150,200):
    s=d.sma150 if a==150 else d.sma200
    for q in (.30,.35,.40): rep(f"x>SMA{a} & rv20<{q}; exit x<SMA or rv20>{q+.05:.2f}",F((d.x>s)&(d.rv20<q),(d.x<s)|(d.rv20>q+.05)),yrs)
rep("x>SMA200 & vix<20; exit x<SMA200 or vix>25",F((d.x>d.sma200)&(v<20),(d.x<d.sma200)|(v>25)),yrs)
rep("x>SMA200&x>SMA50 & rv<.35; exit x<SMA50 or rv>.4",F((d.x>d.sma200)&(d.x>d.sma50)&(d.rv20<.35),(d.x<d.sma50)|(d.rv20>.40)),yrs)
print("post-panic drift: VIX was >25/30 in last 20d and has fallen below its 10d mean")
for hi in (25,30,35):
    for h in (5,10,20): rep(f"vmax20>{hi} & vix<ma10 & x>SMA10; hold {h}",F((vmax>hi)&(v<vm10)&(d.x>d.sma10),d.x>1e9,maxhold=h),yrs)
rep("vmax20>30 & x>SMA20 ; exit x<SMA20",F((vmax>30)&(d.x>d.sma20),d.x<d.sma20),yrs)
rep("drawdown>25% then x>SMA50 ; exit x<SMA50",F((dd.rolling(20).min()<-.25)&(d.x>d.sma50),d.x<d.sma50),yrs)
print("turn of month: last trading day close -> 3rd trading day close")
m=pd.Series(D).str[:7]; last=(m!=m.shift(-1)).to_numpy(); last[-1]=False
rep("TOM hold3",sim(px,last,np.zeros(len(d),bool),1,maxhold=3,dates=D),yrs)
rep("TOM hold3 & vix>20",sim(px,last&A(v>20),np.zeros(len(d),bool),1,maxhold=3,dates=D),yrs)
print("short ideas"); 
rep("S x<SMA50, 1st close>SMA20 fails: ibs<.2 & x<SMA200 & vix<20",F((d.ibs<.2)&(d.x<d.sma200)&(v<20),d.rsi2>50,-1,maxhold=10),yrs)
rep("S x crosses below SMA50 & rv20>.35; exit x>SMA20",F((d.x<d.sma50)&(d.x.shift(1)>=d.sma50.shift(1))&(d.rv20>.35),d.x>d.sma20,-1),yrs)
rep("S vix rising: vix>20&vix>1.2ma10 ; exit rsi2<20",F((v>20)&(v>1.2*vm10)&(d.rsi2>50),d.rsi2<20,-1,maxhold=10),yrs)
