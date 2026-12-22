from dl import *
d=load(); px=d.close.to_numpy(); D=np.array(d.index); yrs=(pd.Timestamp(D[-1])-pd.Timestamp(D[0])).days/365.25
A=lambda s: np.asarray(s.fillna(False),bool)
def st(t): 
    x=(t.gross-t.fund-COST).to_numpy(); return f"{pf(x):5.2f}/{x.mean()/x.std():+.2f}/{len(x):3d}"
print("PF/SNR/n  exit rsi2>50, max10.  rows VIX, cols IBS threshold")
cols=(.05,.1,.15,.2,.25,.3,.4,.5)
print("VIX>   "+"  ".join(f"ibs<{c:<11}" for c in cols))
for v in (0,12,15,18,20,22,25,30): print(f"{v:4d}  ","  ".join(st(sim(px,A((d.ibs<c)&(d.vix>v)),A(d.rsi2>50),1,maxhold=10,dates=D)) for c in cols))
print("VIX in band: "); 
for a,b in ((0,13),(13,16),(16,20),(20,25),(25,30),(30,90)): print(f"  {a}-{b}: ","  ".join(st(sim(px,A((d.ibs<c)&(d.vix>a)&(d.vix<=b)),A(d.rsi2>50),1,maxhold=10,dates=D)) for c in (.1,.2,.3)))
print("\nexit rules for ibs<.2 & VIX>20")
E=A((d.ibs<.2)&(d.vix>20))
for nm,x,mh in (("rsi2>50",d.rsi2>50,10),("rsi2>30",d.rsi2>30,10),("rsi2>70",d.rsi2>70,10),("rsi2>90",d.rsi2>90,10),("ibs>.5",d.ibs>.5,10),("ibs>.8",d.ibs>.8,10),("up close",d.x>d.x.shift(1),10),(">SMA5",d.x>d.sma5,10),(">SMA10",d.x>d.sma10,15),(">SMA20",d.x>d.sma20,20),("hold1",d.x>1e9,1),("hold2",d.x>1e9,2),("hold3",d.x>1e9,3),("hold5",d.x>1e9,5),("hold10",d.x>1e9,10)):
    rep("exit "+nm,sim(px,E,A(x),1,maxhold=mh,dates=D),yrs)
print("\nadd trend state"); 
for nm,c in (("up200",d.x>d.sma200),("down200",d.x<=d.sma200),("up50",d.x>d.sma50),("down50",d.x<=d.sma50)): rep("ibs<.2 vix>20 & "+nm,sim(px,A((d.ibs<.2)&(d.vix>20)&c),A(d.rsi2>50),1,maxhold=10,dates=D),yrs)
print("\nmirror short: close near HIGH, exit rsi2<50")
for v in (0,20,25,30):
    for c in (.8,.9): rep(f"S ibs>{c} vix>{v}",sim(px,A((d.ibs>c)&(d.vix>v)),A(d.rsi2<50),-1,maxhold=10,dates=D),yrs)
print("\nIBS on SOXL's own range instead of SOXX, and combined with day return sign")
own=(d.close-d.low)/(d.high-d.low)
rep("own SOXL ibs<.2 vix>20",sim(px,A((own<.2)&(d.vix>20)),A(d.rsi2>50),1,maxhold=10,dates=D),yrs)
r1=d.x/d.x.shift(1)-1
for nm,c in (("day ret<0",r1<0),("day ret<-1%",r1<-.01),("day ret<-2%",r1<-.02),("day ret<-3%",r1<-.03),("day ret>=-1%",r1>=-.01)): rep("ibs<.2 vix>20 & "+nm,sim(px,A((d.ibs<.2)&(d.vix>20)&c),A(d.rsi2>50),1,maxhold=10,dates=D),yrs)
rep("only day ret<-2% & vix>20 (no ibs)",sim(px,A((d.vix>20)&(r1<-.02)),A(d.rsi2>50),1,maxhold=10,dates=D),yrs)
rep("only day ret<-3% & vix>20 (no ibs)",sim(px,A((d.vix>20)&(r1<-.03)),A(d.rsi2>50),1,maxhold=10,dates=D),yrs)
rep("only vix>20 (every day)",sim(px,A(d.vix>20),A(d.rsi2>50),1,maxhold=10,dates=D),yrs)
