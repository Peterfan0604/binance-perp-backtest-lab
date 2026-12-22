from dl import *
d=load(); px=d.close.to_numpy(); op=d.open.to_numpy(); D=d.index; yrs=(pd.Timestamp(D[-1])-pd.Timestamp(D[0])).days/365.25
A=lambda s: np.asarray(s.fillna(False),bool)
def st(t): 
    x=(t.gross-t.fund-COST).to_numpy(); return f"{pf(x):5.2f}/{x.mean()/x.std():+.2f}/{len(x):3d}"
rows=[]
exits={"SMA5":d.x>d.sma5,"SMA10":d.x>d.sma10,"rsi>50":d.rsi2>50,"rsi>70":d.rsi2>70}
print("cells = PF / SNR / n.   rows VIX threshold, columns RSI2 threshold; exit rule fixed per table, max hold 10")
for en,ex in exits.items():
    print("\nexit",en); print("VIX>   "+"  ".join(f"rsi2<{r:<9d}" for r in (3,5,10,15,20,30)))
    for v in (0,15,18,20,22,25,28,30):
        print(f"{v:4d}  ","  ".join(st(sim(px,A((d.rsi2<r)&(d.vix>v)),A(ex),1,maxhold=10,dates=D)) for r in (3,5,10,15,20,30)))
print("\nfixed holding, rsi2<10: rows VIX, cols hold days")
for v in (0,15,18,20,22,25,28,30):
    print(f"{v:4d}  ","  ".join(st(sim(px,A((d.rsi2<10)&(d.vix>v)),np.zeros(len(d),bool),1,maxhold=h,dates=D)) for h in (1,2,3,5,7,10,15,20)))
sig=A(d.rsi2<10); on=op[1:]/px[:-1]-1; intr=px/op-1
for nm,m in (("rsi2<10 all",sig),("rsi2<10 & VIX>20",sig&A(d.vix>20)),("rsi2<10 & VIX<=20",sig&A(d.vix<=20)),("all days",np.ones(len(d),bool))):
    i=np.where(m)[0]; i=i[i<len(d)-6]
    print(f"{nm:20s} n={len(i)} "+" | ".join(f"D+{k}: on {np.mean(on[i+k-1]):+.2%} (SNR {np.mean(on[i+k-1])/np.std(on[i+k-1]):+.2f}) day {np.mean(intr[i+k]):+.2%} ({np.mean(intr[i+k])/np.std(intr[i+k]):+.2f})" for k in (1,2,3)))
