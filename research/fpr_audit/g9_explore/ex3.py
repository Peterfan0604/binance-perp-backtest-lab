from dl import *
d=load(); px=d.close.to_numpy(); op=d.open.to_numpy(); D=np.array(d.index); yrs=(pd.Timestamp(D[-1])-pd.Timestamp(D[0])).days/365.25
A=lambda s: np.asarray(s.fillna(False),bool)
t=sim(px,A((d.rsi2<10)&(d.vix>20)),A(d.rsi2>50),1,maxhold=10,dates=D); t["net"]=t.gross-t.fund-COST
t["vix"]=d.vix.to_numpy()[t.i]; t["up"]=(d.x>d.sma200).to_numpy()[t.i]; t["lowx"]=[px[a+1:b+1].min()/px[a]-1 for a,b in zip(t.i,t.j)]
lo=d.low.to_numpy(); t["mae"]=[lo[a+1:b+1].min()/px[a]-1 for a,b in zip(t.i,t.j)]
t["entry"]=D[t.i]; t["exit"]=D[t.j]
print(t[["entry","exit","vix","up","net","mae"]].round(3).to_string())
print("by trend state:"); 
for u,g in t.groupby("up"): x=g.net.to_numpy(); print(u,len(x),"PF",round(pf(x),2),"SNR",round(x.mean()/x.std(),2))
print("by year:",{int(y):(len(g),round(pf(g.net.to_numpy()),2),round(g.net.sum(),2)) for y,g in t.groupby(t.d0.dt.year)})
print("\nVIX 2026 by month:", d[d.index>="2026-01"].groupby(pd.Series(d.index[d.index>="2026-01"]).str[:7].to_numpy()).vix.agg(["min","mean","max"]).round(1).to_string())
