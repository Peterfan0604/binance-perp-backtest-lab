from dl import *; from base import ny,V
k=pd.read_pickle(V+"klines_SOXLUSDT_1m.pkl"); ts=ny(k.open_time); k.index=ts
f=pd.read_pickle(V+"fundingRate_SOXLUSDT.pkl"); ft=f.calc_time.to_numpy(); fr=f.last_funding_rate.astype(float).to_numpy(); cs=np.r_[0,np.cumsum(fr)]
d=load("2026-05-15"); half={"2026-11-27"}
R=[]
for day in d.index:
    end=pd.Timestamp(day,tz="America/New_York")+pd.Timedelta(hours=13 if day in half else 16); st=pd.Timestamp(day,tz="America/New_York")+pd.Timedelta(minutes=570)
    g=k.loc[st:end-pd.Timedelta(minutes=2)]
    if len(g)<100: continue
    p=g.close.iloc[-1]; fill=k.close.get(end-pd.Timedelta(minutes=1),np.nan); R.append(dict(day=day,hi=g.high.max(),lo=g.low.min(),p=p,fill=fill,t=(end-pd.Timedelta(minutes=1)).value//10**6,after=k.close.get(end,np.nan)))
q=pd.DataFrame(R).set_index("day"); q["ibs"]=(q.p-q.lo)/(q.hi-q.lo); q["ibs_etf"]=d.ibs; q["vix"]=d.vix; q["rsi2"]=d.rsi2; q["off"]=d.close
print("days",len(q),"ibs perp vs etf corr",round(q.ibs.corr(q.ibs_etf),3),"signal agreement",round(((q.ibs<.2)==(q.ibs_etf<.2)).mean(),3))
def run(E,X,px,mh=10):
    i=0;T=[];n=len(px)
    while i<n-1:
        if not E[i]: i+=1; continue
        j=i+1
        while j<n-1 and not X[j] and j-i<mh: j+=1
        fu=cs[np.searchsorted(ft,q.t.iloc[j],"right")]-cs[np.searchsorted(ft,q.t.iloc[i],"right")]
        T.append((q.index[i],q.index[j],q.vix.iloc[i],q.ibs.iloc[i],px[j]/px[i]-1,fu)); i=j
    return pd.DataFrame(T,columns=["in","out","vix","ibs","gross","fund"])
for nm,E in (("ibs<.2 & vix>20",(q.ibs<.2)&(q.vix>20)),("ibs<.2 & vix>18",(q.ibs<.2)&(q.vix>18)),("ibs<.2 any vix",q.ibs<.2)):
    t=run(E.to_numpy(),(q.rsi2>50).to_numpy(),q.fill.to_numpy()); t["net"]=t.gross-t.fund-COST; t2=run(E.to_numpy(),(q.rsi2>50).to_numpy(),q.after.to_numpy()); n2=(t2.gross-t2.fund-COST)
    print(f"\n{nm}: n={len(t)} PF={pf(t.net.to_numpy()):.2f} mean={t.net.mean():+.2%} win={np.mean(t.net>0):.0%} | fill one minute later: PF={pf(n2.to_numpy()):.2f}")
    if len(t)<16: print(t.round(4).to_string())
