from base import *
f=pd.read_pickle(V+"fundingRate_SOXLUSDT.pkl"); f["t"]=pd.to_datetime(f.calc_time,unit="ms",utc=True); r=f.last_funding_rate.astype(float)
print("funding: mean %.5f%% sd %.5f%% q01/q99 %.4f%%/%.4f%% min/max %.3f%%/%.3f%% interval"%(r.mean()*100,r.std()*100,r.quantile(.01)*100,r.quantile(.99)*100,r.min()*100,r.max()*100),f.funding_interval_hours.unique(), "share 0.01%%: %.0f%%"%(100*(abs(r-.0001)<1e-6).mean()))
print(f.assign(r=r).groupby(f.t.dt.strftime("%Y-%m")).r.agg(["mean","std","min","max"]).mul(100).round(4).to_string())
m=pd.read_pickle(V+"metrics_SOXLUSDT.pkl"); m["t"]=pd.to_datetime(m.create_time,utc=True); m=m.drop_duplicates("t").set_index("t").sort_index(); cols=[c for c in m.columns if c not in("create_time","symbol")]; m=m[cols].astype(float)
k=pd.read_pickle(V+"klines_SOXLUSDT_1m.pkl"); k.index=pd.to_datetime(k.open_time,unit="ms",utc=True); lp=np.log(k.close)
h=m.resample("1h").last(); lp=lp.resample("1h").last().reindex(h.index); 
ofi=((2*k.taker_buy_quote_volume-k.quote_volume).resample("1h").sum()/k.quote_volume.resample("1h").sum()).reindex(h.index)
S=pd.DataFrame({"oi_chg24":np.log(h.sum_open_interest).diff(24),"oi_chg4":np.log(h.sum_open_interest).diff(4),"ls_acct":np.log(h.count_long_short_ratio),"ls_acct_chg24":np.log(h.count_long_short_ratio).diff(24),"top_pos":np.log(h.sum_toptrader_long_short_ratio),"top_acct":np.log(h.count_toptrader_long_short_ratio),"top_minus_all":np.log(h.sum_toptrader_long_short_ratio)-np.log(h.count_long_short_ratio),"ofi1":ofi,"ofi4":ofi.rolling(4).mean(),"ofi24":ofi.rolling(24).mean(),"r1":lp.diff(),"r4":lp.diff(4),"r24":lp.diff(24),"r72":lp.diff(72)})
Z=(S-S.rolling(24*14,min_periods=24*5).mean())/S.rolling(24*14,min_periods=24*5).std()
print("\nSOXL hourly signals → forward return; corr, Newey-like t (n/h), 1st/2nd half corr")
for c in Z:
    out=[]
    for hh in (1,4,24,72):
        fwd=lp.shift(-hh)-lp; ok=Z[c].notna()&fwd.notna(); a,b=Z[c][ok].clip(-3,3),fwd[ok]; n=len(a); q=n//2; cr=np.corrcoef(a,b)[0,1]
        out.append(f"h{hh}: {cr:+.3f} (t{cr*np.sqrt(n/hh):+.1f}; {np.corrcoef(a[:q],b[:q])[0,1]:+.2f}/{np.corrcoef(a[q:],b[q:])[0,1]:+.2f})")
    print(f"{c:14s}"," ".join(out))
