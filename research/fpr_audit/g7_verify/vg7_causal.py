import numpy as np, pandas as pd, json, sys
sys.path.insert(0,'.')
import soxl_lab as L, qr_core, qr_data
z=lambda a,b,s:0.0
d=L.load_daily(); etf,prp=L.load_intraday(d)
S={k:(etf[k]+prp[k] if k=='days' else np.concatenate([etf[k],prp[k]])) for k in etf}
n=len(S['days']); rng=np.random.default_rng(3)
for k in ('I1','I2','I3'):
    full=L.sim_intraday(S,k,z); bad=0
    for m in rng.integers(30,n-1,25):
        half=L.sim_intraday({a:b[:m] for a,b in S.items()},k,z)
        if not half[['row','slot','side','e','x']].reset_index(drop=True).equals(full[full.row<m][['row','slot','side','e','x']].reset_index(drop=True)): bad+=1
    bad2=0
    for m in rng.integers(30,n-1,25):
        B={a:(b.copy() if isinstance(b,np.ndarray) else b) for a,b in S.items()}
        f=np.exp(rng.normal(0,.05,(n-m,7)))
        for c in 'OHLC': B[c][m:]=B[c][m:]*f
        B['pc'][m:]=B['pc'][m:]*np.exp(rng.normal(0,.05,n-m))
        q=L.sim_intraday(B,k,z)
        if not q[q.row<m][['row','slot','side','e','x']].reset_index(drop=True).equals(full[full.row<m][['row','slot','side','e','x']].reset_index(drop=True)): bad2+=1
    print(f'{k}: 真實資料截斷 25 次不一致 {bad} 次；未來擾動 25 次不一致 {bad2} 次')
lanes={x['id']:x for x in json.load(open('research_out/stock_portfolio.json',encoding='utf-8'))['portfolio']}
df=pd.read_csv('spot_cache/soxl/kl_SOXLUSDT_1h_720d.csv')
for lid in ('SUPERTREND_SOXLUSDT_1h','EMA_CROSS_SOXLUSDT_1h'):
    sp=lanes[lid]; cfg=dict(qr_data.CONFIG,max_hold_bars=sp['max_hold_bars'],dead_zone_calendar=sp.get('dead_zone_calendar'),fill_model='taker')
    def bt(x):
        ls,ss=qr_core.signals_for_spec(sp,x)
        return pd.DataFrame(qr_core.backtest(x,ls,ss,qr_data.atr(x,14).values,qr_core.exit_params(sp),cfg,None,with_times=True))
    F=bt(df); bad=0
    for m in rng.integers(500,len(df)-1,15):
        h=bt(df.iloc[:m].reset_index(drop=True)); lastct=df.close_time.iloc[m-1]
        a=h[h.exit_time<lastct].reset_index(drop=True); b=F[F.exit_time<lastct].reset_index(drop=True).iloc[:len(a)]
        if not (len(a)==len(F[F.exit_time<lastct]) and np.allclose(a[['entry_time','exit_time','side','entry_px','exit_px']].values,b[['entry_time','exit_time','side','entry_px','exit_px']].values)): bad+=1
    last=F.iloc[-1]
    print(f'{lid}: 截斷 15 次不一致 {bad} 次；最後一筆 出場={pd.to_datetime(last.exit_time,unit="ms",utc=True)} 原因={last.reason}，資料最後一根收盤={pd.to_datetime(df.close_time.iloc[-1],unit="ms",utc=True)}')
