import pandas as pd, numpy as np, json, sys
from vg7_e2 import run, stats, dead
NY='America/New_York'
REG={'09:30','10:30','11:30','12:30','13:30','14:30','15:30'}
def load(clean=True, ct_mode='next', thr=0.05):
    d=pd.read_csv('spot_cache/soxl/yf_SOXL_1h_ext.csv')
    d['dt']=pd.to_datetime(d.ts,unit='s',utc=True).dt.tz_convert(NY)
    d['day']=d.dt.dt.strftime('%Y-%m-%d'); d['hm']=d.dt.dt.strftime('%H:%M')
    d=d[d.day<='2026-05-14'].reset_index(drop=True)
    if clean:
        ext=~d.hm.isin(REG)
        bh=d[['open','close']].max(axis=1); bl=d[['open','close']].min(axis=1)
        mh=ext&(d.high>bh*(1+thr)); ml=ext&(d.low<bl*(1-thr))
        d.loc[mh,'high']=bh[mh]; d.loc[ml,'low']=bl[ml]
    d['open_time']=d.ts*1000
    if ct_mode=='next':
        dur=np.where(d.hm.isin(['09:00','15:30']),1800,3600)
        d['close_time']=(d.ts+dur)*1000-1
    else:
        d['close_time']=(d.ts+3600)*1000-1
    return d
def fund(side,t0,t1):
    if side<0: return 0.0
    return 0.00013*(int((t1//1000)//28800)-int((t0//1000)//28800))
if __name__=='__main__':
    R=json.load(open('research_out/soxl_lab/regime_check.json',encoding='utf-8'))['E2']
    for ct in ('next','flat'):
        for clean,lab in ((True,'base'),(False,'raw_wicks')):
            d=load(clean,ct)
            dc=np.array([dead(t) for t in d.close_time]); do=np.array([dead(t) for t in d.open_time])
            T=run(d,dc,do)
            T['f']=[fund(s,a,b) for s,a,b in zip(T.side,T.t0,T.t1)]
            T['gross']=T.side*(T.xp/T.en-1)
            s=stats(T.gross-.0014-T.f)
            print(f'ct={ct} {lab:9s} 我 n={s["n"]} PF={s["pf"]:.6f} 總和={s["total"]:+.6f} | 報告 n={R[lab]["n"]} PF={R[lab]["pf"]:.6f} 總和={R[lab]["total"]:+.6f}')
            if clean:
                s2=stats(T.gross-.003-T.f); print(f'      stress 我 PF={s2["pf"]:.6f} | 報告 {R["stress"]["pf"]:.6f}')
                for sd,k in ((1,'long'),(-1,'short')):
                    q=stats((T.gross-.0014-T.f)[T.side==sd]); print(f'      {k} 我 n={q["n"]} PF={q["pf"]:.4f} | 報告 n={R[k]["n"]} PF={R[k]["pf"]:.4f}')
                T['half']=pd.to_datetime(T.t0,unit='ms',utc=True).dt.strftime('%Y')+np.where(pd.to_datetime(T.t0,unit='ms',utc=True).dt.month<=6,'H1','H2')
                for h,g in T.groupby('half'):
                    q=stats(g.gross-.0014-g.f); print(f'      {h} 我 n={q["n"]} PF={q["pf"]:.4f} | 報告 n={R["halves"].get(h,{}).get("n")} PF={R["halves"].get(h,{}).get("pf")}')
                if ct=='next': T.to_csv('fpr_audit/g7_verify/my_e2_regime.csv',index=False)
