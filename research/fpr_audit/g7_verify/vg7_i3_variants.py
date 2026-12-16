import pandas as pd, numpy as np, copy
import vg7_intraday as V
days=V.build_days()
dd=pd.read_csv('spot_cache/soxl/yf_SOXL_1d.csv'); dd['day']=pd.to_datetime(dd.ts,unit='s',utc=True).dt.tz_convert(V.NY).dt.strftime('%Y-%m-%d')
dc=dict(zip(dd.day,dd.close)); do=dict(zip(dd.day,dd.open))
def variant(use_daily_open):
    out=copy.deepcopy(days)
    for r in out:
        if r['venue']=='etf':
            r['close']=dc[r['day']]
            if use_daily_open and r['kind']=='full': r['o']=r['o'].copy(); r['o'][0]=do[r['day']]
    return out
if __name__=='__main__':
    for uo in (False,True):
        print('== ETF 前收=日線收盤, 開盤=', '日線' if uo else '小時線')
        a=V.run_i3(variant(uo)); V.report(a,'I3')
        if not uo: a.to_csv('fpr_audit/g7_verify/my_i3_dailyclose.csv',index=False)
