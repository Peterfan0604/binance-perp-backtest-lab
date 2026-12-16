import pandas as pd, numpy as np
import vg7_intraday as V
NY=V.NY
days=V.build_days()
etf=V.load_etf()
E=etf[etf.hm.isin(V.HM)].pivot(index='day',columns='hm',values='close')
rows=[]
for r in days:
    if r['venue']!='perp' or r['kind']!='full': continue
    utc=pd.to_datetime(r['ts'][0],unit='s',utc=True)
    if r['day'] in E.index:
        e=E.loc[r['day']].reindex(V.HM).values
        rel=np.abs(r['c']/e-1)
        sh=np.abs(r['c'][:-1]/e[1:]-1)
        rows.append((r['day'],utc.strftime('%H:%M'),np.nanmedian(rel),np.nanmedian(sh)))
A=pd.DataFrame(rows,columns=['day','perp_0930_UTC','中位|永續-ETF|同時段','中位|錯一小時|'])
print(A[(A.day>='2026-10-27')&(A.day<='2026-11-06')].to_string(index=False))
print('\n全部永續日：同時段差中位數之中位 =',A.iloc[:,2].median(),' 錯一小時 =',A.iloc[:,3].median(), ' 同時段差>1% 的天數',(A.iloc[:,2]>0.01).sum())
print('09:30 對應 UTC 分布:',A.groupby(A.day<'2026-11-01').perp_0930_UTC.value_counts().to_dict())
k=V.load_perp15()
for d in ['2026-11-27']:
    t13=int(pd.Timestamp(d+' 13:00',tz=NY).timestamp())
    print('\n半日市',d,'永續 12:45 棒收盤(13:00 價)=',k.loc[t13-900].close,' ETF 日線收盤=',float(pd.read_csv('spot_cache/soxl/yf_SOXL_1d.csv').assign(day=lambda x:pd.to_datetime(x.ts,unit='s',utc=True).dt.tz_convert(NY).dt.strftime('%Y-%m-%d')).set_index('day').close[d]))
print('永續段 I 類可交易日 =',sum(1 for r in days if r['venue']=='perp' and r['kind']=='full'),'(報告 perp_days=146)')
print('永續段被排除日:',[(r['day'],r['kind']) for r in days if r['venue']=='perp' and r['kind']!='full'])
