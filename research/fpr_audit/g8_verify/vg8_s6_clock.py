from vg8_common import *
m=pd.read_pickle(D+'ndx_1m.pkl'); print(m.columns.tolist(),len(m)); print(m.head(2).to_string())
u=pd.to_datetime(m.open_time,unit='ms',utc=True); z=u.dt.tz_convert(NY); print(z.iloc[0],z.iloc[-1],'dup',m.open_time.duplicated().sum())
off_us=(z.dt.tz_localize(None)-u.dt.tz_localize(None)).dt.total_seconds()/3600
e=u.dt.tz_convert('Europe/Berlin'); off_eu=(e.dt.tz_localize(None)-u.dt.tz_localize(None)).dt.total_seconds()/3600
diff=off_eu-off_us; print('歐美時差(小時)計數',diff.value_counts().to_dict())
t=daily('TQQQ').set_index('day'); ref=(t.close/t.open-1)/3
c=pd.Series(m.close.values,index=pd.DatetimeIndex(z)).sort_index(); c=c[~c.index.duplicated(keep='last')]
days=pd.Index([x for x in ref.index if x>='2010-11-15'])
mis=pd.Series(diff.values!=6,index=z.dt.strftime('%Y-%m-%d')).groupby(level=0).any()
out={}
for sh in(-60,0,60):
    a=pd.DatetimeIndex([pd.Timestamp(x+' 09:30',tz=NY)+pd.Timedelta(minutes=sh-1) for x in days]); b=pd.DatetimeIndex([pd.Timestamp(x+' 16:00',tz=NY)+pd.Timedelta(minutes=sh-1) for x in days])
    pa=c.reindex(a,method='ffill',tolerance=pd.Timedelta('10min')).values; pb=c.reindex(b,method='ffill',tolerance=pd.Timedelta('20min')).values
    out[sh]=pd.Series(pb/pa-1,index=days)
O=pd.DataFrame(out); O['ref']=ref.reindex(days); O['mis']=mis.reindex(days).fillna(False).values; O['y']=[x[:4] for x in days]
rows=[]
for y,g in O.groupby('y'):
    for lab,q in(('錯開週',g[g.mis]),('其餘',g[~g.mis])):
        r={'y':y,'lab':lab,'n':len(q)}
        for sh in(-60,0,60):
            w=q[[sh,'ref']].dropna(); r[f'rmse{sh:+d}']=round(float(np.sqrt(((w[sh]-w.ref)**2).mean()))*1e4,1) if len(w)>3 else None
        rows.append(r)
print('RMSE(bp) 對 TQQQ/3：欄位 = 把 NDX 時鐘讀在 09:30+shift'); print(pd.DataFrame(rows).pivot(index='y',columns='lab',values=['n','rmse-60','rmse+0','rmse+60']).to_string())
