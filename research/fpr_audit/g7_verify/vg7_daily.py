import pandas as pd, numpy as np, json
from vg7_intraday import funding,stats,load_perp15,load_etf,NY
d=pd.read_csv('spot_cache/soxl/yf_SOXL_1d.csv')
d['day']=pd.to_datetime(d.ts,unit='s',utc=True).dt.tz_convert(NY).dt.strftime('%Y-%m-%d')
res=json.load(open('research_out/soxl_lab/results.json',encoding='utf-8'))
R=[s for s in res['strategies'] if s['name']=='D3'][0]
rows=[]
for i in range(len(d)-1):
    a=d.iloc[i]; b=d.iloc[i+1]
    t0=pd.Timestamp(a.day+' 16:00',tz=NY).timestamp(); t1=pd.Timestamp(b.day+' 09:30',tz=NY).timestamp()
    ev=funding('etf',1,t0,t1); ceil3=0.00013*3*round((t1-t0)/86400+0.27)
    rows.append((a.day,a.close,b.open,a.adjclose/a.close,b.adjclose/b.close,t0,t1,ev))
x=pd.DataFrame(rows,columns='day e x fa fb t0 t1 fund'.split())
x['gross']=x.x/x.e-1
x['gross_adj']=(x.x*x.fb)/(x.e*x.fa)-1
def cmp(m,t,lab): 
    ok=m['n']==t['n'] and abs(m['pf']-t['pf'])<1e-6 and abs(m['total']-t['total'])<1e-8
    print(f"{lab} 我 n={m['n']} PF={m['pf']:.6f} 總和={m['total']:+.6f} | 報告 n={t['n']} PF={t['pf']:.6f} 總和={t['total']:+.6f} {'一致' if ok else '差異'}")
for sg,(a,b) in {'開發':('2010-03-01','2018-12-31'),'驗證':('2019-01-01','2024-12-31'),'最終':('2025-01-01','2026-12-14')}.items():
    g=x[(x.day>=a)&(x.day<=b)]
    for cn,c in (('base',.0014),('stress',.003)):
        cmp(stats(g.gross-c-g.fund),R['segments'][sg][cn],f'D3 ETF {sg} {cn}')
    print('   含息調整版 PF', round(stats(g.gross_adj-.0014-g.fund)['pf'],4), '最後一日',g.day.iloc[-1])
k=load_perp15(); days=[q for q in sorted(load_etf().day.unique()) if q>='2026-05-15']
etf=load_etf(); half=set(etf[etf.hm=='13:00'].day)
for skip in (False,True):
    tr=[]
    for a,b in zip(days[:-1],days[1:]):
        t0=int(pd.Timestamp(a+' 16:00',tz=NY).timestamp()); t1=int(pd.Timestamp(b+' 09:30',tz=NY).timestamp())
        if skip and (a in half or b in half): continue
        e_close=k.loc[t0-900].close; e_open=k.loc[t0].open; xo=k.loc[t1].open if t1 in k.index else np.nan
        tr.append((a,e_close,e_open,xo,funding('perp',1,t0,t1),t0,t1))
    p=pd.DataFrame(tr,columns='day ec eo x fund t0 t1'.split())
    for ename in ('ec','eo'):
        for cn,c in (('base',.0014),('stress',.003)):
            g=p.x/p[ename]-1-c-p.fund
            cmp(stats(g),R['perp'][cn],f'D3 永續 skip半日={skip} 進場={ename} {cn}')
    p.to_csv(f'fpr_audit/g7_verify/my_d3_perp_{int(skip)}.csv',index=False)
x.to_csv('fpr_audit/g7_verify/my_d3_etf.csv',index=False)
