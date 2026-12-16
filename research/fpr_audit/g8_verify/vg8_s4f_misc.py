from vg8_common import *
from vg8_s1_perp import load,run
q=b1_daily(daily('SOXL')); q['net']=q.gross-np.where(q.both,.00013,q.fund)-BASE; q=q[q.day>='2010-04-01']
R=json.load(open('research_out/soxl_lab/g8_results.json',encoding='utf-8'))['B1']
my={y:[len(g),round(float(pf(g.net)),2)] for y,g in q.groupby(q.day.str[:4])}; print('逐年一致',my==R['by_year'],[ (y,my[y],R['by_year'].get(y)) for y in my if my[y]!=R['by_year'].get(y)])
a=q[q.day.str[:4]=='2026']; print('by_year 2026 中 2026-05-14 以後筆數',(a.day>'2026-05-14').sum(),'只到 05-14 的 PF',pf(a.net[a.day<='2026-05-14']),(a.day<='2026-05-14').sum(), '05-15 後 ETF',pf(a.net[a.day>'2026-05-14']))
m=q[q.day<='2023-12-31']
for c in(BASE,STRESS): print('成本',c,'主檢驗資金費全免 PF',pf(m.gross-c),'停損日不付',pf(m.gross-m.fund-c),'報告口徑',pf(m.gross-np.where(m.both,.00013,m.fund)-c))
k=load(); etf=daily('SOXL'); h=pd.read_csv(D+'yf_SOXL_1h.csv'); hd=pd.to_datetime(h.ts,unit='s',utc=True).dt.tz_convert(NY).dt.strftime('%Y-%m-%d')
days=[x for x in sorted(set(etf.day)|set(hd)) if '2026-05-15'<=x<='2026-12-15']
for kk,lk in((.75,14),(1.25,14),(1.5,14),(1.0,7),(1.0,21),(1.0,28)):
    t=run(k,days,sig='etf',etf=etf,kk=kk,look=lk); t=t[t.day>='2026-05-18']; print('永續鄰近',kk,lk,len(t),round(pf(t.gross-t.fund-BASE),4),round(R['neighbours'][f'帶寬{kk}/回看{lk}']['永續'],4))
t=run(k,days,sig='etf',etf=etf); t=t[t.day>='2026-05-18']; o=run(k,days); o=o[o.day>='2026-05-18']
x=t[t.day>='2026-06-08']; print('同窗 06-08 起:ETF σ',len(x),pf(x.gross-x.fund-BASE),pf(x.gross-x.fund-STRESS),' 合約自身 σ',len(o),pf(o.gross-o.fund-BASE),pf(o.gross-o.fund-STRESS),' 05-18~06-05 十筆 PF',pf((t.gross-t.fund-BASE)[t.day<'2026-06-08']))
e=q[(q.day>='2026-05-18')]; print('同期 ETF 日線版',len(e),pf(e.net),pf(e.net-.0016)); mm=e.merge(t,on='day',how='outer',suffixes=('_e','_p'),indicator=True); print(mm._merge.value_counts().to_dict(),'方向不同',((mm.side_e!=mm.side_p)&(mm._merge=='both')&(~mm.both_e.fillna(False).astype(bool))).sum()); print(mm[mm._merge!='both'][['day','side_e','gross_e','side_p','gross_p']].to_string()); z=mm[mm._merge=='both']; w=z[(z.gross_e-z.gross_p).abs()>.01]; print(w[['day','side_e','both_e','gross_e','side_p','both_p','gross_p']].to_string())
