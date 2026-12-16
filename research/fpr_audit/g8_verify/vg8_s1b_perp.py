from vg8_common import *
from vg8_s1_perp import *
k=load(); etf=daily('SOXL'); h=pd.read_csv(D+'yf_SOXL_1h.csv'); hd=pd.to_datetime(h.ts,unit='s',utc=True).dt.tz_convert(NY).dt.strftime('%Y-%m-%d')
days=[x for x in sorted(set(etf.day)|set(hd)) if '2026-05-15'<=x<='2026-12-15']
g=pd.read_csv('research_out/soxl_lab/g8_trades.csv'); e=g[(g.strat=='B1')&(g.venue=='perp')]
for lab,kw in(('ETF σ＋05-15前收＋半日市13:00',dict()),('同上、半日市當整日',dict(early={}))):
    t=run(k,days,sig='etf',etf=etf,**kw); t=t[t.day>='2026-05-18']
    for l2,rt in(('base',BASE),('stress',STRESS)): print(lab,l2,summ(t.gross,t.fund,rt))
    m=t.merge(e,on='day',how='outer',suffixes=('','_r'),indicator=True); print(m._merge.value_counts().to_dict())
    bad=m[(m._merge!='both')|((m.gross-m.gross_r).abs()>1e-9)|((m.fund-m.fund_r).abs()>1e-9)|(m.side!=m.side_r)]
    print(bad[['day','side','side_r','gross','gross_r','fund','fund_r','why','both_r','_merge']].to_string())
    if not kw: t.to_csv('fpr_audit/g8_verify/my_b1_perp_etfsig.csv',index=False)
print('15m 第一天 05-15 RTH 棒:',len(k[(k.day=='2026-05-15')&(k.hm>=570)&(k.hm<960)]))
x=k[(k.hm==945)][['day','close']].merge(etf[['day','open','close']],on='day',suffixes=('_p','_e')); x['d']=x.close_p/x.close_e-1
print('合約16:00 與 ETF 收盤差(%)',(x.d*100).describe().round(3).to_dict())
y=k[(k.hm==570)][['day','open']].merge(etf[['day','open']],on='day',suffixes=('_p','_e')); y['d']=y.open_p/y.open_e-1
print('合約9:30開盤 與 ETF 開盤差(%)',(y.d*100).describe().round(3).to_dict())
