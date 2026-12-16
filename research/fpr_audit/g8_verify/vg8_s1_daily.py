from vg8_common import *
d=daily('SOXL'); print(len(d),d.day.iloc[0],d.day.iloc[-1],'dup days',d.day.duplicated().sum(),'nan',d[['open','high','low','close']].isna().sum().sum())
bad=d[(d.high<d[['open','close']].max(axis=1)-1e-6)|(d.low>d[['open','close']].min(axis=1)+1e-6)]
print('OHLC 不一致',len(bad)); print(bad[['day','open','high','low','close']].head(20))
t=b1_daily(d); t.to_csv('fpr_audit/g8_verify/my_b1_etf.csv',index=False)
R=json.load(open('research_out/soxl_lab/g8_results.json',encoding='utf-8'))['B1']['segments']
for nm,a,b in(('主檢驗','2010-04-01','2023-12-31'),('近期','2024-01-01','2026-05-14')):
    x=t[(t.day>=a)&(t.day<=b)]
    for lab,rt in(('base',BASE),('stress',STRESS)):
        print(nm,lab,summ(x.gross,x.fund,rt)); q=R[nm][lab]; print('   報告',{k:round(v,6) for k,v in q.items()})
    print('  both天',x.both.sum(),'both 毛總和',x.gross[x.both].sum(),' breakeven',(x.gross-x.fund).mean())
g=pd.read_csv('research_out/soxl_lab/g8_trades.csv'); print(g.groupby(['strat','venue']).agg(n=('day','size'),a=('day','min'),b=('day','max')))
e=g[(g.strat=='B1')&(g.venue=='etf')]
m=t[(t.day>='2010-04-01')].merge(e,on='day',how='outer',suffixes=('','_r'),indicator=True)
print(m._merge.value_counts()); mm=m[m._merge=='both']
print('方向不同',(mm.side!=mm.side_r).sum(),'毛報酬最大差',(mm.gross-mm.gross_r).abs().max(),'both 不同',(mm.both.astype(str)!=mm.both_r.astype(str)).sum(),'fund差',(mm.fund-mm.fund_r).abs().max())
print(m[m._merge!='both'][['day','side','side_r','gross','gross_r','_merge']].head(20))
