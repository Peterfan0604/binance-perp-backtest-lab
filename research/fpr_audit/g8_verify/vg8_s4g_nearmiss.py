from vg8_common import *
from vg8_s1_perp import load
k=load(); t=pd.read_csv('fpr_audit/g8_verify/my_b1_perp_etfsig.csv'); e=b1_daily(daily('SOXL')).set_index('day')
for dd in('2026-12-14','2026-07-06','2026-06-18','2026-10-15'):
    r=t[t.day==dd]; x=k[(k.day==dd)&(k.hm>=570)&(k.hm<960)]
    print(dd,'合約 高/低',x.high.max(),x.low.min(),'帶',r[['U','L','side','gross']].round(4).values.tolist(),'ETF 帶',e.loc[dd,['U','L','side','both','gross']].tolist() if dd in e.index else None)
n=(t.gross-t.fund-BASE)
w=t.copy(); i=w.day=='2026-12-14'; U,L=w.U[i].iloc[0],w.L[i].iloc[0]
for nm,g in(('先多後停',L/U-1),('空停損',1-U/L)):
    z=w.gross.copy(); z[i]=g; print('若 12-14 合約也碰到上緣(',nm,g,')：PF',pf(z-t.fund-BASE),'壓力',pf(z-t.fund-STRESS))
rows=[]
for r in t[~t.both].itertuples():
    x=k[(k.day==r.day)&(k.hm>=570)&(k.hm<960)]; rows.append((r.day,(r.U/x.high.max()-1) if r.side<0 else (1-r.L/x.low.min())))
q=pd.DataFrame(rows,columns=['day','miss']).sort_values('miss'); print(q.head(5).to_string())
