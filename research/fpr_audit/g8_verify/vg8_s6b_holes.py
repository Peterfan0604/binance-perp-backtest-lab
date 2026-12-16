import os
os.environ['VG8_SKIP']='1'
from vg8_common import *
src=open('fpr_audit/g8_verify/vg8_s6_i3.py',encoding='utf-8').read().split("R=json.load")[0]; exec(src)
q=mk(True); rows,sk=sess(q); t=pd.read_csv('fpr_audit/g8_verify/my_i3_ndx.csv')
alld=[x for x in sx.index if rows[0][0]<=x<=rows[-1][0]]; r=q[(q.mn>=570)&(q.mn<960)].day.unique(); have=set(r); ok={x[0] for x in rows}
no=[x for x in alld if x not in have]; print('交易日',len(alld),'有效',len(ok),'略過',sk,'完全沒有資料(不在略過數內)',len(no)); print('缺日按月',pd.Series(no).str[:7].value_counts().sort_index().to_dict())
part=[x for x in alld if x in have and x not in ok and x not in H]; print('非半日市而略過',len(part),pd.Series(part).str[:7].value_counts().sort_index().to_dict())
pos={x:i for i,x in enumerate(alld)}; stale={x for x in ok if pos[x]>0 and alld[pos[x]-1] not in have}; print('前收過期的有效日',len(stale),sorted(stale)[:20])
n=t.gross-t.fund-BASE; m=t.day<='2023-12-31'; s=t.day.isin(stale); print('主檢驗 去掉前收過期日 PF',pf(n[m&~s]),pf(n[m&~s]-.0016),'被去掉筆數',(m&s).sum())
u=pd.to_datetime(m_['open_time'] if 'm_' in globals() else q.open_time,unit='ms',utc=True)
R={x[0]:x[3][6]/x[2][0]-1 for x in rows}; ref=(T.close/T.open-1)/3
for y in('2018','2020'):
    for dd in [x for x in R if x[:4]==y]:
        ts=pd.Timestamp(dd+' 12:00',tz=NY); g=(ts.tz_convert('Europe/Berlin').utcoffset()-ts.utcoffset()).total_seconds()/3600
        if g!=6 and abs(R[dd]-ref[dd])>.0015: print(dd,round(R[dd]*1e4),round(ref[dd]*1e4),'bp 差異')
x=pd.DataFrame(dict(a=pd.Series(R),b=ref)).dropna(); e=(x.a-x.b).abs(); print('修正後全部 |差|>30bp 的天數',(e>.003).sum(),e[e>.003].round(4).to_dict()); print('中位差 bp',e.median()*1e4)
