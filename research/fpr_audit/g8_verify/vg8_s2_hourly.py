from vg8_common import *
d=daily('SOXL'); h=pd.read_csv(D+'yf_SOXL_1h.csv'); t=pd.to_datetime(h.ts,unit='s',utc=True).dt.tz_convert(NY)
h['day']=t.dt.strftime('%Y-%m-%d'); h['hm']=t.dt.hour*60+t.dt.minute
print('各日棒數',h.groupby('day').size().value_counts().to_dict()); print('hm',h.hm.value_counts().to_dict())
T=b1_daily(d).set_index('day')
rows=[]
for dd,x in h.groupby('day'):
    if dd<'2024-01-01' : continue
    if dd not in set(d.day): print('日線沒有',dd); continue
    i=d.index[d.day==dd][0]; s=(d.close/d.open-1).abs().iloc[i-14:i].mean(); pc=d.close[i-1]; o=d.open[i]
    U=max(o,pc)*(1+s); L=min(o,pc)*(1-s)
    pos=0; why='none'; g=np.nan; amb=False
    x=x[x.hm<960]
    for b in x.itertuples():
        if pos==0:
            hu,hl=b.high>=U,b.low<=L
            if hu and hl: pos=-1; why='same'; g=1-U/L; amb=True; break
            if hu: pos,why=1,'close'
            elif hl: pos,why=-1,'close'
        else:
            if pos==1 and b.low<=L: why='stop'; g=L/U-1; break
            if pos==-1 and b.high>=U: why='stop'; g=1-U/L; break
    if pos and why=='close': c=x.close.iloc[-1]; g=c/U-1 if pos==1 else 1-c/L
    r=T.loc[dd] if dd in T.index else None
    rows.append((dd,pos,why,g,0 if r is None else r.side,None if r is None else r.both,np.nan if r is None else r.gross,U,L,d.high[i],x.high.max(),d.low[i],x.low.min(),d.close[i],x.close.iloc[-1],len(x)))
R=pd.DataFrame(rows,columns='day pos why g dside dboth dg U L dh hh dl hl dc hc n'.split()); R.to_csv('fpr_audit/g8_verify/hourly_vs_daily.csv',index=False)
print('天數',len(R),'小時版有交易',(R.pos!=0).sum(),'日線版',(R.dside!=0).sum())
A=R[(R.pos!=0)!=(R.dside!=0)]; print('有無進場不一致',len(A)); print(A[['day','pos','dside','U','dh','hh','L','dl','hl','g','dg']].round(4).to_string())
B=R[(R.pos!=0)&(R.dside!=0)]
st=B.why.isin(['stop','same']); C=B[st!=B.dboth.astype(bool)]; print('停損與否不一致',len(C)); print(C[['day','pos','why','U','dh','hh','L','dl','hl','g','dg']].round(4).to_string())
E=B[(~st)&(~B.dboth.astype(bool))&(B.pos!=B.dside)]; print('單邊日方向不一致',len(E))
F=B[(~st)&(~B.dboth.astype(bool))]; dif=(F.g-F.dg).abs(); print('單邊日毛報酬差 >0.1%:',(dif>0.001).sum(),'最大',dif.max(),'中位',dif.median()); print(F[dif>0.002][['day','pos','g','dg','dc','hc','n']].round(4).to_string())
G=B[st&B.dboth.astype(bool)]; print('停損日:小時版方向'); print(G[['day','pos','why','g','dside','dg']].round(4).to_string())
for a,b in(('2024-01-19','2026-05-14'),('2024-01-19','2026-12-31')):
    z=R[(R.day>=a)&(R.day<=b)]
    for lab,c,s in(('小時','g','pos'),('日線','dg','dside')):
        q=z[z[s]!=0]; print(a,b,lab,summ(q[c],np.where(q[s]>0,.00013,0),BASE),pf(q[c]-np.where(q[s]>0,.00013,0)-STRESS))
