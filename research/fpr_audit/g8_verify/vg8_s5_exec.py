from vg8_common import *
from vg8_s1_perp import load
k=load(); t=pd.read_csv('fpr_audit/g8_verify/my_b1_perp_etfsig.csv'); n=len(t)
print('永續進場時間分布(分鐘自 00:00 NY)'); print(t.ent_hm.value_counts().sort_index().to_string())
f=t[t.ent_hm==570]; print('9:30 那根就觸發',len(f),'/',n,len(f)/n,' 9:30-10:30 內',(t.ent_hm<630).mean())
for nm,q in(('9:30根觸發',f),('其他',t[t.ent_hm>570])):
    net=q.gross-q.fund-BASE; print(nm,len(q),'PF',pf(net),'總淨',net.sum(),'壓力PF',pf(net-.0016))
kk=k.set_index('open_time')
rows=[]
for r in t.itertuples():
    b=kk.loc[r.t0]; pr=kk.loc[r.t0-900000]
    ext=(b.high/r.U-1) if r.side>0 else (1-b.low/r.L); cl=r.side*(b.close/(r.U if r.side>0 else r.L)-1)
    gap=max(0,(b.open/r.U-1) if r.side>0 else (1-b.open/r.L)); rng15=b.high/b.low-1
    near=r.side*((r.U if r.side>0 else r.L)/b.open-1)
    rows.append((r.day,r.side,r.ent_hm,ext,cl,gap,rng15,near,b.volume*b.close,r.sigma,0.01/(r.U if r.side>0 else r.L)))
X=pd.DataFrame(rows,columns='day side hm ext cl gap rng near usd sigma tick'.split())
print(X[['ext','cl','gap','rng','near','usd','sigma','tick']].describe(percentiles=[.25,.5,.75,.9]).round(5).to_string())
print('跨棒跳空>0 筆數',(X.gap>0).sum())
pk=X.rng.map(lambda z:np.log(1+z))/np.sqrt(4*np.log(2))
for s in(0.5,1,5,30): print(f'{s} 秒延遲的 1σ 波動：中位 {np.median(pk)/np.sqrt(900/s):.4%} 9:30根中位 {np.median(pk[X.hm==570])/np.sqrt(900/s):.4%}')
g=t.gross.values; ep=t.e.values
def re(slip):
    e2=np.where(t.side>0,ep*(1+slip),ep*(1-slip)); return t.side*(t.x/e2-1)-t.fund-BASE
print('以棒內極值進場(絕對上界) PF',pf(re(X.ext.values)),' 以進場棒收盤價進場 PF',pf(re(X.cl.values)))
for s in(.0003,.0005,.001,.002,.003): print(f'進場額外滑價 {s:.2%}: PF {pf(re(s)):.3f}')
print('目前價位一跳 0.01 占比',0.01/k.close.iloc[-1],' 價格小數位最多',k.close.astype(str).str.split('.').str[1].str.len().max())
h=pd.read_csv(D+'yf_SOXL_1h.csv'); tt=pd.to_datetime(h.ts,unit='s',utc=True).dt.tz_convert(NY); h['day']=tt.dt.strftime('%Y-%m-%d'); h['hm']=tt.dt.hour*60+tt.dt.minute
R=pd.read_csv('fpr_audit/g8_verify/hourly_vs_daily.csv'); R=R[R.pos!=0]; b0=h[h.hm==570].set_index('day'); fh=((b0.high.reindex(R.day).values>=R.U.values)|(b0.low.reindex(R.day).values<=R.L.values)); print('ETF 首小時觸發比例(2024-)',fh.mean(),len(R))
