import sys; sys.path.insert(0,'.')
from vg8_common import *
import soxl_lab as L, soxl_lab2 as G
d=L.load_daily(); full=G.b1_daily(d)
bad=0
for cut in range(300,len(d),331):
    h=G.b1_daily(d.iloc[:cut]); f=full[full.day<=d.index[cut-1]].reset_index(drop=True); bad+=not h.equals(f)
print('截斷測試不一致次數',bad)
rng=np.random.default_rng(0); e=d.copy(); i=2500
for c in('high','low','close'): e.iloc[i:,e.columns.get_loc(c)]*=rng.uniform(.8,1.2,len(d)-i)
a,b=G.bands(d),G.bands(e); print('第 i 日高低收擾動後,第 i 日帶是否不變',a[0].iloc[i]==b[0].iloc[i],a[1].iloc[i]==b[1].iloc[i],'之前全同',(a[0].iloc[14:i]==b[0].iloc[14:i]).all())
pp=G.b1_perp(d); print('b1_perp 重跑',len(pp),L.stats(pp)['pf'],L.stats(pp,'stress')['pf'])
x,y=daily('SOXL'),daily('SOXX'); s=set(y.day[y.day>='2010-03-11'])-set(x.day); print('SOXX 有、SOXL 沒有的交易日',sorted(s)[:10],len(s)); t=set(daily('TQQQ').day[daily('TQQQ').day>='2010-03-11']); print('TQQQ 有 SOXL 沒有',sorted(t-set(x.day)),'反之',sorted(set(x.day)-t))
z=x.copy(); z['adjprev']=z.adjclose/z.close; rat=(z.adjprev/z.adjprev.shift(1)); print('除息日數',(abs(rat-1)>1e-4).sum(),'單次最大',(rat-1).abs().max())
q=b1_daily(z); z2=z.copy(); f=(z2.adjclose/z2.close); 
for c in('open','high','low','close'): z2[c]=z2[c]*f
w=b1_daily(z2); 
for nm,a,b in(('主','2010-04-01','2023-12-31'),('近','2024-01-01','2026-05-14')):
    u,v=q[(q.day>=a)&(q.day<=b)],w[(w.day>=a)&(w.day<=b)]; print(nm,'未還原 PF',pf(u.gross-u.fund-BASE),'還原息 PF',pf(v.gross-v.fund-BASE),'壓力',pf(v.gross-v.fund-STRESS),len(u),len(v))
m=q[(q.day>='2010-04-01')&(q.day<='2023-12-31')]; alt=np.where(m.both,m.L/m.U-1,m.gross); print('停損日全用較輕的多單虧損 L/U-1：PF',pf(alt-m.fund-BASE),pf(alt-m.fund-STRESS))
