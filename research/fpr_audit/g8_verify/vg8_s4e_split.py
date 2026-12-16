from vg8_common import *
g=pd.read_csv('research_out/soxl_lab/g8_trades.csv'); e=g[(g.strat=='B1')&(g.venue=='etf')]; e=e.assign(net=e.gross-e.fund-BASE); P=g[(g.venue=='perp')]
for nm,a,b in(('主檢驗','2010-04-01','2023-12-31'),('近期','2024-01-01','2026-05-14')):
    z=e[(e.day>=a)&(e.day<=b)]; print(nm,z.groupby('side').net.agg(['size','sum']),'合計',z.net.sum())
    bo=z[z.side==0].net.sum(); L_,S_=z[z.side==1].net,z[z.side==-1].net; B_=z[z.side==0].net
    print('  報告多/空 PF',pf(L_),pf(S_),'| 停損日全算多:',pf(np.r_[L_,B_]),'全算空:',pf(np.r_[S_,B_]),'| 各半(依損失):',pf(np.r_[L_,B_/2]),pf(np.r_[S_,B_/2]))
print('永續 side 分布',P.groupby(['side','both']).size().to_dict(),'總天',len(P))
R=pd.read_csv('fpr_audit/g8_verify/hourly_vs_daily.csv'); z=R[(R.pos!=0)&(R.day<='2026-05-14')]; nt=z.g-np.where(z.pos>0,.00013,0)-BASE
for s in(1,-1): print('小時線歸類 近期',s,(z.pos==s).sum(),pf(nt[z.pos==s]),'停損數',z.why[z.pos==s].isin(['stop','same']).sum())
p=P.copy(); f2=p.fund.clip(lower=0); print('永續 PF 計空單收入',pf(p.gross-p.fund-BASE),'不計',pf(p.gross-f2-BASE),'壓力不計',pf(p.gross-f2-STRESS))
m=e[(e.day<='2023-12-31')]; r=e[(e.day>='2024-01-01')&(e.day<='2026-05-14')]
for c in(.0014,.0020,.0025,.0030): print(f'來回 {c:.2%}: 主檢驗 {pf(m.gross-m.fund-c):.4f} 近期 {pf(r.gross-r.fund-c):.4f} 永續 {pf(P.gross-P.fund-c):.4f}')
print('兩平',(m.gross-m.fund).mean(),(r.gross-r.fund).mean(),(P.gross-P.fund).mean())
rng=np.random.default_rng(1); x=(P.gross-P.fund-BASE).values; ix=rng.integers(0,len(x),(20000,len(x))); zz=x[ix]; pp=np.where(zz>0,zz,0).sum(1)/-np.where(zz<0,zz,0).sum(1); print('永續 p',(zz.mean(1)<=0).mean(),'PF95',np.quantile(pp,[.025,.975])); s=np.sort(x)[::-1]; print('永續去掉最好 1/2/3 筆',[round(pf(s[k:]),3) for k in(1,2,3)])
x=(r.gross-r.fund-BASE).values; ix=rng.integers(0,len(x),(20000,len(x))); zz=x[ix]; pp=np.where(zz>0,zz,0).sum(1)/-np.where(zz<0,zz,0).sum(1); print('近期 p',(zz.mean(1)<=0).mean(),'PF95',np.quantile(pp,[.025,.975])); s=np.sort(x)[::-1]; print('近期去掉最好 1/2/3 筆',[round(pf(s[k:]),3) for k in(1,2,3)])
