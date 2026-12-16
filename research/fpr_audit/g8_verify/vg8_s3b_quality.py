from vg8_common import *
d=daily('SOXL').set_index('day'); x=daily('SOXX').set_index('day')
T=b1_daily(daily('SOXL')); T=T[(T.day>='2010-04-01')&(T.day<='2023-12-31')].set_index('day'); T['net']=T.gross-T.fund-BASE
print('SOXL 開盤=最高或最低的比例(逐年)'); yr=d.index.str[:4]
print(pd.DataFrame(dict(eqhl=((d.open==d.high)|(d.open==d.low)).groupby(yr).mean(),eqpc=(d.open==d.close.shift(1)).groupby(yr).mean(),medvol=d.volume.groupby(yr).median())).round(3).T.to_string())
j=d.join(x[['open','high','low','close']].add_suffix('_x'),how='inner')
pc,pcx=j.close.shift(1),j.close_x.shift(1)
j['gap']=j.open/pc-1; j['gapx']=3*(j.open_x/pcx-1); j['cc']=j.close/pc-1; j['ccx']=3*(j.close_x/pcx-1); j['dg']=j.gap-j.gapx; j['dc']=j.cc-j.ccx
print('SOXL 與 3×SOXX：開盤跳空差 std 逐年'); print(pd.DataFrame(dict(open_sd=j.dg.groupby(j.index.str[:4]).std(),close_sd=j.dc.groupby(j.index.str[:4]).std())).round(4).T.to_string())
J=T.join(j[['dg','dc']])
for th in(.0025,.005,.01):
    k=J[J.dg.abs()<=th]; q=J[J.dg.abs()>th]
    print(f'|開盤錯位|<={th}: n={len(k)} PF={pf(k.net):.3f} 壓力={pf(k.net-.0016):.3f} 毛均={k.gross.mean():.5f} | 其餘 n={len(q)} PF={pf(q.net):.3f} 毛均={q.gross.mean():.5f}')
f=J[(J.side*-J.dg)>.005]; print('有利方向錯位>0.5%:',len(f),'總淨',f.net.sum(),' 不利方向:',len(J[(J.side*J.dg)>.005]),J[(J.side*J.dg)>.005].net.sum())
X=b1_daily(daily('SOXX')); X=X[(X.day>='2010-04-01')&(X.day<='2023-12-31')]; n3=3*X.gross-X.fund
print('SOXX×3 同規則: n',len(X),'both',X.both.sum(),'毛均',3*X.gross.mean(),'毛PF',pf(X.gross),'基準PF',pf(n3-BASE),'壓力PF',pf(n3-STRESS))
X2=b1_daily(daily('SOXX')); X2=X2[(X2.day>='2024-01-01')&(X2.day<='2026-05-14')]; n3=3*X2.gross-X2.fund; print('SOXX×3 近期: n',len(X2),'基準',pf(n3-BASE),'壓力',pf(n3-STRESS))
print(T.sort_values('net')[['side','gross','both','net']].head(8)); print(T.sort_values('net')[['side','gross','both','net']].tail(12))
s=np.sort(T.net)[::-1]; print('去掉最好 k 筆後 PF:',{k:round(pf(s[k:]),3) for k in(1,3,5,10,20)})
print('日內漂移 C/O-1 主檢驗均值',(d.close/d.open-1)['2010-04-01':'2023-12-31'].mean())
R=json.load(open('research_out/soxl_lab/g8_results.json',encoding='utf-8'))['B1']
for tk in('TQQQ','TECL','SPXL','TNA','FAS'):
    q=b1_daily(daily(tk)); o=[]
    for a,b,nm in(('2010-04-01','2023-12-31','主檢驗'),('2024-01-01','2026-05-14','近期')):
        z=q[(q.day>=a)&(q.day<=b)]; nt=z.gross-np.where(z.both,.00013,z.fund); o+= [len(z),round(pf(z.gross),3),round(pf(nt-BASE),4),round(R['replication'][tk][nm]['base'],4),round(pf(nt-STRESS),4),round(R['replication'][tk][nm]['stress'],4)]
    print(tk,o)
for k,lk in((.75,14),(1.25,14),(1.5,14),(1.0,7),(1.0,21),(1.0,28)):
    q=b1_daily(daily('SOXL'),k,lk); o=[]
    for a,b,nm in(('2010-04-01','2023-12-31','主檢驗'),('2024-01-01','2026-05-14','近期')):
        z=q[(q.day>=a)&(q.day<=b)]; nt=z.gross-np.where(z.both,.00013,z.fund); o+=[round(pf(nt-BASE),4),round(R['neighbours'][f'帶寬{k}/回看{lk}'][nm],4)]
    print(k,lk,o)
