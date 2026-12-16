from vg8_common import *
m=pd.read_pickle(D+'ndx_1m.pkl')
def mk(fix):
    q=m.copy(); u=pd.to_datetime(q.open_time,unit='ms',utc=True)
    if fix:
        o1=(u.dt.tz_convert(NY).dt.tz_localize(None)-u.dt.tz_localize(None)).dt.total_seconds()/3600
        o2=(u.dt.tz_convert('Europe/Berlin').dt.tz_localize(None)-u.dt.tz_localize(None)).dt.total_seconds()/3600
        bad=((o2-o1)!=6)&(u.dt.year<=2018); q['open_time']=q.open_time-np.where(bad,3600000,0); q=q.sort_values('open_time').drop_duplicates('open_time',keep='last')
        u=pd.to_datetime(q.open_time,unit='ms',utc=True)
    z=u.dt.tz_convert(NY); q['day']=z.dt.strftime('%Y-%m-%d'); q['mn']=z.dt.hour*60+z.dt.minute; return q
sx=daily('SOXL').set_index('day'); T=daily('TQQQ').set_index('day'); etf=set(sx.index)
def half(y):
    s=set(); n=[x for x in pd.date_range(f'{y}-11-01',f'{y}-11-30') if x.weekday()==3][3]+pd.Timedelta(days=1); s.add(n.strftime('%Y-%m-%d'))
    for md in('12-24','07-03'):
        x=pd.Timestamp(f'{y}-{md}')
        if (md=='12-24' and x.weekday()<4) or (md=='07-03' and x.weekday() in(0,1,2,3)): s.add(x.strftime('%Y-%m-%d'))
    return s
H=set().union(*[half(y) for y in range(2010,2027)])
def sess(q,strict=True):
    q=q[(q.mn>=570)&(q.mn<960)]; rows=[]; last=np.nan; sk=0
    for dd,g in q.groupby('day'):
        if dd not in etf: continue
        s=(g.mn.values-570)//60; cnt=np.bincount(s,minlength=7)
        if dd not in H and cnt.min()>=15 and g.mn.values[0]<=572 and g.mn.values[-1]>=955:
            O=[g.open.values[s==k][0] for k in range(7)]; C=[g.close.values[s==k][-1] for k in range(7)]
            rows.append((dd,last,O,C))
        else: sk+=1
        last=g.close.values[-1]
    return rows,sk
def i3(rows):
    n=len(rows); O=np.array([r[2] for r in rows]); C=np.array([r[3] for r in rows]); pc=np.array([r[1] for r in rows],float); days=[r[0] for r in rows]
    mv=np.abs(C/O[:,:1]-1); dc=pd.Series(C[:,6],index=days); nd=dc.pct_change().rolling(60).std().shift(1); s60=sx.close.pct_change().rolling(60).std().shift(1)
    out=[]
    for i in range(14,n):
        sg=mv[i-14:i].mean(0); lev=s60.get(days[i],np.nan)/nd.iloc[i]
        if not np.isfinite(lev) or not np.isfinite(pc[i]): continue
        up=max(O[i,0],pc[i])*(1+sg); dn=min(O[i,0],pc[i])*(1-sg); pos=0
        base=pd.Timestamp(days[i]+' 09:30',tz=NY).timestamp()
        def close(x,tx):
            g=pos*(x/e-1); f=(int(tx)//28800-int(te)//28800)*.00013 if pos>0 else 0; out.append((days[i],pos,g*lev,f,lev))
        for k in range(6):
            w=1 if C[i,k]>up[k] else -1 if C[i,k]<dn[k] else 0
            if w!=pos:
                if pos: close(O[i,k+1],base+(k+1)*3600)
                pos=w; e=O[i,k+1]; te=base+(k+1)*3600
        if pos: close(C[i,6],base+6.5*3600)
    return pd.DataFrame(out,columns='day side gross fund lev'.split())
R=json.load(open('research_out/soxl_lab/g8_results.json',encoding='utf-8'))['I3_NDX']
g=pd.read_csv('research_out/soxl_lab/g8_trades.csv'); G=g[g.strat=='I3_NDX']
for fix in(True,False):
    rows,sk=sess(mk(fix)); t=i3(rows); print('時鐘修正',fix,'天',len(rows),'略過',sk,'報告',R['days'],R['skipped'])
    for nm,a,b in(('主檢驗','2010-11-01','2023-12-31'),('近期','2024-01-01','2027-01-01')):
        x=t[(t.day>=a)&(t.day<=b)]; print(' ',nm,'基準',summ(x.gross,x.fund,BASE),'壓力PF',round(pf(x.gross-x.fund-STRESS),4),'| 報告',R['segments'][nm]['base']['n'],round(R['segments'][nm]['base']['pf'],4),round(R['segments'][nm]['stress']['pf'],4))
    if fix:
        k=t.groupby('day').gross.sum(); kk=G.groupby('day').gross.sum(); print('逐日毛報酬差最大',(k.reindex(kk.index)-kk).abs().max(),'筆數',len(t),len(G),'fund 差',abs(t.fund.sum()-G.fund.sum())); t.to_csv('fpr_audit/g8_verify/my_i3_ndx.csv',index=False)
        dd=pd.Series(1,index=[r[0] for r in rows]); print('各年有效天',dd.groupby([x[:4] for x in dd.index]).size().to_dict())
        x=t[t.day<='2023-12-31']; n=(x.gross-x.fund-BASE); w=n.groupby(x.day).agg(lambda v:v[v>0].sum()); l=-n.groupby(x.day).agg(lambda v:v[v<0].sum()); rng=np.random.default_rng(3); ix=rng.integers(0,len(w),(20000,len(w))); A,B=w.values[ix].sum(1),l.values[ix].sum(1); print('p',(A<=B).mean(),'PF95',np.quantile(A/B,[.025,.975]),R['main_boot'])
        q=mk(True); q=q[(q.mn>=570)&(q.mn<960)]; ok={r[0]:r for r in rows}; ds=[r[0] for r in rows]; O0=np.array([r[2][0] for r in rows]); C6=np.array([r[3][6] for r in rows]); r_=np.abs(C6/O0-1)
        gb=dict(tuple(q.groupby('day'))); res=[]
        lv=t.groupby('day').lev.first(); s60=sx.close.pct_change().rolling(60).std().shift(1); nd=pd.Series(C6,index=ds).pct_change().rolling(60).std().shift(1)
        for i in range(60,len(rows)):
            dd=ds[i]; sg=r_[i-14:i].mean(); pc=rows[i][1]; U=max(O0[i],pc)*(1+sg); L=min(O0[i],pc)*(1-sg); b=gb[dd]; h,l_,c,o,mn=b.high.values,b.low.values,b.close.values,b.open.values,b.mn.values
            iu=np.argmax(h>=U) if (h>=U).any() else 10**6; il=np.argmax(l_<=L) if (l_<=L).any() else 10**6
            if iu==il: 
                if iu==10**6: continue
                res.append((dd,0,1-U/L,0,0,mn[iu],s60.get(dd)/nd.iloc[i])); continue
            s=1 if iu<il else -1; a=min(iu,il); P=U if s>0 else L; X=(L if s>0 else U) if max(iu,il)<10**6 else c[-1]
            res.append((dd,s,s*(X/P-1),s*(c[a]/P-1),max(0,s*(o[a]/P-1)),mn[a],s60.get(dd)/nd.iloc[i]))
        Z=pd.DataFrame(res,columns='day side g cl1 gap mn lev'.split()); Z.to_csv('fpr_audit/g8_verify/b1_on_ndx1m.csv',index=False)
        for a,b in(('2011-01-01','2023-12-31'),('2024-01-01','2027-01-01')):
            x=Z[(Z.day>=a)&(Z.day<=b)]; n=x.g*x.lev-.000065; print('B1 於 NDX 1 分鐘(參考)',a,len(x),'毛PF',pf(x.g*x.lev),'毛均',(x.g*x.lev).mean(),'基準',pf(n-BASE),'壓力',pf(n-STRESS),'9:30-9:44 觸發',(x.mn<585).mean(),'首小時',(x.mn<630).mean())
        x=Z; print('觸發那分鐘：跨分鐘跳空×倍率 均值',(x.gap*x.lev).mean(),' 該分鐘收盤−觸發價×倍率 均值',(x.cl1*x.lev).mean(),'|9:30-9:34 內',(x[x.mn<575].gap*x[x.mn<575].lev).mean(),(x[x.mn<575].cl1*x[x.mn<575].lev).mean(),len(x[x.mn<575]))
