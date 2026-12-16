from vg8_common import *
def load():
    k=pd.read_csv(D+'kl_SOXLUSDT_15m_720d.csv').drop_duplicates('open_time').sort_values('open_time')
    t=pd.to_datetime(k.open_time,unit='ms',utc=True).dt.tz_convert(NY)
    k['day']=t.dt.strftime('%Y-%m-%d'); k['hm']=t.dt.hour*60+t.dt.minute; k['t']=t
    return k
EARLY={'2026-11-27':780}
def sessions(k,days,early=EARLY):
    out={}
    for dd in days:
        end=early.get(dd,960)
        x=k[(k.day==dd)&(k.hm>=570)&(k.hm<end)]
        out[dd]=x
    return out
def fundtab():
    f=pd.read_csv(D+'fund_SOXLUSDT_720d.csv'); return f.fundingTime.values,f.fundingRate.values
def run(k,days,early=EARLY,kk=1.0,look=14,sig='perp',etf=None,detail=False,both='stop'):
    S=sessions(k,days,early); ft,fr=fundtab()
    D_=[(dd,x.open.iloc[0],x.close.iloc[-1],len(x),x.hm.iloc[0]) for dd,x in S.items() if len(x)]
    rows=[]
    for i,(dd,o,c,n,h0) in enumerate(D_):
        if i<1: continue
        if sig=='perp':
            if i<look: continue
            s=np.mean([abs(D_[j][2]/D_[j][1]-1) for j in range(i-look,i)])
        else:
            p=etf[etf.day<dd].tail(look); s=(p.close/p.open-1).abs().mean()
        pc=D_[i-1][2]
        U=max(o,pc)*(1+kk*s); L=min(o,pc)*(1-kk*s)
        x=S[dd]; pos=0; ent=None
        for b in x.itertuples():
            if pos==0:
                hu,hl=b.high>=U,b.low<=L
                if hu and hl:
                    pos=-1; ent=b; px=L; ex=U; why='same'; exb=b; break
                if hu: pos=1; ent=b; px=U
                elif hl: pos=-1; ent=b; px=L
                if pos: why=None; continue
            else:
                if pos==1 and b.low<=L: ex=L; why='stop'; exb=b; break
                if pos==-1 and b.high>=U: ex=U; why='stop'; exb=b; break
        if not pos: continue
        if why is None: ex=x.close.iloc[-1]; exb=x.iloc[-1]; why='close'
        g=pos*(ex/px-1)
        t0,t1=ent.open_time,exb.open_time+900000
        F=sum(r for tt,r in zip(ft,fr) if t0<tt<=t1)*pos
        rows.append((dd,pos,g,why in('stop','same'),F,U,L,s,o,pc,px,ex,why,t0,t1,ent.hm,exb.open_time,n))
    return pd.DataFrame(rows,columns='day side gross both fund U L sigma o pc e x why t0 t1 ent_hm exbar nbars'.split())
if __name__=='__main__':
    k=load(); print(k.t.iloc[0],k.t.iloc[-1],'缺棒',(np.diff(k.open_time)!=900000).sum())
    etf=daily('SOXL'); h=pd.read_csv(D+'yf_SOXL_1h.csv'); hd=pd.to_datetime(h.ts,unit='s',utc=True).dt.tz_convert(NY).dt.strftime('%Y-%m-%d')
    days=sorted(set(etf.day)|set(hd)); days=[x for x in days if '2026-05-18'<=x<='2026-12-15']; print('交易日',len(days))
    ss=sessions(k,days); print('棒數分布',pd.Series([len(v) for v in ss.values()]).value_counts().to_dict())
    R=json.load(open('research_out/soxl_lab/g8_results.json',encoding='utf-8'))['B1']['segments']['永續']
    for lab,kw in(('自身σ＋半日市',{}),('自身σ、當作無半日市',dict(early={})),('ETF σ',dict(sig='etf',etf=etf))):
        t=run(k,days,**kw)
        for l2,rt in(('base',BASE),('stress',STRESS)): print(lab,l2,summ(t.gross,t.fund,rt))
        print('   停損天',t.both.sum(),'資金費總',t.fund.sum())
    print('報告',R['base']); print('報告',R['stress'])
    t=run(k,days); t.to_csv('fpr_audit/g8_verify/my_b1_perp.csv',index=False)
    g=pd.read_csv('research_out/soxl_lab/g8_trades.csv'); e=g[(g.strat=='B1')&(g.venue!='etf')]
    m=t.merge(e,on='day',how='outer',suffixes=('','_r'),indicator=True); print(m._merge.value_counts().to_dict())
    print(m[(m._merge!='both')|((m.gross-m.gross_r).abs()>1e-9)|((m.fund-m.fund_r).abs()>1e-9)|(m.side!=m.side_r)][['day','side','side_r','gross','gross_r','fund','fund_r','why','both_r','_merge']].to_string())
