import pandas as pd, numpy as np, json, sys
D='spot_cache/soxl/'
NY='America/New_York'
HM=['09:30','10:30','11:30','12:30','13:30','14:30','15:30']
BASE=0.0014; STRESS=0.0030

def load_etf():
    d=pd.read_csv(D+'yf_SOXL_1h.csv')
    d['dt']=pd.to_datetime(d.ts,unit='s',utc=True).dt.tz_convert(NY)
    d['day']=d.dt.dt.strftime('%Y-%m-%d'); d['hm']=d.dt.dt.strftime('%H:%M')
    return d

def load_perp15():
    k=pd.read_csv(D+'kl_SOXLUSDT_15m_720d.csv')
    k['ts']=k.open_time//1000
    return k.set_index('ts')

def build_days(perp_start='2026-05-15'):
    etf=load_etf()
    half=set(etf[etf.hm=='13:00'].day)
    days={}
    for day,g in etf.groupby('day'):
        g=g[g.hm.isin(HM)]
        if day in half:
            days[day]=dict(kind='half',close=None); continue
        g=g.set_index('hm')
        days[day]=dict(kind='full' if list(g.index)==HM else 'gap',venue='etf',g=g)
    k=load_perp15()
    out=[]
    for day in sorted(days):
        rec=days[day]
        if day<perp_start:
            if rec['kind']=='half':
                h=etf[etf.day==day]; out.append(dict(day=day,kind='half',venue='etf',close=float(h.close.iloc[-1]))); continue
            g=rec['g']
            out.append(dict(day=day,kind=rec['kind'],venue='etf',o=g.open.values.astype(float),h=g.high.values.astype(float),l=g.low.values.astype(float),c=g.close.values.astype(float),ts=g.ts.values.astype(float),close=float(g.close.iloc[-1])))
        else:
            o=[];h=[];l=[];c=[];ts=[];ok=True
            for hm in HM:
                t0=int(pd.Timestamp(day+' '+hm,tz=NY).timestamp())
                n=2 if hm=='15:30' else 4
                idx=[t0+900*i for i in range(n)]
                if not all(i in k.index for i in idx): ok=False; o.append(np.nan);h.append(np.nan);l.append(np.nan);c.append(np.nan);ts.append(t0); continue
                b=k.loc[idx]
                o.append(b.open.iloc[0]);h.append(b.high.max());l.append(b.low.min());c.append(b.close.iloc[-1]);ts.append(t0)
            kind='half' if rec['kind']=='half' else ('full' if ok else 'gap')
            r=dict(day=day,kind=kind,venue='perp',o=np.array(o,float),h=np.array(h,float),l=np.array(l,float),c=np.array(c,float),ts=np.array(ts,float))
            if kind=='half':
                t=int(pd.Timestamp(day+' 13:00',tz=NY).timestamp())-900
                r['close_13']=float(k.loc[t].close); r['close_16']=r['c'][-1]; r['close']=r['close_13']
            else: r['close']=r['c'][-1]
            out.append(r)
    return out

F=pd.read_csv(D+'fund_SOXLUSDT_720d.csv'); F['t']=F.fundingTime//1000
def funding(venue,side,t0,t1,mode='event'):
    if venue=='perp':
        s=F[(F.t>t0)&(F.t<=t1)].fundingRate.sum()
        return side*s
    if side<0: return 0.0
    if mode=='event':
        n=int(t1//28800)-int(t0//28800)
        return 0.00013*n
    return 0.00013*(t1-t0)/28800

def stats(r):
    r=np.asarray(r,float); w=r[r>0].sum(); l=-r[r<0].sum()
    return dict(n=len(r),pf=w/l if l>0 else np.inf,total=r.sum())
def seg(day):
    if '2024-02-01'<=day<='2025-03-31': return '開發'
    if '2025-04-01'<=day<='2026-05-14': return '驗證'
    if '2026-05-15'<=day<='2026-12-15': return '最終'
    return None

def run_i3(days,mult=1.0,look=14,fmode='event',sig_from='full',half_close='13'):
    tr=[]; full=[]
    prev=None
    for r in days:
        if r['kind']=='half':
            prev=r.get('close_16') if (half_close=='16' and 'close_16' in r) else r['close']; continue
        if r['kind']=='gap':
            prev=r['close'] if np.isfinite(r['close']) else prev; continue
        if len(full)>=look and prev is not None:
            hist=full[-look:]
            op=r['o'][0]; T=len(HM)
            pos=0; e=None;t0=None
            for i in range(0,T-1):
                sig=np.mean([abs(h['c'][i]/h['o'][0]-1) for h in hist])*mult
                up=max(op,prev)*(1+sig); dn=min(op,prev)*(1-sig)
                px=r['c'][i]
                want=1 if px>up else (-1 if px<dn else 0)
                if want!=pos:
                    xp=r['o'][i+1]; tt=r['ts'][i+1]
                    if pos: tr.append((r['day'],r['venue'],pos,t0,tt,e,xp,'flip'))
                    if want: e=xp;t0=tt
                    pos=want
            if pos: tr.append((r['day'],r['venue'],pos,t0,r['ts'][-1]+1800,e,r['c'][-1],'eod'))
        full.append(r); prev=r['close']
    df=pd.DataFrame(tr,columns='day venue side t0 t1 e x why'.split())
    df['fund']=[funding(v,s,a,b,fmode) for v,s,a,b in zip(df.venue,df.side,df.t0,df.t1)]
    df['gross']=df.side*(df.x/df.e-1)
    df['seg']=df.day.map(seg)
    return df

def run_i2(days,fmode='event',stopfill='stop'):
    tr=[]
    for r in days:
        if r['kind']!='full': continue
        hi,lo=r['h'][0],r['l'][0]
        for i in range(1,6):
            s=1 if r['c'][i]>hi else (-1 if r['c'][i]<lo else 0)
            if not s: continue
            e=r['o'][i+1]; t0=r['ts'][i+1]; stop=lo if s>0 else hi
            x=r['c'][-1]; t1=r['ts'][-1]+1800; why='eod'
            for j in range(i+1,7):
                if s>0 and r['l'][j]<=stop:
                    x=min(stop,r['o'][j]); t1=r['ts'][j]; why='stop'; break
                if s<0 and r['h'][j]>=stop:
                    x=max(stop,r['o'][j]); t1=r['ts'][j]; why='stop'; break
            tr.append((r['day'],r['venue'],s,t0,t1,e,x,why)); break
    df=pd.DataFrame(tr,columns='day venue side t0 t1 e x why'.split())
    df['fund']=[funding(v,s,a,b,fmode) for v,s,a,b in zip(df.venue,df.side,df.t0,df.t1)]
    df['gross']=df.side*(df.x/df.e-1); df['seg']=df.day.map(seg)
    return df

def report(df,name):
    res=json.load(open('research_out/soxl_lab/results.json',encoding='utf-8'))
    R=[s for s in res['strategies'] if s['name']==name][0]
    for sg in ['開發','驗證','最終','全期']:
        d=df[df.seg.notna()] if sg=='全期' else df[df.seg==sg]
        for cn,c in (('base',BASE),('stress',STRESS)):
            m=stats(d.gross-c-d.fund)
            t=(R['full'] if cn=='base' else R['full_stress']) if sg=='全期' else R['segments'][sg][cn]
            ok=m['n']==t['n'] and abs(m['pf']-t['pf'])<1e-6 and abs(m['total']-t['total'])<1e-8
            print(f"{name} {sg} {cn:6s} 我 n={m['n']:4d} PF={m['pf']:.6f} 總和={m['total']:+.6f} | 報告 n={t['n']:4d} PF={t['pf']:.6f} 總和={t['total']:+.6f} {'一致' if ok else '差異'}")

if __name__=='__main__':
    days=build_days()
    from collections import Counter
    print(Counter((d['venue'],d['kind']) for d in days)); print([ (d['day'],d['venue'],d['kind']) for d in days if d['kind']!='full'])
    a=run_i3(days); a.to_csv('fpr_audit/g7_verify/my_i3.csv',index=False); report(a,'I3')
    b=run_i2(days); b.to_csv('fpr_audit/g7_verify/my_i2.csv',index=False); report(b,'I2')
