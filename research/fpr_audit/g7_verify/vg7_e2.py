import pandas as pd, numpy as np, json, datetime as dt
D='spot_cache/soxl/'
P=dict(fast=10,slow=50,atr_mult=2.0,rr=2.0,be=1.0,trail_k=3.0,max_hold=48)

def dead(ts_ms):
    t=pd.to_datetime(ts_ms,unit='ms',utc=True)
    wd=t.weekday(); return (wd==4 and t.hour>=20) or wd in (5,6)

def indicators(df):
    c=df.close
    ef=c.ewm(span=P['fast'],adjust=False).mean(); es=c.ewm(span=P['slow'],adjust=False).mean()
    up=(ef>es)&(ef.shift(1)<=es.shift(1)); dn=(ef<es)&(ef.shift(1)>=es.shift(1))
    pc=c.shift(1)
    tr=np.maximum.reduce([(df.high-df.low).values,(df.high-pc).abs().fillna(0).values,(df.low-pc).abs().fillna(0).values])
    tr[0]=df.high.iloc[0]-df.low.iloc[0]
    atr=pd.Series(tr).ewm(alpha=1/14,adjust=False).mean().values
    return up.values,dn.values,atr

def run(df,dead_close,dead_open):
    o,h,l,c=(df[k].values for k in ('open','high','low','close'))
    L,S,A=indicators(df); n=len(df); out=[]; i=0
    while i<n-1:
        s=1 if L[i] else (-1 if S[i] else 0)
        if s==0 or not (A[i]>0): i+=1; continue
        e=i+1
        if dead_open[e]: i+=1; continue
        en=o[e]; a=A[i]; dist=P['atr_mult']*a
        sl=en-s*dist; tp=en+s*P['rr']*dist; sl0=sl; ext=en
        lived=0; jmax=n-1
        for j in range(e,n):
            if not dead_close[j]:
                lived+=1
                if lived>=P['max_hold']: jmax=j; break
        res=None
        for j in range(e,jmax+1):
            if s==1:
                if l[j]<=sl: res=(j,min(sl,o[j]),'sl'); break
                if h[j]>=tp: res=(j,tp,'tp'); break
                ext=max(ext,h[j])
                if ext-en>=P['be']*a: sl=max(sl,en)
                sl=max(sl,ext-P['trail_k']*a)
            else:
                if h[j]>=sl: res=(j,max(sl,o[j]),'sl'); break
                if l[j]<=tp: res=(j,tp,'tp'); break
                ext=min(ext,l[j])
                if en-ext>=P['be']*a: sl=min(sl,en)
                sl=min(sl,ext+P['trail_k']*a)
        if res is None: res=(jmax,c[jmax],'time')
        x,xp,why=res
        if why=='sl': why='stop' if abs(sl-sl0)<1e-12 else ('breakeven' if abs(sl-en)<1e-9 else 'trail')
        out.append(dict(i=i,e=e,x=x,side=s,en=en,xp=xp,why=why,t0=int(df.open_time.iloc[e]),t1=int(df.close_time.iloc[x])))
        i=x+1
    return pd.DataFrame(out)

def stats(r):
    r=np.asarray(r,float); w=r[r>0].sum(); lo=-r[r<0].sum()
    return dict(n=len(r),pf=(w/lo if lo>0 else np.inf),total=float(r.sum()))

if __name__=='__main__':
    k=pd.read_csv(D+'kl_SOXLUSDT_1h_720d.csv')
    print('最後一根 1h 收盤時間',pd.to_datetime(k.close_time.iloc[-1],unit='ms',utc=True),' 檔案修改時間(本機)見 ls')
    dc=np.array([dead(t) for t in k.close_time]); do=np.array([dead(t) for t in k.open_time])
    T=run(k,dc,do)
    F=pd.read_csv(D+'fund_SOXLUSDT_720d.csv')
    ft=F.fundingTime.values; fr=F.fundingRate.values
    T['fund_incl']=[s*fr[(ft>=a)&(ft<=b)].sum() for s,a,b in zip(T.side,T.t0,T.t1)]
    T['gross']=T.side*(T.xp/T.en-1)
    cut=int(dt.datetime(2026,9,28,11,tzinfo=dt.timezone.utc).timestamp()*1000)
    R=[s for s in json.load(open('research_out/soxl_lab/results.json',encoding='utf-8'))['strategies'] if s['name']=='E2'][0]
    for lab,m in (('最終(進場>cutoff)',T[T.t0>cut]),('最終(進場>=cutoff)',T[T.t0>=cut]),('cutoff前',T[T.t0<cut])):
        for cn,cst in (('base',.0014),('stress',.003)):
            s=stats(m.gross-cst-m.fund_incl); print(lab,cn,s)
    print('報告 最終',R['segments']['最終']['base']['n'],R['segments']['最終']['base']['pf'],R['segments']['最終']['base']['total'],'| stress',R['segments']['最終']['stress']['pf'],'| before_cutoff',R['before_cutoff']['n'],R['before_cutoff']['pf'])
    m=T[T.t0>cut]
    for sd in (1,-1): print('最終 side',sd,stats((m.gross-.0014-m.fund_incl)[m.side==sd]))
    T.to_csv('fpr_audit/g7_verify/my_e2_perp.csv',index=False)
