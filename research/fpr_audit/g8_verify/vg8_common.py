# -*- coding: utf-8 -*-
import sys, json
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
D='spot_cache/soxl/'
NY='America/New_York'
BASE,STRESS=0.0014,0.0030
def daily(sym):
    d=pd.read_csv(D+f'yf_{sym}_1d.csv')
    t=pd.to_datetime(d.ts,unit='s',utc=True).dt.tz_convert(NY)
    d['day']=t.dt.strftime('%Y-%m-%d')
    return d
def pf(x):
    x=np.asarray(x,float); g=x[x>0].sum(); l=-x[x<0].sum()
    return g/l if l>0 else np.inf
def summ(g,fund,rt):
    n=np.asarray(g)-np.asarray(fund)-rt
    c=np.cumsum(n); mdd=(np.maximum.accumulate(np.r_[0,c])[1:]-c).max()
    return dict(n=len(n),pf=round(pf(n),6),win=round((n>0).mean(),4),mean=round(n.mean(),7),total=round(n.sum(),5),mdd=round(mdd,5),worst=round(n.min(),5))
def b1_daily(d,k=1.0,look=14,prevcol='close'):
    o,h,l,c=[d[x].values for x in('open','high','low','close')]
    r=np.abs(c/o-1)
    rows=[]
    for i in range(look,len(d)):
        s=r[i-look:i].mean()
        if not np.isfinite(s): continue
        pc=d[prevcol].values[i-1]
        U=max(o[i],pc)*(1+k*s); L=min(o[i],pc)*(1-k*s)
        hu,hl=h[i]>=U,l[i]<=L
        if hu and hl:
            a,b=L/U-1,1-U/L
            side=-1 if b<a else 1; g=min(a,b); both=True
        elif hu: side,g,both=1,c[i]/U-1,False
        elif hl: side,g,both=-1,1-c[i]/L,False
        else: continue
        rows.append((d.day[i],side,g,both,0.00013 if side>0 else 0.0,U,L,s,o[i],pc,c[i]))
    return pd.DataFrame(rows,columns='day side gross both fund U L sigma o pc c'.split())
