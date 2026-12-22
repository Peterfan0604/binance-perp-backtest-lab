import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab3 as G, soxl_lab4 as M, soxl_lab5 as Z
ch=Z.basket("1980-01-01","1995-05-31"); C=pd.DataFrame({c:G.rd(c).close for c in Z.CHIPS}); C=C[(C.index>="1980-01-01")&(C.index<="1995-05-31")]; e=(1+C.pct_change(fill_method=None).clip(-.5,1).mean(axis=1).fillna(0)).cumprod()
for n,(h,l,c) in {"含盤中高低(IBS 會觸發)":(ch.high,ch.low,ch.close),"只有收盤(IBS 不觸發)":(e,e,e)}.items():
    x=pd.DataFrame(dict(high=h,low=l,close=c)); f=Z.triple(Z.indicators(h,l,c,c*0+10),x); w=Z.core(f)[1]; r,d=Z.market(f); p,H=Z.account(w,r,d); i=f.index; k=(i>="1981-01-01")&(i<="1994-05-03"); q=Z.rate(p[k]); print(n,"1981–1994 只有 A: S%+.2f 年化 %+.1f%% 回撤 %.0f%% 平均曝險 %.0f%%"%(q["sharpe"],100*q["ann"],100*q["mdd"],100*np.abs(H[k]).mean())); s=pd.Series(p,index=i); print("   逐年 %:",{int(y):round(100*v) for y,v in s.groupby(i.year).sum().items()})
print("收盤在當日高低的位置(1=最高):平均 %.2f,收在最高 10%% 的日子 %.0f%%、最低 10%% 的日子 %.0f%%"%(((ch.close-ch.low)/(ch.high-ch.low)).mean(),100*((ch.close-ch.low)/(ch.high-ch.low)>.9).mean(),100*((ch.close-ch.low)/(ch.high-ch.low)<.1).mean()))
