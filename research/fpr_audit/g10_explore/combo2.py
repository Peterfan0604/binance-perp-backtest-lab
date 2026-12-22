import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab as L, soxl_lab5 as Z
f=Z.frames()[1]; r,d=Z.market(f); w=Z.core(f)[0]; x=pd.Series(Z.account(w,r,d)[0],index=f.index); v=Z.realised(w,r,d)
b=pd.read_csv("research_out/soxl_lab/g8_trades.csv"); b=b[(b.strat=="B1")&(b.venue=="etf")]; dy=pd.to_datetime(b.day); mdd=lambda z:float((np.maximum.accumulate(np.maximum(np.cumsum(z),0))-np.cumsum(z)).max())
m=(x.index>=dy.min())&(x.index<=dy.max()); n=int(m.sum()); rng=np.random.default_rng(1); s=rng.integers(0,n-60,(3000,n//60+1)); i=(s[:,:,None]+np.arange(60)).reshape(3000,-1)[:,:n]
def bootmar(z,mult=1.):
    z=z-z.mean()*(1-mult); k=1260; e=np.cumsum(z[i[:,:k]],1); q=(np.maximum.accumulate(np.maximum(e,0),1)-e).max(1); return np.percentile(e[:,-1]/5/q,[10,50,90])
for c in (.0014,.0020):
    t=(b.gross-b.fund-c).to_numpy(); y=pd.Series(t,index=dy).groupby(level=0).sum().reindex(x.index).fillna(0)
    print(f"== B1 來回 {c:.2%}(核心固定 0.14%)")
    for nm,k,q in (("只有核心 1 倍",1,0),("只有 B1 25%",0,.25),("核心 1 倍 + B1 25%",1,.25),("核心 1 倍 + B1 12.5%",1,.125),("核心 0.5 倍 + B1 12.5%",.5,.125)):
        z=(k*x+q*y)[m].to_numpy(); T=np.r_[k*v,q*t]; T=T[T!=0]; g=z.reshape(-1); yy=pd.Series(g,index=x.index[m]); h=[z[(x.index[m]>=a)&(x.index[m]<e)] for a,e in (("2010","2018"),("2018","2027"))]; a5=bootmar(z,.7)
        print(f"  {nm:22s} S{g.mean()/g.std()*252**.5:+.2f} 年化{g.sum()/(n/252):+.1%} 回撤{mdd(g):.1%} MAR{g.sum()/(n/252)/mdd(g):.2f} 對帳單PF {L.pf(T):.2f}(n{len(T)}) 最差日{g.min():+.1%}|前半 S{h[0].mean()/h[0].std()*252**.5:+.2f} 後半 S{h[1].mean()/h[1].std()*252**.5:+.2f}|打 7 折 5 年 MAR {a5[0]:.2f}/{a5[1]:.2f}/{a5[2]:.2f}|正的年份 {(yy.groupby(yy.index.year).sum()>0).sum()}/{yy.index.year.nunique()}")
print("核心與 B1 的相關:日 %+.2f、月 %+.2f;核心最差 20 天當天 B1(25%%)平均 %+.2f%%"%(np.corrcoef(x[m],y[m])[0,1],np.corrcoef(x[m].groupby(x.index[m].strftime("%Y%m")).sum(),y[m].groupby(x.index[m].strftime("%Y%m")).sum())[0,1],25*y[m].iloc[np.argsort(x[m].to_numpy())[:20]].mean()))
