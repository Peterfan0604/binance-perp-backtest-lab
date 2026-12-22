import os; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10")
import numpy as np, pandas as pd
q=pd.read_pickle(os.path.join(H,"perp_pos.pkl")); B="C:/Users/peter/Documents/Claude/Projects/Financial Analysis/binanceTradeGUI/backtst/spot_cache/soxl/g9/"
ft,fr_=np.loadtxt(B+"funding_SOXLUSDT.csv",delimiter=",",skiprows=1,unpack=True); cs=np.r_[0,np.cumsum(fr_)]; px=q.px.to_numpy(); t=q.t.to_numpy(); fd=np.r_[0,cs[np.searchsorted(ft,t[1:],"right")]-cs[np.searchsorted(ft,t[:-1],"right")]]
def run(w,band=.25,cost=.0007):
    h=0; out=[]; H_=[]
    for i in range(len(q)):
        g=h*(px[i]/px[i-1]-1)-h*fd[i] if i else 0; h=h*px[i]/px[i-1] if i else 0
        if (w[i]==0 and h) or w[i]*h<0 or abs(w[i]-h)>band*max(abs(w[i]),abs(h),1e-9): g-=abs(w[i]-h)*cost; h=w[i]
        out.append(g); H_.append(h)
    return np.array(out),np.array(H_)
k=np.minimum(1,.02/q.sd.to_numpy())
for nm,w in (("核心 A+1.23B",(q.A+1.23*q.B)*k),("只有 A",q.A*k),("只有 B",1.23*q.B*k),("長抱 SOXL(同樣波動縮放)",k*1.0)):
    o,h=run(np.asarray(w)); e=np.cumsum(o); dd=(np.maximum.accumulate(np.maximum(e,0))-e).max(); print(f"{nm:26s} 7 個月合計 {e[-1]:+.1%} 回撤 {dd:.1%} 平均曝險 {np.abs(h).mean():.2f} 最大 {np.abs(h).max():.2f}")
o,h=run(np.asarray((q.A+1.23*q.B)*k)); print("逐月:",{m:round(100*float(x),1) for m,x in pd.Series(o,index=q.index).groupby(q.index.strftime('%Y-%m')).sum().items()}); print("SOXL 永續價",round(px[0],1),"→",round(px[-1],1)); print("現在(12-18 收盤)目標部位 %.1f%% 權益"%(100*float(((q.A+1.23*q.B)*k).iloc[-1])))
