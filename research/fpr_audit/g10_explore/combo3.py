import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab5 as Z
f=Z.frames()[1]; x=pd.Series(Z.account(Z.core(f)[0],*Z.market(f))[0],index=f.index); b=pd.read_csv("research_out/soxl_lab/g8_trades.csv"); b=b[(b.strat=="B1")&(b.venue=="etf")]; dy=pd.to_datetime(b.day); m=(x.index>=dy.min())&(x.index<=dy.max()); a=x[m].to_numpy(); a6=a-a.mean()+.6*a.std()/252**.5; q=Z.scale(f.sd.shift(1))[m]
for c in (.0020,.0014):
    y=pd.Series((b.gross-b.fund-c).to_numpy(),index=dy).groupby(level=0).sum().reindex(x.index).fillna(0)[m].to_numpy()
    for nm,z in (("核心",a),("核心+B1 25%",a+.25*y),("核心降到0.6",a6),("核心降到0.6+B1 25%",a6+.25*y),("B1 同樣波動縮放",y*q)): v=Z.rate(z); bt=Z.mar_boot(z,5,reps=1500)["mar"]; print(f"B1 來回 {c:.2%} {nm:20s} S{v['sharpe']:+.2f} 年化{v['ann']:+.1%} 回撤{v['mdd']:.1%} MAR{v['mar']:.2f} | 5 年 MAR 中位 {bt[1]:.2f}")
