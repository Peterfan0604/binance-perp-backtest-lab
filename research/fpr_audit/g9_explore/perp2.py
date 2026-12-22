import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab3 as G, soxl_lab as L, qr_data
k=pd.read_pickle(os.path.join(G.DIR,"perp_SOXLUSDT_1m.pkl")); y=G.rd("SOXL").close; x=G.rd("SOXX").close
ft,fr=np.loadtxt(os.path.join(G.DIR,"funding_SOXLUSDT.csv"),delimiter=",",skiprows=1,unpack=True); fund=L.fund_real(ft,fr)
d=G.perp_days(k,{pd.Timestamp("2026-11-27")}); d=d[d.index.isin(y.index)]
prevL,prevX=y.shift(1).reindex(d.index),x.shift(1).reindex(d.index); est=prevX*(1+(d.p/prevL-1)/3); print("SOXX 15:59 推估 vs 收盤: 平均差 %.3f%% sd %.3f%%"%(((est/x.reindex(d.index)-1).mean())*100,((est/x.reindex(d.index)-1).std())*100))
rows=[]
for t in d.index:
    h=pd.concat([x[x.index<t],pd.Series([est[t]],index=[t])]).iloc[-600:]; lr=np.log(h).diff()
    rows.append(dict(day=t,c=h.iloc[-1],sma5=h.iloc[-5:].mean(),sma200=h.iloc[-200:].mean(),rsi2=qr_data.rsi(h,2).iloc[-1],z3=np.log(h.iloc[-1]/h.iloc[-4])/(lr.iloc[-20:].std()*3**.5)))
f=pd.DataFrame(rows).set_index("day"); f["px"],f["after"],f["t"]=d.before,d.after,d.t; f["px_lo"]=d.l; f["px_hi"]=d.h; f["px_op"]=np.nan
ref=G.feats(*[G.rd("SOXX")[c] for c in("open","high","low","close")],x*0+20).reindex(f.index)
R={"RSI2 公開規則":lambda q:[(1,(q.c>q.sma200)&(q.rsi2<5),q.c>q.sma5),(-1,(q.c<q.sma200)&(q.rsi2>95),q.c<q.sma5)],"z3 規則 R":lambda q:G.rule_r(q)}
for nm,rule in R.items():
    same=[(a[1]==b[1]).mean() for a,b in zip(rule(f),rule(ref))]; print(f"\n== {nm}  15:59 訊號與官方收盤訊號一致率 多 {same[0]:.1%} 空 {same[1]:.1%}")
    for col in ("px","after"):
        g=f.assign(px=f[col]); T=[]
        for s,e,xx in rule(g):
            t=G.sim(g,e,xx,side=s); 
            if len(t): t["fund"]=[fund(d.t.iloc[i]/1000,d.t.iloc[i+h]/1000,s) for i,h in zip(t.row,t.hold)]; T.append(t)
        t=pd.concat(T).sort_values("day"); t["net"]=L.net(t,"base"); print(f"  成交@{'15:59' if col=='px' else '16:00'} n={len(t)} PF={L.pf(t.net):.2f} 合計 {t.net.sum():+.1%}  多 {L.pf(t.net[t.side>0]):.2f}(n{(t.side>0).sum()}) 空 {L.pf(t.net[t.side<0]):.2f}(n{(t.side<0).sum()})")
        if col=="px": print(t[["day","out","side","hold","gross","fund","net","mae","why"]].round(4).to_string(index=False))
print("\n最新:",f.iloc[-1][["c","sma5","sma200","rsi2","z3"]].round(2).to_dict(), "日期",f.index[-1].date()); l=ref.dropna(subset=["c"]).iloc[-1]; 
z=G.feats(*[G.rd("SOXX")[c] for c in("open","high","low","close")],x*0+20).iloc[-1]; print("12-21 收盤:",z[["c","sma5","sma200","rsi2","z3","rv20"]].round(3).to_dict())
