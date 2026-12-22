import pandas as pd, numpy as np, json
B="C:/Users/peter/Documents/Claude/Projects/Financial Analysis/binanceTradeGUI/backtst/research_out/soxl_lab/"
t=pd.read_csv(B+"trades.csv"); t["net"]=t.gross-t.fund-.0014
for s in ("D1","D2"):
    for v in ("etf","perp"):
        x=t[(t.strat==s)&(t.venue==v)]; print(s,v,len(x)); 
        if s=="D1": print(x[["day","hold","e","x","why","net"]].to_string())
d=pd.read_csv("yf/SOXL.csv"); d["m"]=d.day.str[:7]; s=pd.read_csv("yf/SOXX.csv"); s["r"]=np.log(s.close).diff(); s["m"]=s.day.str[:7]
q=d[d.day>="2025-06"].groupby("m").close.agg(["first","last","min","max"]).join(s.groupby("m").agg(soxx=("close","last"),sd=("r","std"))); q["annvol"]=q.sd*252**.5; print(q.round(3).to_string())
