import os,sys; sys.path.insert(0,os.getcwd())
import requests, numpy as np, pandas as pd, soxl_lab as L, soxl_lab3 as G
r=requests.get("https://fapi.binance.com/fapi/v1/exchangeInfo",timeout=30); r.raise_for_status(); s=[x for x in r.json()["symbols"] if x["symbol"]=="SOXLUSDT"][0]
print("用掉的額度",r.headers.get("x-mbx-used-weight-1m"),{k:s.get(k) for k in("status","contractType","marketTakeBound","triggerProtect","orderTypes","timeInForce")}); print({f["filterType"]:{k:v for k,v in f.items() if k!="filterType"} for f in s["filters"]})
k=pd.read_pickle(os.path.join(G.DIR,"perp_SOXLUSDT_1m.pkl"))[["open_time","open","high","low","close"]]; z=(k.low/k.close.shift(1)-1); t=L.ny(k.open_time,"ms"); u=(k.high/k.close.shift(1)-1)
print("1 分鐘根數",len(k),"|單分鐘最低相對前收 ≤ −3% 的分鐘數",int((z<=-.03).sum()),"最深 %.1f%%"%(100*z.min()),t[z.idxmin()],"|最高 ≥ +3% 的分鐘數",int((u>=.03).sum()),"最高 %.1f%%"%(100*u.max()))
