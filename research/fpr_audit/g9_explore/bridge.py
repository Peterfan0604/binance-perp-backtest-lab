import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab3 as G, soxl_lab as L, qr_data
f=G.etf_frame("SOXX","SOXL",*G.SEEN); y=G.rd("SOXL"); f["ovh"]=y.high.reindex(f.index); full=y.close
own=pd.DataFrame(dict(c=full)); own["sma5"]=full.rolling(5).mean(); own["sma200"]=full.rolling(200).mean(); own["rsi2"]=qr_data.rsi(full,2)
yy=y.rename(columns=str); atr=qr_data.atr(yy,14).reindex(f.index); own=own.reindex(f.index)
px,op,lo=f.px.to_numpy(),f.px_op.to_numpy(),f.px_lo.to_numpy()
def run(sig,thr,entry,exit_,stop):
    q=own if sig=="SOXL" else f; e=((q.c>q.sma200)&(q.rsi2<thr)).to_numpy(); x=(q.c>q.sma5).to_numpy(); n=len(f); i=0;R=[]
    while i<n-2:
        if not e[i] or (stop and not np.isfinite(atr.iloc[i])): i+=1; continue
        p=px[i] if entry=="close" else op[i+1]; s=p-3*atr.iloc[i] if stop else -1; j=i+1
        while True:
            if lo[j]<=s: out=min(op[j],s); nxt=j; break
            if x[j] or j-i>=10 or j>=n-2: out=px[j] if exit_=="close" else op[j+1]; nxt=j if exit_=="close" else j; break
            j+=1
        R.append((f.index[i],out/p-1-G.FUND_DAY*(f.index[j]-f.index[i]).days-.0014)); i=max(nxt,i+1)
    r=pd.Series([v for _,v in R],index=[d for d,_ in R]); h=[L.pf(r[(r.index.year>=a)&(r.index.year<=b)]) for a,b in((2010,2018),(2019,2024),(2025,2026))]
    return f"n{len(r):3d} PF {L.pf(r):.2f} mean {r.mean():+.2%} | 10-18 {h[0]:.2f} 19-24 {h[1]:.2f} 25-26 {h[2]:.2f}"
print("G7 D2 原設定                      ",run("SOXL",10,"open","open",True))
print(" + 訊號改用 SOXX                  ",run("SOXX",10,"open","open",True))
print(" + 拿掉停損                       ",run("SOXX",10,"open","open",False))
print(" + 進場改當日收盤                 ",run("SOXX",10,"close","open",False))
print(" + 出場改當日收盤                 ",run("SOXX",10,"close","close",False))
print(" + 門檻 5(=公開規則多方)        ",run("SOXX",5,"close","close",False))
print("公開規則多方,隔日開盤進、收盤出   ",run("SOXX",5,"open","close",False))
print("公開規則多方,隔日開盤進出         ",run("SOXX",5,"open","open",False))
print("公開規則多方,訊號用 SOXL 自己     ",run("SOXL",5,"close","close",False))
print("公開規則多方 + 3ATR 停損           ",run("SOXX",5,"close","close",True))
print("公開規則多方,收盤進、隔日開盤出   ",run("SOXX",5,"close","open",False))
def runs(thr,entry,exit_):
    e=((f.c<f.sma200)&(f.rsi2>thr)).to_numpy(); x=(f.c<f.sma5).to_numpy(); n=len(f); i=0;R=[]
    while i<n-2:
        if not e[i]: i+=1; continue
        p=px[i] if entry=="close" else op[i+1]; j=i+1
        while not(x[j] or j-i>=10 or j>=n-2): j+=1
        out=px[j] if exit_=="close" else op[j+1]; R.append(-(out/p-1)-.0014); i=j
    r=np.array(R); return f"n{len(r):3d} PF {L.pf(r):.2f} mean {r.mean():+.2%}"
print("空方 RSI2>95:收盤進出",runs(95,"close","close")," | 隔日開盤進、收盤出",runs(95,"open","close")," | 隔日開盤進出",runs(95,"open","open"))
