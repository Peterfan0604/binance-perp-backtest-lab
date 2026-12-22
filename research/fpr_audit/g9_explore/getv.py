import io, os, sys, zipfile, re, time, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from ls_vision import ls
D="https://data.binance.vision/"
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"vision"); os.makedirs(OUT,exist_ok=True)
S=requests.Session()
def rd(key):
    for k in range(5):
        try:
            r=S.get(D+key,timeout=60)
            if r.status_code==200: break
        except Exception as e: r=None
        time.sleep(1.5*(k+1))
    if r is None or r.status_code!=200: return None
    z=zipfile.ZipFile(io.BytesIO(r.content)); n=z.namelist()[0]
    raw=z.read(n); head=raw[:200].decode("utf-8","replace").split("\n")[0]
    hdr=0 if re.match(r"[a-zA-Z_]",head) else None
    return pd.read_csv(io.BytesIO(raw),header=hdr)
def get(kind,sym,iv=None,start="2026-05-01"):
    sub=f"{kind}/{sym}/" + (f"{iv}/" if iv else "")
    keys=[]; months=set()
    if kind not in("metrics","bookDepth"):
        for k in ls("data/futures/um/monthly/"+sub):
            k=k.split(" ")[0]
            if k.endswith(".zip"):
                m=re.search(r"(\d{4}-\d{2})\.zip",k).group(1)
                if m>=start[:7]: keys.append(k); months.add(m)
    if kind!="fundingRate":
        for k in ls("data/futures/um/daily/"+sub):
            k=k.split(" ")[0]
            if k.endswith(".zip"):
                m=re.search(r"(\d{4}-\d{2}-\d{2})\.zip",k).group(1)
                if m>=start and m[:7] not in months: keys.append(k)
    with ThreadPoolExecutor(8) as ex: fr=list(ex.map(rd,keys))
    miss=[k for k,f in zip(keys,fr) if f is None]
    if miss: print("MISS",kind,sym,len(miss),miss[:3])
    fr=[f for f in fr if f is not None]
    if not fr: return None
    if isinstance(fr[0].columns[0],(int,)) or not isinstance(fr[0].columns[0],str):
        cols=["open_time","open","high","low","close","volume","close_time","quote_volume","count","taker_buy_volume","taker_buy_quote_volume","ignore"]
        for i,f in enumerate(fr):
            if not isinstance(f.columns[0],str): f.columns=cols[:f.shape[1]]
    df=pd.concat(fr,ignore_index=True)
    return df
def kl(kind,sym,iv="1m",start="2026-05-01"):
    p=os.path.join(OUT,f"{kind}_{sym}_{iv}.pkl")
    if os.path.exists(p): return pd.read_pickle(p)
    df=get(kind,sym,iv,start)
    if df is None: return None
    keep=["open_time","open","high","low","close"]+([c for c in("volume","quote_volume","count","taker_buy_quote_volume") if c in df] if kind=="klines" else [])
    df=df[keep].astype({c:"float64" for c in keep[1:]}).drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    df.to_pickle(p); return df
def other(kind,sym,start="2026-05-01"):
    p=os.path.join(OUT,f"{kind}_{sym}.pkl")
    if os.path.exists(p): return pd.read_pickle(p)
    df=get(kind,sym,None,start); 
    if df is not None: df.to_pickle(p)
    return df
if __name__=="__main__":
    t0=time.time()
    for s in ("SOXLUSDT","SOXSUSDT"):
        for k in ("klines","indexPriceKlines","markPriceKlines","premiumIndexKlines"):
            d=kl(k,s); print(k,s,None if d is None else (len(d),pd.Timestamp(d.open_time.iloc[0],unit="ms"),pd.Timestamp(d.open_time.iloc[-1],unit="ms")),round(time.time()-t0)); 
        for k in ("metrics","fundingRate"):
            d=other(k,s); print(k,s,None if d is None else (len(d),d.columns.tolist()),round(time.time()-t0))
