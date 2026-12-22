import pandas as pd, numpy as np
V="vision/"
SY=["SOXLUSDT","SOXSUSDT","QQQUSDT","SPYUSDT","NVDAUSDT","MUUSDT","SNDKUSDT","AMDUSDT","INTCUSDT","AVGOUSDT","TSMUSDT","MRVLUSDT","ARMUSDT","TQQQUSDT","SKHYNIXUSDT","MSTRUSDT","BTCUSDT"]
def closes(sy=SY,col="close",start="2026-05-15 14:00"):
    s0=pd.Timestamp(start,tz="UTC").value//10**6
    out={}
    for s in sy:
        k=pd.read_pickle(V+f"klines_{s}_1m.pkl").set_index("open_time")[col]
        out[s[:-4]]=k[k.index>=s0].astype("float32" if col!="close" else "float64")
    d=pd.DataFrame(out); 
    return d
def ny(idx): return pd.DatetimeIndex(pd.to_datetime(np.asarray(idx),unit="ms",utc=True)).tz_convert("America/New_York")
def sess(ts):
    dow=ts.dayofweek.to_numpy(); hm=(ts.hour*60+ts.minute).to_numpy(); wk=dow<5
    s=np.full(len(ts),"closed",object)
    s[wk&(hm>=570)&(hm<960)]="RTH"; s[wk&(hm>=240)&(hm<570)]="pre"; s[wk&(hm>=960)&(hm<1200)]="post"
    s[((dow<4)|(dow==6))&(hm>=1200)]="ovn"; s[wk&(hm<240)]="ovn"
    return s,hm,dow
