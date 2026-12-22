import requests,time,pandas as pd,os,sys
from concurrent.futures import ThreadPoolExecutor
os.makedirs("yf",exist_ok=True)
def y(t):
    p=f"yf/{t.replace('^','_')}.csv"
    if os.path.exists(p): return t,pd.read_csv(p)
    for k in range(4):
        r=requests.get("https://query1.finance.yahoo.com/v8/finance/chart/"+t.replace("^","%5E"),params=dict(interval="1d",period1=0,period2=int(time.time()),events="div,splits"),headers={"User-Agent":"Mozilla/5.0"},timeout=30)
        if r.status_code==200: break
        time.sleep(2*(k+1))
    if r.status_code!=200: return t,None
    res=r.json()["chart"]["result"][0]; q=res["indicators"]["quote"][0]
    d=pd.DataFrame({"ts":res["timestamp"],**{c:q[c] for c in("open","high","low","close","volume")}}); d["adj"]=res["indicators"].get("adjclose",[{"adjclose":q["close"]}])[0]["adjclose"]
    d["day"]=pd.to_datetime(d.ts,unit="s",utc=True).dt.tz_convert("America/New_York").dt.date
    d=d.dropna(subset=["close"]); d.to_csv(p,index=False); return t,d
if __name__=="__main__":
    T=sys.argv[1:]
    with ThreadPoolExecutor(4) as ex:
        for t,d in ex.map(y,T):
            print(t,None if d is None else (len(d),d.day.iloc[0],d.day.iloc[-1]))
