import pandas as pd, numpy as np, sys

SYMBOL        = "MUUSDT"
INTERVAL      = "60m"
LOOKBACK_DAYS = 360
LOWER_WICK_MIN= 0.60
RSI_MAX       = 10
OI_LOOKBACK   = 20
OI_DROP_MIN   = 0.70
RR            = 1.5
SL_BUFFER     = 0.001
FEE           = 0.0004

def get_data_binance(symbol, interval, days):
    import requests, time
    kl_url = "https://fapi.binance.com/fapi/v1/klines"
    oi_url = "https://fapi.binance.com/futures/data/openInterestHist"
    end = int(time.time()*1000); start = end - days*24*3600*1000
    kl=[]; cur=start
    while cur < end:
        r=requests.get(kl_url,params={"symbol":symbol,"interval":interval,
              "startTime":cur,"limit":1500},timeout=10); r.raise_for_status()
        d=r.json()
        if not d: break
        kl+=d; cur=d[-1][0]+1
    k=pd.DataFrame(kl,columns=["t","o","h","l","c","v","ct","qv","n","tb","tq","ig"])
    for col in ["o","h","l","c","v"]: k[col]=k[col].astype(float)
    k["t"]=pd.to_datetime(k["t"],unit="ms")
    r=requests.get(oi_url,params={"symbol":symbol,"period":"15m","limit":500},timeout=10)
    oi=pd.DataFrame(r.json()); oi["t"]=pd.to_datetime(oi["timestamp"],unit="ms")
    oi["oi"]=oi["sumOpenInterest"].astype(float)
    k=pd.merge_asof(k.sort_values("t"),oi[["t","oi"]].sort_values("t"),on="t")
    return k

def rsi(series, n=14):
    d=series.diff(); up=d.clip(lower=0); dn=-d.clip(upper=0)
    rs=up.ewm(alpha=1/n,adjust=False).mean()/dn.ewm(alpha=1/n,adjust=False).mean()
    return 100-100/(1+rs)

def backtest(k):
    k=k.copy().reset_index(drop=True)
    k["rsi"]=rsi(k["c"])
    rng=(k["h"]-k["l"]).replace(0,np.nan)
    lower_wick=(np.minimum(k["o"],k["c"])-k["l"])/rng
    k["wick_ok"]=lower_wick>=LOWER_WICK_MIN
    k["rsi_ok"]=k["rsi"]<RSI_MAX
    if "oi" in k and k["oi"].notna().any():
        oi_high=k["oi"].rolling(OI_LOOKBACK,min_periods=5).max()
        k["oi_ok"]=(oi_high-k["oi"])/oi_high>=OI_DROP_MIN
    else:
        k["oi_ok"]=True
    k["signal"]=k["wick_ok"]&k["rsi_ok"]&k["oi_ok"]

    trades=[]
    for i in k.index[k["signal"]]:
        if i+1>=len(k): continue
        entry=k.loc[i+1,"o"]
        sl=k.loc[i,"l"]*(1-SL_BUFFER)
        risk=entry-sl
        if risk<=0: continue
        tp=entry+RR*risk
        outcome=None
        for j in range(i+1,len(k)):
            if k.loc[j,"l"]<=sl: outcome=-risk; break
            if k.loc[j,"h"]>=tp: outcome= RR*risk; break
        if outcome is None: continue
        ret=(outcome/entry)-2*FEE
        trades.append(ret)
    return k,trades

def report(trades):
    if not trades:
        print("沒有任何訊號觸發 — 條件可能太嚴,或資料不足"); return
    t=np.array(trades); wins=t[t>0]; losses=t[t<=0]
    wr=len(wins)/len(t)
    avg_w=wins.mean() if len(wins) else 0
    avg_l=losses.mean() if len(losses) else 0
    exp=t.mean()
    print(f"總交易數 : {len(t)}")
    print(f"勝率     : {wr*100:.1f}%")
    print(f"平均獲利 : {avg_w*100:.3f}%  (每筆,已扣費)")
    print(f"平均虧損 : {avg_l*100:.3f}%")
    print(f"盈虧比   : {abs(avg_w/avg_l):.2f}" if avg_l else "盈虧比: NA")
    print(f"每筆期望 : {exp*100:.3f}%  <-- 正數才有edge")
    print(f"累積報酬 : {t.sum()*100:.1f}% (固定注金、未複利)")

if __name__=="__main__":
    print(f"=== 回測 {SYMBOL} {INTERVAL} 近{LOOKBACK_DAYS}天 ===")
    print(f"規則: 下引線>={LOWER_WICK_MIN}, RSI<{RSI_MAX}, OI回落>={OI_DROP_MIN*100:.0f}%, RR={RR}\n")
    try:
        k=get_data_binance(SYMBOL,INTERVAL,LOOKBACK_DAYS)
        print(f"[真實數據] 幣安抓到 {len(k)} 根K線\n")
    except Exception as e:
        print(f"[網路被擋] 連不上幣安: {type(e).__name__}")
        print("→ 改用模擬數據跑通引擎(結果僅供驗證邏輯,非真實edge)\n")
        np.random.seed(42); n=60*96
        price=100*np.exp(np.cumsum(np.random.normal(0,0.004,n)))
        hi=price*(1+np.abs(np.random.normal(0,0.003,n)))
        lo=price*(1-np.abs(np.random.normal(0,0.003,n)))
        op=price*(1+np.random.normal(0,0.001,n))
        k=pd.DataFrame({"t":pd.date_range("2025-01-01",periods=n,freq="15min"),
            "o":op,"h":np.maximum.reduce([op,hi,price]),
            "l":np.minimum.reduce([op,lo,price]),"c":price,"v":1,"oi":np.nan})
    k,trades=backtest(k)
    print(f"訊號觸發次數: {int(k['signal'].sum())}")
    report(trades)
