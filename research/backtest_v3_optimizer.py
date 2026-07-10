import pandas as pd, numpy as np, itertools
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SYMBOL        = "MUUSDT"
INTERVAL      = "1h"
LOOKBACK_DAYS = 30
FEE           = 0.0004
SL_BUFFER     = 0.001
MIN_SAMPLE    = 30
TRADE_HOURS   = None

GRID = {
    "LOWER_WICK_MIN": [0.2, 0.3, 0.4],
    "RSI_MAX":        [35, 40, 45, 50],
    "OI_DROP_MIN":    [0.05, 0.1, 0.15],
    "OI_LOOKBACK":    [12, 24, 48],
    "RR":             [1.0, 1.5, 2.0],
}

def get_data_binance(symbol, interval, days):
    import requests, time
    kl_url="https://fapi.binance.com/fapi/v1/klines"
    oi_url="https://fapi.binance.com/futures/data/openInterestHist"
    end=int(time.time()*1000); start=end-days*24*3600*1000
    kl=[]; cur=start
    while cur<end:
        r=requests.get(kl_url,params={"symbol":symbol,"interval":interval,
            "startTime":cur,"limit":1500},timeout=10); r.raise_for_status()
        d=r.json()
        if not d: break
        kl+=d; cur=d[-1][0]+1
    k=pd.DataFrame(kl,columns=["t","o","h","l","c","v","ct","qv","n","tb","tq","ig"])
    for col in ["o","h","l","c","v"]: k[col]=k[col].astype(float)
    k["t"]=pd.to_datetime(k["t"],unit="ms")
    period="1h" if interval=="60m" else interval
    oi_all=[]; cur=start
    for _ in range(30):
        r=requests.get(oi_url,params={"symbol":symbol,"period":period,
            "limit":500,"startTime":cur},timeout=10)
        if r.status_code!=200: break
        d=r.json()
        if not d: break
        oi_all+=d; cur=d[-1]["timestamp"]+1
        if cur>=end: break
    if oi_all:
        oi=pd.DataFrame(oi_all); oi["t"]=pd.to_datetime(oi["timestamp"],unit="ms")
        oi["oi"]=oi["sumOpenInterest"].astype(float)
        k=pd.merge_asof(k.sort_values("t"),oi[["t","oi"]].sort_values("t"),
                        on="t",tolerance=pd.Timedelta(period),direction="backward")
    else: k["oi"]=np.nan
    return k

def rsi(s,n=14):
    d=s.diff(); up=d.clip(lower=0); dn=-d.clip(upper=0)
    rs=up.ewm(alpha=1/n,adjust=False).mean()/dn.ewm(alpha=1/n,adjust=False).mean()
    return 100-100/(1+rs)

def precompute(k):
    k=k.copy().reset_index(drop=True)
    k["rsi"]=rsi(k["c"])
    rng=(k["h"]-k["l"]).replace(0,np.nan)
    k["lw"]=(np.minimum(k["o"],k["c"])-k["l"])/rng
    if TRADE_HOURS:
        h=k["t"].dt.hour; k["hour_ok"]=(h>=TRADE_HOURS[0])&(h<TRADE_HOURS[1])
    else: k["hour_ok"]=True
    return k

def run_one(k, wick, rsi_max, oi_drop, oi_lb, rr):
    wick_ok=k["lw"]>=wick
    rsi_ok=k["rsi"]<rsi_max
    if k["oi"].notna().any():
        oi_high=k["oi"].rolling(oi_lb,min_periods=5).max()
        oi_ok=((oi_high-k["oi"])/oi_high>=oi_drop)&k["oi"].notna()
    else:
        oi_ok=pd.Series(False,index=k.index)
    sig=wick_ok&rsi_ok&oi_ok&k["hour_ok"]
    trades=[]
    idx=k.index[sig]
    arr_l=k["l"].values; arr_h=k["h"].values; arr_o=k["o"].values
    for i in idx:
        if i+1>=len(k): continue
        entry=arr_o[i+1]; sl=arr_l[i]*(1-SL_BUFFER); risk=entry-sl
        if risk<=0: continue
        tp=entry+rr*risk; out=None
        for j in range(i+1,len(k)):
            if arr_l[j]<=sl: out=-risk; break
            if arr_h[j]>=tp: out=rr*risk; break
        if out is None: continue
        trades.append((out/entry)-2*FEE)
    if not trades: return None
    t=np.array(trades); wins=t[t>0]
    return {"n":len(t),"wr":len(wins)/len(t),"exp":t.mean(),
            "cum":t.sum(),"params":(wick,rsi_max,oi_drop,oi_lb,rr)}

def optimize(k):
    k=precompute(k)
    combos=list(itertools.product(*GRID.values()))
    print(f"掃描 {len(combos)} 種參數組合...\n")
    results=[]
    for wick,rsi_max,oi_drop,oi_lb,rr in combos:
        r=run_one(k,wick,rsi_max,oi_drop,oi_lb,rr)
        if r: results.append(r)
    if not results:
        print("❌ 所有組合都湊不出訊號 — 檢查OI資料是否抓到"); return
    valid=[r for r in results if r["n"]>=MIN_SAMPLE]
    print(f"有觸發的組合: {len(results)} / 樣本達標(>={MIN_SAMPLE})的: {len(valid)}\n")
    if not valid:
        print(f"⚠️ 沒有任何組合樣本數達標。代表這類訊號在{SYMBOL}本來就極稀少,")
        print("   不適合做高頻參數優化。建議換標的、放寬條件、或加長資料。")
        best=sorted(results,key=lambda x:x["exp"],reverse=True)[:5]
        print("\n(僅供參考,樣本不足,勿信)前5組:")
    else:
        best=sorted(valid,key=lambda x:x["exp"],reverse=True)[:5]
        print("="*60)
        print("最佳參數組合(樣本達標 + EV由高到低):")
        print("="*60)
    for i,r in enumerate(best,1):
        w,rm,od,ol,rr=r["params"]
        flag="✅" if r["exp"]>0 else "❌負EV"
        print(f"\n#{i} {flag}")
        print(f"  下引線>={w} RSI<{rm} OI回落>={od*100:.0f}% 回看{ol}根 RR={rr}")
        print(f"  樣本{r['n']}筆 勝率{r['wr']*100:.1f}% 每筆EV{r['exp']*100:.3f}% 累積{r['cum']*100:.1f}%")
    pos=[r for r in valid if r["exp"]>0] if valid else []
    print("\n"+"="*60)
    if pos:
        b=pos[0] if (valid and pos[0] in valid) else max(pos,key=lambda x:x["exp"])
        b=max(pos,key=lambda x:x["exp"])
        w,rm,od,ol,rr=b["params"]
        print(f"結論:找到 {len(pos)} 組正EV且樣本足夠的參數。最佳:")
        print(f"  下引線>={w}, RSI<{rm}, OI回落>={od*100:.0f}%, 回看{ol}根, RR={rr}")
        print(f"  → 樣本{b['n']}筆, 勝率{b['wr']*100:.1f}%, 每筆EV{b['exp']*100:.3f}%")
        print("  注意:這是『歷史最佳』,實盤前務必再做樣本外(out-of-sample)驗證,慎防過度擬合。")
    else:
        print("結論:在樣本足夠的組合裡,沒有一組是正EV。")
        print("→ 這套『下引線+RSI+OI回落』多單邏輯,在此標的可能本身就沒有edge。")
        print("→ 別再調參數硬湊(那是過度擬合),該考慮換策略邏輯。")

if __name__=="__main__":
    print("⚠ DEPRECATED:本檔為全段樣本內優化(無 OOS/多重檢定),結論勿直接採用;現役研究入口=research.py(iter80 標記)\n")
    print(f"=== {SYMBOL} {INTERVAL} 近{LOOKBACK_DAYS}天 參數優化 ===\n")
    try:
        k=get_data_binance(SYMBOL,INTERVAL,LOOKBACK_DAYS)
        print(f"[真實數據] 抓到 {len(k)} 根K線, OI覆蓋 {k['oi'].notna().mean()*100:.0f}%\n")
        if k['oi'].notna().mean()<0.5:
            print("⚠️ OI覆蓋率低(幣安OI約僅30天)。OI條件在多數歷史未生效,")
            print("   建議把LOOKBACK_DAYS改成30天做純OI驗證,或接受OI條件僅近期有效。\n")
    except Exception as e:
        print(f"[網路被擋] {type(e).__name__} — 此環境連不到幣安,改模擬數據(結果非真實)\n")
        np.random.seed(7); n=LOOKBACK_DAYS*24
        price=100*np.exp(np.cumsum(np.random.normal(0,0.006,n)))
        op=price*(1+np.random.normal(0,0.001,n))
        hi=np.maximum.reduce([op,price])*(1+np.abs(np.random.normal(0,0.004,n)))
        lo=np.minimum.reduce([op,price])*(1-np.abs(np.random.normal(0,0.004,n)))
        k=pd.DataFrame({"t":pd.date_range("2024-06-01",periods=n,freq="h"),
            "o":op,"h":hi,"l":lo,"c":price,"v":1,"oi":np.nan})
    optimize(k)
