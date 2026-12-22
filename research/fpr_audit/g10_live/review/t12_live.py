# -*- coding: utf-8 -*-
import os, sys, json, time
from datetime import datetime, timezone
sys.path.insert(0, os.environ["PT_DIR"])
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
TMP = os.path.join(os.environ["REVIEW_TMP"], "..", "yf_live")
os.makedirs(TMP, exist_ok=True)
import soxl_avg as A

if sys.argv[1] == "fetch":
    now = int(time.time())
    for k, u in A.YF_SOURCES:
        t0 = time.time()
        url = A.YF_URL % (u, now - A.YF_DAYS * 86400, now)
        obj = A.yahoo_get(u, now - A.YF_DAYS * 86400, now)
        json.dump({"fetched": now, "url": url, "obj": obj}, open(os.path.join(TMP, f"{k.replace('^', '_')}.json"), "w", encoding="utf-8"))
        print(k, "OK", round(time.time() - t0, 2), "s", "bytes~", len(json.dumps(obj)))
        time.sleep(1.0)
else:
    import numpy as np, pandas as pd
    q, fetched = {}, None
    for k, u in A.YF_SOURCES:
        d = json.load(open(os.path.join(TMP, f"{k.replace('^', '_')}.json"), encoding="utf-8"))
        obj, fetched = d["obj"], d["fetched"]
        res = obj["chart"]["result"][0]
        meta = res.get("meta", {})
        ts, qq = res["timestamp"], res["indicators"]["quote"][0]
        nulls = sum(1 for i in range(len(ts)) if any(qq[c][i] is None for c in ("open", "high", "low", "close")))
        rows = A.yahoo_rows(obj)
        q[k] = rows
        fmt = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"== {k}: {len(ts)} 個 timestamp、解析後 {len(rows)} 列、缺值列 {nulls};meta: regularMarketTime={fmt(meta.get('regularMarketTime', 0))} "
              f"regularMarketPrice={meta.get('regularMarketPrice')} exchangeTimezoneName={meta.get('exchangeTimezoneName')} dataGranularity={meta.get('dataGranularity')} "
              f"currentTradingPeriod.regular={ {a: fmt(b) if isinstance(b, int) else b for a, b in (meta.get('currentTradingPeriod', {}).get('regular', {})).items() if a in ('start', 'end')} }")
        print("   最後 3 個 timestamp:", [(fmt(ts[i]), qq["open"][i], qq["high"][i], qq["low"][i], qq["close"][i]) for i in range(len(ts) - 3, len(ts))])
        print("   解析後最後 3 列:", rows[-3:])
        days = [r[0] for r in rows]
        print("   日期重複:", len(days) - len(set(days)), "| 抓的時間:", fmt(fetched), "= 紐約", A.ny_date(fetched * 1000))
        print("   URL:", d["url"])
    today = A.ny_date(fetched * 1000).isoformat()
    prev = A.prev_session(A.ny_date(fetched * 1000))["date"]
    print("今天(紐約)", today, "前一個交易日", prev)
    soxl_today = [r for r in q["SOXL"] if r[0] == today]
    if soxl_today:
        perp = soxl_today[-1][3]
        for official in (False,):
            try:
                x, vix, info = A.frame(q, today, prev, perp, official)
                v = A.advice(x, vix)
                print(f"模組:frame 合格(rows={info['rows']} est={info['est']:.2f} yahoo_last={info['yahoo_last']:.2f} 高 {info['high']:.2f} 低 {info['low']:.2f})→ 目標 {v['target']:+.6f} a={v['a']:+.4f} b={v['b']:+.4f} sd={v['sd']:.4f} ac={v['ac']:+.4f} vix={v['vix']}")
                sys.path.insert(0, os.environ["QR_RESEARCH_DIR"]); os.chdir(os.environ["QR_RESEARCH_DIR"])
                import soxl_lab5 as Z
                r = Z.advice(x, vix, pd.Timestamp.now(tz="America/New_York"))
                print(f"研究倉 advice 吃同一份輸入:目標 {r['target']:+.6f}(差 {abs(r['target'] - v['target']):.3g})")
            except A.NotReady as e:
                print("模組:資料不合格 →", e.why, e.detail)
    else:
        print("SOXL 沒有今天那一列:", q["SOXL"][-1])
    for k in q:
        print(k, "今天那一列:", [r for r in q[k] if r[0] == today])
