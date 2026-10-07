# -*- coding: utf-8 -*-
import sys, json
from datetime import date, datetime, time as dtime
import numpy as np
sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *
from zoneinfo import ZoneInfo
TPE, NY = ZoneInfo("Asia/Taipei"), ZoneInfo("America/New_York")
rows = [json.loads(l) for l in open(COV, encoding="utf-8") if l.strip()]
us = [r for r in rows if r.get("ticker") and not str(r["ticker"]).split(".")[0].isdigit()]
sd, _, _, _ = load_yahoo("SPY")
tdays = [date.fromisoformat(str(d)) for d in sd if str(d) >= "2026-06-01"]
cache = {}
cnt = {"before_eff": 0, "eq_eff_or_after": 0, "nomatch": 0}
bad = []
for r in us:
    t = r["ticker"]
    if t not in cache:
        d, a, c, _ = load_yahoo(t.replace(".", "-"))
        cache[t] = {str(x): float(v) for x, v in zip(d, c)}
    tny = datetime.fromisoformat(r["ts"]).replace(tzinfo=TPE).astimezone(NY)
    dny = tny.date()
    if dny in tdays and tny.time() < dtime(16, 0):
        eff = dny
    else:
        nx = [x for x in tdays if x > dny]
        eff = nx[0] if nx else None
    sp = float(r["spot"])
    best = None
    for x, v in cache[t].items():
        if abs(v - sp) / sp < 0.0005:
            dx = date.fromisoformat(x)
            if abs((dx - dny).days) <= 12 and (best is None or abs((dx - dny).days) < abs((best - dny).days)):
                best = dx
    if best is None:
        cnt["nomatch"] += 1
        continue
    if eff is not None and best >= eff:
        cnt["eq_eff_or_after"] += 1
        bad.append((t, r["ts"], tny.strftime("%Y-%m-%d %H:%M"), str(eff), str(best), sp))
    else:
        cnt["before_eff"] += 1
print(cnt)
for b in bad[:20]:
    print("  spot matches close at/after effective close:", b)
