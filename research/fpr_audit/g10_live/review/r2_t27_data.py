# -*- coding: utf-8 -*-
import os, sys
from datetime import date, timedelta
sys.path.insert(0, os.environ["PT_DIR"])
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import numpy as np
import soxl_avg as A
import soxl_b1 as B
import pt_guards as G


def tdays(day, n):
    out, d = [], day
    while len(out) < n:
        d -= timedelta(days=1)
        ok = (B.session(d) is not None) if d.year in G.US_HOLIDAY_YEARS else d.weekday() < 5
        if ok:
            out.append(d)
    return out[::-1]


def base(today, n=1300, seed=3):
    rng = np.random.RandomState(seed)
    r = rng.standard_normal(n) * 0.02
    c = 250 * np.exp(np.cumsum(r) - np.cumsum(r)[-1])
    days = [d.isoformat() for d in tdays(today, n)]
    t = today.isoformat()
    return {"SOXX": [(d, float(x * 1.01), float(x * 0.99), float(x)) for d, x in zip(days, c)] + [(t, 252.0, 249.0, 250.5)],
            "SOXL": [(d, 45.0, 45.0, 45.0) for d in days] + [(t, 45.3, 44.8, 45.1)], "^VIX": [(d, 18.0, 18.0, 18.0) for d in days] + [(t, 19.0, 19.0, 19.0)]}


def go(q, today):
    prev = A.prev_session(today)["date"]
    try:
        A.frame(q, today.isoformat(), prev, 45.1, False)
        return "OK"
    except A.NotReady as e:
        return f"{e.why}({e.detail[:40]})"
    except Exception as e:
        return f"EXC {type(e).__name__}: {str(e)[:60]}"


TODAY = date(2026, 12, 23)
print("基準:", go(base(TODAY), TODAY))
res = []
for k in (2, 3, 10, 30, 59, 60, 61, 62, 100):
    q = base(TODAY)
    del q["SOXX"][-(k + 1)]
    res.append(f"缺第 {k} 列 → {go(q, TODAY)[:26]}")
print("SOXX 缺一天:", ";".join(res))
q = base(TODAY); q["SOXX"].append(("2026-12-19", 250.0, 249.0, 249.5)); q["SOXX"].sort()
print("SOXX 多一列星期六(2026-12-19):", go(q, TODAY))
q = base(TODAY); q["SOXX"].append(("2026-11-26", 250.0, 249.0, 249.5)); q["SOXX"].sort()
print("SOXX 多一列假日(2026-11-26 感恩節):", go(q, TODAY))
q = base(TODAY); q["SOXX"].append(("2026-09-07", 250.0, 249.0, 249.5)); q["SOXX"].sort()
print("SOXX 多一列假日但在 60 列以外(2026-09-07 勞動節):", go(q, TODAY))
q = base(TODAY); del q["SOXL"][-6]
print("SOXL 缺倒數第 5 個已完成的列(只用前一日那一列):", go(q, TODAY))
q = base(TODAY); del q["^VIX"][-6]
print("VIX 缺倒數第 5 個已完成的列(沿用前值):", go(q, TODAY))
for td in (date(2026, 1, 5), date(2026, 1, 6), date(2027, 1, 4), date(2027, 12, 31)):
    q = base(td)
    r0 = go(q, td)
    q2 = base(td); del q2["SOXX"][-4]
    q3 = base(td); del q3["SOXX"][-2]
    print(f"今天 = {td}(日曆可比的列數有限):基準 {r0};缺倒數第 3 列 → {go(q2, td)[:30]};缺倒數第 1 列(前一個交易日)→ {go(q3, td)[:30]}")
q = base(date(2026, 12, 28))
q["SOXX"] = [r for r in q["SOXX"] if r[0] != "2026-12-22"]; q["SOXL"] = [r for r in q["SOXL"] if r[0] != "2026-12-22"]
print("12-22 臨時休市之後,12-28 決策:", go(q, date(2026, 12, 28)))
