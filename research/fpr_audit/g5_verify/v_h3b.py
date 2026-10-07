# -*- coding: utf-8 -*-
import sys, math
import numpy as np
sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *
exec(open("v_h3.py", encoding="utf-8").read().split("for tk in (\"QQQ\", \"SPY\"):")[0])
dates, vix, v3m, px, _ = build("QQQ")
print("VIX3M first rows:", [(str(d), round(float(v), 2)) for d, v in zip(d3[:3], v3[:3])])
r = vix / v3m
pre = dates < np.datetime64("2007-12-04")
print("days before 2007-12-04 in sample:", int(pre.sum()), " ratio>=1 share before: %.3f after: %.3f" % ((r[pre] >= 1).mean(), (r[~pre] >= 1).mean()))
starts = ["2006-07-17", "2006-10-02", "2007-01-03", "2007-04-02", "2007-07-02", "2007-10-01", "2007-11-01", "2007-12-03", "2007-12-04", "2008-01-02", "2008-04-01", "2008-07-01"]
for s in starts:
    d2, v2, w2, p2, _ = build("QQQ", s)
    sg = (v2 / w2 < 1).astype(float)
    a, b = perf(strat(p2, d2, sg)), perf(hold(p2, d2))
    print("  QQQ start %s: strat sharpe %.4f dd %.4f | hold %.4f dd %.4f | c1=%s" % (s, a["sharpe"], a["maxdd"], b["sharpe"], b["maxdd"], a["sharpe"] > b["sharpe"] and a["maxdd"] > b["maxdd"]))
for e in ("2026-09-30", "2026-06-30", "2025-12-31"):
    m = dates <= np.datetime64(e)
    sg = (vix[m] / v3m[m] < 1).astype(float)
    a, b = perf(strat(px[m], dates[m], sg)), perf(hold(px[m], dates[m]))
    print("  QQQ end %s: strat %.4f hold %.4f c1=%s" % (e, a["sharpe"], b["sharpe"], a["sharpe"] > b["sharpe"] and a["maxdd"] > b["maxdd"]))
