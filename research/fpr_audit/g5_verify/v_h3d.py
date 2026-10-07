# -*- coding: utf-8 -*-
import sys, math
import numpy as np
sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *
exec(open("v_h3.py", encoding="utf-8").read().split("for tk in (\"QQQ\", \"SPY\"):")[0])
for st in ("2006-07-17", "2007-12-04"):
    dates, vix, v3m, px, _ = build("QQQ", st)
    sig = (vix / v3m < 1).astype(float)
    for lag in (1, 2):
        a, b = perf(strat(px, dates, sig, 1.0, lag)), perf(hold(px, dates))
        print("QQQ start %s lag%d: strat sharpe %.4f dd %.4f | hold %.4f dd %.4f | c1=%s" % (st, lag, a["sharpe"], a["maxdd"], b["sharpe"], b["maxdd"], a["sharpe"] > b["sharpe"] and a["maxdd"] > b["maxdd"]))
