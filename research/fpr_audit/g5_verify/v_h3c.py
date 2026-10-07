# -*- coding: utf-8 -*-
import sys, math
import numpy as np
sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *
exec(open("v_h3.py", encoding="utf-8").read().split("for tk in (\"QQQ\", \"SPY\"):")[0])
def shp(r):
    return r.mean() / r.std(ddof=1) * math.sqrt(252)
for tk in ("QQQ", "SPY"):
    dates, vix, v3m, px, _ = build(tk)
    sig = (vix / v3m < 1).astype(float)
    s, h = strat(px, dates, sig), hold(px, dates)
    yrs = np.array([int(str(d)[:4]) for d in dates[1:]])
    full = [y for y in np.unique(yrs) if (yrs == y).sum() >= 120]
    wins = [y for y in full if shp(s[yrs == y]) > shp(h[yrs == y])]
    print(tk, "years>=120d:", len(full), "wins:", len(wins), wins, "| 2006 days:", int((yrs == 2006).sum()))
    m = dates[1:] >= np.datetime64("2007-12-04")
