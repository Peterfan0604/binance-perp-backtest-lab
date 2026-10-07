# -*- coding: utf-8 -*-
import sys, csv
import numpy as np
sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *
P = load_panel()
days, close = P["days"], P["close"]; syms = [str(s) for s in P["symbols"]]
rows = list(csv.DictReader(open(OUT / "h1_events.csv", encoding="utf-8")))
nex = np.array([float(r["net_ex"]) for r in rows])
o = np.argsort(-nex)
print("top 25 net_ex events:")
for i in o[:25]:
    r = rows[i]
    print("  %-5s d0=%s entry=%s exit=%s timing=%-8s r=%+.3f net_ex=%+.3f trad=%s" % (r["symbol"], r["d0"], r["entry"], r["exit"], r["timing"], float(r["r"]), nex[i], r["tradable"]))
print("bottom 10:")
for i in o[-10:]:
    r = rows[i]
    print("  %-5s d0=%s timing=%-8s r=%+.3f net_ex=%+.3f" % (r["symbol"], r["d0"], r["timing"], float(r["r"]), nex[i]))
print("sum of top 1%% / n = %.5f ; mean without top-1 event = %.5f ; without top-10 = %.5f" % (np.sort(nex)[-49:].sum() / len(nex), np.sort(nex)[:-1].mean(), np.sort(nex)[:-10].mean()))
j = syms.index("FWDI")
d = np.array([str(x) for x in days])
i0 = int(np.flatnonzero(d == "2015-08-03")[0])
for i in range(i0, i0 + 12):
    print("  FWDI", d[i], close[i, j], P["volume"][i, j])
rj = close[1:] / close[:-1] - 1
flat = np.argsort(-np.abs(np.nan_to_num(rj)), axis=None)[:15]
print("largest single-day |returns| in panel:")
for f in flat:
    t, jj = np.unravel_index(f, rj.shape)
    nxt = close[t + 2, jj] / close[t + 1, jj] - 1 if t + 2 < len(days) else np.nan
    print("  %-5s %s r=%+.3f next=%+.3f px %.4f -> %.4f" % (syms[jj], d[t + 1], rj[t, jj], nxt, close[t, jj], close[t + 1, jj]))
