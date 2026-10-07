# -*- coding: utf-8 -*-
import math
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *

R = load_results()
P = load_panel()
days, close, mkt = P["days"], P["close"], P["mkt_close"]
syms = [str(s) for s in P["symbols"]]
T, N = close.shape
fund, med = funding_ann()
fj_all = np.array([fund.get(s, med) for s in syms])
H = np.load("h1_mine.npz")
ev = H["h5_ev"]


def perf(r, drop_nan=True):
    r = np.asarray(r, float)
    nn = int((~np.isfinite(r)).sum())
    if drop_nan:
        r = r[np.isfinite(r)]
    eq = np.cumprod(1 + r)
    sd = r.std(ddof=1)
    mdd = (eq / np.maximum.accumulate(eq) - 1).min()
    cagr = eq[-1] ** (252 / len(r)) - 1
    return dict(n=len(r), nan_dropped=nn, cagr=cagr, vol=sd * math.sqrt(252), sharpe=r.mean() / sd * math.sqrt(252), maxdd=mdd)


def sim(sel):
    nact = np.zeros(T, int)
    for (k, j, d0, e, x) in ev[sel]:
        nact[e + 1: x + 1] += 1
    port = np.zeros(T); hret = np.zeros(T); hcost = np.zeros(T)
    nan_days = 0
    for (k, j, d0, e, x) in ev[sel]:
        for t in range(e + 1, x + 1):
            w = min(0.05, 1.0 / nact[t])
            cal = int((days[t] - days[t - 1]).astype(int))
            r = close[t, j] / close[t - 1, j] - 1
            c = w * fj_all[j] * cal / 365
            if t == e + 1:
                c += w * 0.0007; hcost[t] += w * 0.0007
            if t == x:
                c += w * 0.0007; hcost[t] += w * 0.0007
            port[t] += w * r - c
            hret[t] += w * (mkt[t] / mkt[t - 1] - 1)
    first = ev[sel][:, 3].min() + 1
    return port[first:], hret[first:], hcost[first:], nact[first:]


for lab, sel in (("all", np.ones(len(ev), bool)), ("tradable", H["h5_trade"].astype(bool))):
    port, hret, hcost, nact = sim(sel)
    print("== %s: days %d, NaN portfolio days %d, max active %d, mean gross exposure %.3f" %
          (lab, len(port), int((~np.isfinite(port)).sum()), nact.max(), np.mean(np.minimum(0.05 * nact, 1.0))))
    lo = perf(port)
    he = perf(port - hret - hcost)
    sm_code = perf(hret + hcost)
    sm_fix = perf(hret - hcost)
    key = "" if lab == "all" else "tradable_"
    rp = R["H1"]["hold_5"]["portfolio"]
    print("  long_only rep cagr %.6f sharpe %.6f dd %.6f | mine cagr %.6f sharpe %.6f dd %.6f (nan dropped %d)" %
          (rp[key + "long_only"]["cagr"], rp[key + "long_only"]["sharpe"], rp[key + "long_only"]["maxdd"], lo["cagr"], lo["sharpe"], lo["maxdd"], lo["nan_dropped"]))
    print("  hedged    rep cagr %.6f sharpe %.6f dd %.6f | mine cagr %.6f sharpe %.6f dd %.6f" %
          (rp[key + "hedged"]["cagr"], rp[key + "hedged"]["sharpe"], rp[key + "hedged"]["maxdd"], he["cagr"], he["sharpe"], he["maxdd"]))
    if lab == "all":
        print("  spy_matched rep cagr %.6f sharpe %.6f | code-sign(cost added) cagr %.6f sharpe %.6f | corrected(cost subtracted) cagr %.6f sharpe %.6f dd %.6f" %
              (rp["spy_matched"]["cagr"], rp["spy_matched"]["sharpe"], sm_code["cagr"], sm_code["sharpe"], sm_fix["cagr"], sm_fix["sharpe"], sm_fix["maxdd"]))
        eq = np.cumprod(1 + (port - hret - hcost))
        pk = np.maximum.accumulate(eq)
        i_tr = int(np.argmin(eq / pk)); i_pk = int(np.argmax(eq[: i_tr + 1]))
        first = ev[:, 3].min() + 1
        print("  hedged maxDD from %s to %s" % (days[first + i_pk], days[first + i_tr]))
