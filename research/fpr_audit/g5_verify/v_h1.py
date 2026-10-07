# -*- coding: utf-8 -*-
import csv
import hashlib
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *

R = load_results()
P = load_panel()

h = hashlib.sha256()
h.update(np.ascontiguousarray(P["days"]).tobytes())
h.update("|".join(str(s) for s in P["symbols"]).encode("utf-8"))
for k in ("close", "high", "low", "mkt_close", "tone_fn", "n_fn", "tone_gd"):
    h.update(np.ascontiguousarray(np.nan_to_num(P[k], nan=-9.0)).tobytes())
for k in ("ev_j", "ev_d0"):
    h.update(np.ascontiguousarray(P[k]).tobytes())
h.update("|".join(str(s) for s in P["ev_timing"]).encode("utf-8"))
h.update(np.ascontiguousarray(P["trade"]).tobytes())
print("panel content hash", h.hexdigest(), h.hexdigest() == "5ad92d19bd6e20f9a85db46b0574be4393eb7efabe5cd29a6190d65d200a5936")

days, close, mkt = P["days"], P["close"], P["mkt_close"]
syms = [str(s) for s in P["symbols"]]
T, N = close.shape
fund, med = funding_ann()
print("funding: n measured", len(fund), "median", med, "negatives", {k: round(v, 4) for k, v in fund.items() if v < 0})
fj_all = np.array([fund.get(s, med) for s in syms])
print("panel symbols with measured funding", sum(s in fund for s in syms), "trade==True", int(P["trade"].sum()))
print("trade symbols without measured funding:", [s for s, t in zip(syms, P["trade"]) if t and s not in fund])
print("measured funding symbols not trade:", [s for s in fund if s in syms and not P["trade"][syms.index(s)]])

ev_j, ev_d0, ev_tm = P["ev_j"].astype(int), P["ev_d0"].astype(int), P["ev_timing"].astype(str)
pairs = list(zip(ev_j.tolist(), ev_d0.tolist()))
print("events", len(pairs), "unique (j,d0)", len(set(pairs)))


def events(hold):
    out = []
    for k in range(len(ev_j)):
        j, d0 = ev_j[k], ev_d0[k]
        e, x = d0 - hold - 1, d0 - 1
        fb = int(P["first_bar"][j])
        if fb < 0 or e < 0 or x >= T or e < fb:
            continue
        if not (np.isfinite(close[e, j]) and np.isfinite(close[x, j]) and close[e, j] > 0 and close[x, j] > 0):
            continue
        if not (np.isfinite(mkt[e]) and np.isfinite(mkt[x])):
            continue
        oth = ev_d0[(ev_j == j) & (np.arange(len(ev_j)) != k)]
        if np.any((oth > e) & (oth <= x)):
            continue
        out.append((k, j, d0, e, x))
    return out


res = {}
for hold in (5, 3, 10):
    ev = events(hold)
    k_, j_, d0_, e_, x_ = (np.array(v) for v in zip(*ev))
    r = close[x_, j_] / close[e_, j_] - 1
    rm = mkt[x_] / mkt[e_] - 1
    cal = (days[x_] - days[e_]).astype(int)
    net = r - 2 * COST - fj_all[j_] * cal / 365.0
    nex = net - rm
    yrs = np.array([int(str(days[e])[:4]) for e in e_])
    trade = P["trade"][j_].astype(bool)
    tm = ev_tm[k_]
    b = R["H1"]["hold_%d" % hold]
    mine = dict(n=len(ev), mean_net_ex=nex.mean(), mean_net=net.mean(), mean_gross=r.mean(), mean_mkt=rm.mean(),
                median_net_ex=float(np.median(nex)), win_rate_ex=float((nex > 0).mean()),
                recent=nex[yrs >= 2022].mean(), drop5=drop_top(nex), trad_n=int(trade.sum()), trad_mean=nex[trade].mean(),
                trad_mean_net=net[trade].mean(),
                pre=nex[tm == "pre"].mean(), post=nex[tm == "post"].mean(), intra=nex[tm == "intraday"].mean(),
                p0915=nex[(yrs >= 2009) & (yrs <= 2015)].mean(), p1621=nex[(yrs >= 2016) & (yrs <= 2021)].mean())
    rep = dict(n=b["n"], mean_net_ex=b["mean_net_ex"], mean_net=b["mean_net"], mean_gross=b["mean_gross"], mean_mkt=b["mean_mkt"],
               median_net_ex=b["median_net_ex"], win_rate_ex=b["win_rate_ex"],
               recent=b["periods"]["2022–"]["mean_net_ex"], drop5=b["drop_top5_mean_net_ex"], trad_n=b["tradable"]["n"],
               trad_mean=b["tradable"]["mean_net_ex"], trad_mean_net=b["tradable"]["mean_net"],
               pre=b["by_timing"]["pre"]["mean_net_ex"], post=b["by_timing"]["post"]["mean_net_ex"],
               intra=b["by_timing"]["intraday"]["mean_net_ex"],
               p0915=b["periods"]["2009–2015"]["mean_net_ex"], p1621=b["periods"]["2016–2021"]["mean_net_ex"])
    print("\n== hold", hold)
    for kk in mine:
        print("  %-14s rep=%-24r mine=%-24r rel=%.2e" % (kk, rep[kk], float(mine[kk]), rel(float(rep[kk]), float(mine[kk]))))
    res[hold] = dict(ev=ev, r=r, rm=rm, net=net, nex=nex, yrs=yrs, trade=trade, tm=tm, cal=cal)

rows = list(csv.DictReader(open(OUT / "h1_events.csv", encoding="utf-8")))
ev5 = res[5]
print("\ncsv rows", len(rows), "mine", len(ev5["ev"]))
mx = 0.0
mism = 0
for i, (row, v) in enumerate(zip(rows, ev5["ev"])):
    k, j, d0, e, x = v
    if row["symbol"] != syms[j] or row["d0"] != str(days[d0]) or row["entry"] != str(days[e]) or row["exit"] != str(days[x]):
        mism += 1
    mx = max(mx, abs(float(row["net_ex"]) - ev5["nex"][i]))
print("identity mismatches", mism, "max |net_ex diff|", mx)

np.savez(r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5\h1_mine.npz",
         **{"h%d_%s" % (hold, kk): (np.array(vv) if kk != "ev" else np.array(vv, dtype=int)) for hold, dd in res.items() for kk, vv in dd.items()})
