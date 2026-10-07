# -*- coding: utf-8 -*-
import json
import math
import sys
from datetime import date, datetime, time as dtime

import numpy as np

sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *
from zoneinfo import ZoneInfo

R = load_results()
rng = np.random.default_rng(20261007)
P = load_panel()
days, close, mkt = P["days"], P["close"], P["mkt_close"]
syms = [str(s) for s in P["symbols"]]
T, N = close.shape
fund, med = funding_ann()
fj_all = np.array([fund.get(s, med) for s in syms])
ev_j, ev_d0 = P["ev_j"].astype(int), P["ev_d0"].astype(int)
H = np.load("h1_mine.npz")


def pct(real, null):
    null = null[np.isfinite(null)]
    return (null <= real).mean() * 100


def h1_null(hold, runs):
    ev = H["h%d_ev" % hold]
    nex = H["h%d_nex" % hold]
    allowed = {}
    for j in np.unique(ev_j):
        fb = int(P["first_bar"][j])
        if fb < 0:
            continue
        blk = np.zeros(T, bool)
        for d0 in ev_d0[ev_j == j]:
            blk[max(0, d0 - hold - 1): min(T - 1, d0 + 1) + 1] = True
        okp = np.isfinite(close[:, j]) & (close[:, j] > 0) & np.isfinite(mkt)
        cs = np.r_[0, np.cumsum(blk)]
        e = np.arange(fb, T - hold)
        good = okp[e] & okp[e + hold] & ((cs[e + hold + 1] - cs[e]) == 0)
        allowed[j] = e[good]
    starts, lens, flat, keep = [], [], [], []
    for i, (k, j, d0, e, x) in enumerate(ev):
        a = allowed.get(int(j))
        if a is None:
            continue
        c = a[(a >= e - 126) & (a <= e + 126)]
        if len(c) == 0:
            continue
        starts.append(len(flat)); lens.append(len(c)); flat.extend(c.tolist()); keep.append(i)
    starts, lens, flat = np.array(starts), np.array(lens), np.array(flat)
    jj = ev[keep, 1]
    fj = fj_all[jj]
    out = np.empty(runs)
    for b in range(runs):
        pick = flat[starts + np.floor(rng.random(len(starts)) * lens).astype(int)]
        x = pick + hold
        r = close[x, jj] / close[pick, jj] - 1
        rm = mkt[x] / mkt[pick] - 1
        cal = (days[x] - days[pick]).astype(int)
        out[b] = (r - 0.0014 - fj * cal / 365 - rm).mean()
    return out, nex.mean(), len(ev) - len(keep)


for hold in (5, 3, 10):
    null, real, dropped = h1_null(hold, 300)
    b = R["H1"]["hold_%d" % hold]["placebo"]
    print("H1 hold %d: events w/o candidates %d | median rep %.8f mine %.8f | p80 rep %.8f mine %.8f | pctl rep %.2f mine %.2f" %
          (hold, dropped, b["median"], np.median(null), b["p80"], np.percentile(null, 80), b["pctl"], pct(real, null)))
    if hold == 5:
        np.save("h1_null5.npy", null)

fo = json.loads((HYPO / "fomc_dates.json").read_text(encoding="utf-8"))
fdates = sorted({x["date"] for x in fo["scheduled"] if not x.get("future")})
for tk in ("SPY", "QQQ"):
    dates, adj, _, _ = load_yahoo(tk)
    ds = [str(d) for d in dates]
    idx = {d: i for i, d in enumerate(ds)}
    fi = {idx[t] for t in fdates if t in idx}
    for lag, f, key in ((0, 0.005, "main"), (1, 0.005, "day_before"), (0, 0.05, "funding_5pct")):
        ev = [(idx[t] - lag - 1, idx[t] - lag) for t in fdates if "2009-01-01" <= t <= ds[-1] and t in idx]
        e = np.array([v[0] for v in ev]); x = np.array([v[1] for v in ev])
        net = adj[x] / adj[e] - 1 - 0.0014 - f * (dates[x] - dates[e]).astype(int) / 365
        cand = np.array([i for i in range(max(1, e.min()), len(dates)) if i not in fi and i - 1 not in fi and i + 1 not in fi])
        cn = adj[cand] / adj[cand - 1] - 1 - 0.0014 - f * (dates[cand] - dates[cand - 1]).astype(int) / 365
        null = np.array([cn[rng.choice(len(cand), size=len(ev), replace=False)].mean() for _ in range(2000)])
        b = R["H2"][tk][key]["placebo"]
        print("H2 %s %-12s: ncand rep %d mine %d | median rep %.8f mine %.8f | p80 rep %.8f mine %.8f | pctl rep %.2f mine %.2f" %
              (tk, key, b["n_candidate_days"], len(cand), b["median"], np.median(null), b["p80"], np.percentile(null, 80), b["pctl"], pct(net.mean(), null)))

dv, vv, _, _ = load_yahoo("IDX_VIX")
d3, v3, _, _ = load_yahoo("IDX_VIX3M")
for tk in ("QQQ", "SPY"):
    da, pa, _, _ = load_yahoo(tk)
    common = np.array(sorted(set(dv.tolist()) & set(d3.tolist()) & set(da.tolist())), dtype="datetime64[D]")
    vix = vv[np.searchsorted(dv, common)]; v3m = v3[np.searchsorted(d3, common)]; px = pa[np.searchsorted(da, common)]
    ret = np.r_[0.0, px[1:] / px[:-1] - 1]
    cal = np.r_[0, (common[1:] - common[:-1]).astype(int)]
    sig = (vix / v3m < 1).astype(float)
    TT = len(sig)

    def sh(sg):
        pos = np.r_[0.0, sg[:-1]]
        prev = np.r_[0.0, pos[:-1]]
        d = (pos * ret - np.abs(pos - prev) * 0.0007 - pos * 0.005 * cal / 365)[1:]
        return d.mean() / d.std(ddof=1) * math.sqrt(252)
    real = sh(sig)
    null = np.array([sh(np.roll(sig, int(rng.integers(252, TT - 252)))) for _ in range(1000)])
    b = R["H3"][tk]["placebo"]
    print("H3 %s: median rep %.8f mine %.8f | p80 rep %.8f mine %.8f | pctl rep %.2f mine %.2f" %
          (tk, b["median"], np.median(null), b["p80"], np.percentile(null, 80), b["pctl"], pct(real, null)))

TPE, NY = ZoneInfo("Asia/Taipei"), ZoneInfo("America/New_York")
rows = [json.loads(l) for l in open(COV, encoding="utf-8") if l.strip()]
us = [r for r in rows if r.get("ticker") and not str(r["ticker"]).split(".")[0].isdigit()]
sd, sp, _, _ = load_yahoo("SPY")
m = sd >= np.datetime64("2026-07-01")
tdays = [date.fromisoformat(str(d)) for d in sd[m]]
TT = len(tdays)
tick = sorted({r["ticker"] for r in us}); NN = len(tick); col = {t: i for i, t in enumerate(tick)}
px = np.full((TT, NN), np.nan)
for t in tick:
    d, a, _, _ = load_yahoo(t.replace(".", "-"))
    dd = {str(x): v for x, v in zip(d, a)}
    for k, x in enumerate(tdays):
        px[k, col[t]] = dd.get(x.isoformat(), np.nan)
ret4 = np.full((TT, NN), np.nan); ret4[1:] = px[1:] / px[:-1] - 1
cal4 = np.r_[0, np.diff([x.toordinal() for x in tdays])]
held = np.zeros((TT, NN)); cur = np.zeros(NN); upd = {}
for r in sorted(us, key=lambda r: r["ts"]):
    tny = datetime.fromisoformat(r["ts"]).replace(tzinfo=TPE).astimezone(NY)
    if tny.date() in tdays and tny.time() < dtime(16, 0):
        e = tny.date()
    else:
        nx = [x for x in tdays if x > tny.date()]
        e = nx[0] if nx else None
    if e is None:
        continue
    upd[(tdays.index(e), col[r["ticker"]])] = {"BUY": 1.0, "SELL": -1.0}.get(r["rating"].upper(), 0.0)
for k in range(TT):
    for j in range(NN):
        if (k, j) in upd:
            cur[j] = upd[(k, j)]
    held[k] = cur
pos = np.zeros((TT, NN)); pos[1:] = held[:-1]

def mn_of(pos):
    valid = np.isfinite(ret4); r0 = np.where(valid, ret4, 0.0); parts = []
    for sgn in (1.0, -1.0):
        mm = (pos == sgn) & valid; n = mm.sum(1)
        w = np.where(n[:, None] > 0, mm / np.maximum(n, 1)[:, None], 0.0)
        g = (w * r0).sum(1)
        turn = np.abs(np.diff(np.vstack([np.zeros(NN), w]), axis=0)).sum(1)
        c = turn * 0.0007 + (w.sum(1) * med * cal4 / 365 if sgn > 0 else 0.0)
        parts.append(g - c if sgn > 0 else -g - c)
    return 0.5 * parts[0] + 0.5 * parts[1]

first = int(np.argmax(np.abs(pos).sum(1) > 0)); span = TT - first; sl = slice(max(first, 1), None)
real = np.prod(1 + mn_of(pos)[sl]) - 1
null = np.empty(1000)
for b_ in range(1000):
    pz = pos.copy()
    for c in range(NN):
        k = int(rng.integers(10, max(11, span - 10)))
        pz[first:, c] = np.roll(pz[first:, c], k)
    null[b_] = np.prod(1 + mn_of(pz)[sl]) - 1
b = R["H4"]["placebo"]
print("H4: real %.8f (rep %.8f) TT=%d first=%d span=%d | median rep %.8f mine %.8f | p80 rep %.8f mine %.8f | pctl rep %.2f mine %.2f" %
      (real, R["H4"]["mn_cum"], TT, first, span, b["median"], np.median(null), b["p80"], np.percentile(null, 80), b["pctl"], pct(real, null)))
np.save("h4_null.npy", null)
np.save("h4_pos.npy", pos)
