# -*- coding: utf-8 -*-
import csv
import json
import sys
from datetime import date, datetime, time as dtime

import numpy as np

sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *
from zoneinfo import ZoneInfo

TPE, NY = ZoneInfo("Asia/Taipei"), ZoneInfo("America/New_York")
R = load_results()
b = R["H4"]
rows = [json.loads(l) for l in open(COV, encoding="utf-8") if l.strip()]
us = [r for r in rows if r.get("ticker") and not str(r["ticker"]).split(".")[0].isdigit()]
fund, med = funding_ann()

sd, sp, _, _ = load_yahoo("SPY")
m = sd >= np.datetime64("2026-07-01")
tdays = [date.fromisoformat(str(d)) for d in sd[m]]
spy = sp[m]
T = len(tdays)
tick = sorted({r["ticker"] for r in us})
N = len(tick)
col = {t: i for i, t in enumerate(tick)}
px = np.full((T, N), np.nan)
for t in tick:
    d, a, _, _ = load_yahoo(t.replace(".", "-"))
    dd = {str(x): v for x, v in zip(d, a)}
    for k, x in enumerate(tdays):
        if x.isoformat() in dd:
            px[k, col[t]] = dd[x.isoformat()]
ret = np.full((T, N), np.nan)
ret[1:] = px[1:] / px[:-1] - 1
spy_r = np.r_[0.0, spy[1:] / spy[:-1] - 1]
cal = np.r_[0, np.diff([x.toordinal() for x in tdays])]
print("trading days", T, tdays[0], tdays[-1], "tickers", N, "missing prices cells", int(np.isnan(px).sum()))


def eff_day(ts):
    t_ny = datetime.fromisoformat(ts).replace(tzinfo=TPE).astimezone(NY)
    dny = t_ny.date()
    if dny in set(tdays) and t_ny.time() < dtime(16, 0):
        return dny, t_ny
    nxt = [x for x in tdays if x > dny]
    return (nxt[0] if nxt else None), t_ny


state_from = {}
recs = []
for r in sorted(us, key=lambda r: r["ts"]):
    e, tny = eff_day(r["ts"])
    recs.append((r, tny, e))
    if e is None:
        continue
    v = {"BUY": 1.0, "SELL": -1.0}.get(str(r["rating"]).upper(), 0.0)
    state_from[(tdays.index(e), col[r["ticker"]])] = v
held = np.zeros((T, N))
cur = np.zeros(N)
for k in range(T):
    for j in range(N):
        if (k, j) in state_from:
            cur[j] = state_from[(k, j)]
    held[k] = cur
pos = np.zeros((T, N))
pos[1:] = held[:-1]


def baskets(pos, ret, f_long, cost_mode="weights"):
    valid = np.isfinite(ret)
    r0 = np.where(valid, ret, 0.0)
    out = {}
    for name, sgn in (("buy", 1.0), ("sell", -1.0)):
        mm = (pos == sgn) & valid
        n = mm.sum(1)
        w = np.where(n[:, None] > 0, mm / np.maximum(n, 1)[:, None], 0.0)
        g = (w * r0).sum(1)
        if cost_mode == "weights":
            turn = np.abs(np.diff(np.vstack([np.zeros(N if w.shape[1] == N else w.shape[1]), w]), axis=0)).sum(1)
        else:
            prev = np.vstack([np.zeros(w.shape[1]), w[:-1]])
            ent = (w > 0) & (prev == 0)
            ex = (w == 0) & (prev > 0)
            turn = (w * ent).sum(1) + (prev * ex).sum(1)
        c = turn * COST + ((w.sum(1) * f_long * cal / 365) if sgn > 0 else 0.0)
        out[name] = (g, c, n)
    mn = 0.5 * (out["buy"][0] - out["buy"][1]) + 0.5 * (-out["sell"][0] - out["sell"][1])
    return mn, out


first = int(np.argmax(np.abs(pos).sum(1) > 0))
mn, ob = baskets(pos, ret, med)
sl = slice(max(first, 1), None)
cum = np.prod(1 + mn[sl]) - 1
print("first position day", tdays[first], "n_days", len(mn[sl]))
print("MN cum: rep=%r mine=%r rel=%.1e" % (b["mn_cum"], cum, rel(b["mn_cum"], cum)))
bc = np.prod(1 + (ob["buy"][0] - ob["buy"][1])[sl]) - 1
sc = np.prod(1 + ob["sell"][0][sl]) - 1
spc = np.prod(1 + spy_r[sl]) - 1
print("buy_cum rep=%r mine=%r | sell_cum rep=%r mine=%r | spy rep=%r mine=%r" % (b["buy_cum"], bc, b["sell_cum"], sc, b["spy_cum"], spc))
print("avg n buy rep=%r mine=%r ; sell rep=%r mine=%r" % (b["avg_n_buy"], ob["buy"][2][sl].mean(), b["avg_n_sell"], ob["sell"][2][sl].mean()))
mn_ee, _ = baskets(pos, ret, med, "entryexit")
print("[deviation check] cost only on basket entry/exit (prereg wording): MN cum = %.6f (vs weight-turnover %.6f)" % (np.prod(1 + mn_ee[sl]) - 1, cum))
mn_nc, _ = baskets(pos, ret, 0.0)
P = load_panel()
trs = {str(s) for s, t in zip(P["symbols"], P["trade"]) if t}
sc_cols = [i for i, t in enumerate(tick) if t.replace(".", "") in trs]
mn_t, ob_t = baskets(pos[:, sc_cols], ret[:, sc_cols], med)
cum_t = np.prod(1 + mn_t[sl]) - 1
print("tradable subset (%d): rep=%r mine=%r rel=%.1e; avg buy %.3f sell %.3f" % (len(sc_cols), b["tradable_subset"]["mn_cum"], cum_t, rel(b["tradable_subset"]["mn_cum"], cum_t), ob_t["buy"][2][sl].mean(), ob_t["sell"][2][sl].mean()))
rows_csv = list(csv.DictReader(open(OUT / "h4_daily.csv", encoding="utf-8")))
mx = max(abs(float(r["market_neutral"]) - v) for r, v in zip(rows_csv, mn[sl]))
print("h4_daily.csv rows %d, max|mn diff| %.2e" % (len(rows_csv), mx))

print("\n== timing audit (all US rows)")
viol = 0
n_used = 0
for r, tny, e in recs:
    if e is None:
        continue
    k_eff = tdays.index(e)
    close_e = datetime.combine(e, dtime(16, 0), tzinfo=NY)
    if tny >= close_e:
        viol += 1
    n_used += 1
print("rows with effective date in sample:", n_used, " violations (published at/after the close where the position starts):", viol)
mism = 0
for j, t in enumerate(tick):
    rr = sorted([(tny, {"BUY": 1.0, "SELL": -1.0}.get(r["rating"].upper(), 0.0)) for r, tny, e in recs if r["ticker"] == t], key=lambda x: x[0])
    for k in range(1, T):
        cutoff = datetime.combine(tdays[k - 1], dtime(16, 0), tzinfo=NY)
        known = [v for tt, v in rr if tt < cutoff]
        want = known[-1] if known else 0.0
        if pos[k, j] != want:
            mism += 1
print("position cells inconsistent with 'latest rating published before prior close':", mism)
idx = np.linspace(0, len(recs) - 1, 10).astype(int)
print("\nsample rows: ticker rating | Taipei ts | NY time | effective close | first return day")
for i in idx:
    r, tny, e = recs[i]
    fr = tdays[tdays.index(e) + 1] if e is not None and tdays.index(e) + 1 < T else None
    print("  %-5s %-4s | %s | %s | %s | %s" % (r["ticker"], r["rating"], r["ts"], tny.strftime("%Y-%m-%d %H:%M %Z"), e, fr))
bd = [(r, tny, e) for r, tny, e in recs if (tny.hour == 15) or (tny.hour == 16 and tny.minute < 30) or tny.weekday() >= 5]
print("boundary rows (NY 15:00-16:29 or weekend):", len(bd))
for r, tny, e in bd[:8]:
    print("  %-5s %s -> NY %s -> eff %s" % (r["ticker"], r["ts"], tny.strftime("%a %Y-%m-%d %H:%M"), e))
same = 0
chk = 0
for r, tny, e in recs:
    if e is None:
        continue
    j = col[r["ticker"]]
    d, a, c, _ = load_yahoo(r["ticker"].replace(".", "-")) if False else (None, None, None, None)
print("NY-time histogram of US rows (hour):", np.bincount([tny.hour for _, tny, _ in recs], minlength=24).tolist())
