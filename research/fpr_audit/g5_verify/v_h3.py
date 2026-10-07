# -*- coding: utf-8 -*-
import csv
import math
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *

R = load_results()
dv, vv, _, mv = load_yahoo("IDX_VIX")
d3, v3, _, m3 = load_yahoo("IDX_VIX3M")
print("VIX tz", mv["exchange_tz"], "VIX3M tz", m3["exchange_tz"])


def perf(r):
    eq = np.cumprod(1 + r)
    sd = r.std(ddof=1)
    return dict(sharpe=r.mean() / sd * math.sqrt(252), maxdd=float((eq / np.maximum.accumulate(eq) - 1).min()),
                cagr=eq[-1] ** (252 / len(r)) - 1, total=eq[-1] - 1, vol=sd * math.sqrt(252), n=len(r))


def build(tk, start=None):
    da, pa, _, ma = load_yahoo(tk)
    common = sorted(set(dv.tolist()) & set(d3.tolist()) & set(da.tolist()))
    common = np.array(common, dtype="datetime64[D]")
    if start is not None:
        common = common[common >= np.datetime64(start)]
    vix = vv[np.searchsorted(dv, common)]
    v3m = v3[np.searchsorted(d3, common)]
    px = pa[np.searchsorted(da, common)]
    return common, vix, v3m, px, da


def strat(px, dates, sig, lev=1.0, lag=1, f=0.005):
    T = len(px)
    ret = np.r_[0.0, px[1:] / px[:-1] - 1]
    cal = np.r_[0, (dates[1:] - dates[:-1]).astype(int)]
    pos = np.zeros(T)
    pos[lag:] = sig[:T - lag] * lev
    prev = np.r_[0.0, pos[:-1]]
    d = pos * ret - np.abs(pos - prev) * 0.0007 - pos * f * cal / 365
    return d[1:]


def hold(px, dates, lev=1.0, f=0.005):
    ret = np.r_[0.0, px[1:] / px[:-1] - 1]
    cal = np.r_[0, (dates[1:] - dates[:-1]).astype(int)]
    d = lev * ret - lev * f * cal / 365
    d[1] -= lev * 0.0007
    return d[1:]


for tk in ("QQQ", "SPY"):
    dates, vix, v3m, px, da = build(tk)
    sig = (vix / v3m < 1.0).astype(float)
    s = strat(px, dates, sig)
    h = hold(px, dates)
    ps, ph = perf(s), perf(h)
    b = R["H3"][tk]
    print("\n== %s %s..%s n_days=%d (rep %d)  QQQ/SPY dates in range not in common: %d" %
          (tk, dates[0], dates[-1], len(dates), b["n_days"], int(((da >= dates[0]) & (da <= dates[-1])).sum() - len(dates))))
    for kk in ("sharpe", "maxdd", "cagr", "vol"):
        print("  strat %-6s rep=%-22r mine=%-22r rel=%.1e" % (kk, b["main"][kk], ps[kk], rel(b["main"][kk], ps[kk])))
        print("  hold  %-6s rep=%-22r mine=%-22r rel=%.1e" % (kk, b["hold_1x"][kk], ph[kk], rel(b["hold_1x"][kk], ph[kk])))
    d_eff = dates[1:]
    rec = d_eff >= np.datetime64("2022-01-01")
    sr = perf(s[rec]); hr = perf(h[rec])
    print("  2022+ sharpe strat %.6f (rep %.6f) hold %.6f (rep %.6f); 2022+ maxdd strat %.4f hold %.4f" %
          (sr["sharpe"], b["recent"]["strategy_sharpe"], hr["sharpe"], b["recent"]["hold_sharpe"], sr["maxdd"], hr["maxdd"]))
    for key, (thr, lag, lev) in {"thr1.0_lag2_L1.0": (1.0, 2, 1.0), "thr1.0_lag1_L2.0": (1.0, 1, 2.0), "thr0.95_lag1_L1.0": (0.95, 1, 1.0), "thr1.05_lag2_L1.5": (1.05, 2, 1.5)}.items():
        sg = (vix / v3m < thr).astype(float)
        p = perf(strat(px, dates, sg, lev, lag))
        print("  %-18s sharpe rep=%.6f mine=%.6f  maxdd rep=%.6f mine=%.6f" % (key, b["variants"][key]["sharpe"], p["sharpe"], b["variants"][key]["maxdd"], p["maxdd"]))
    dates2, vix2, v3m2, px2, _ = build(tk, "2007-12-04")
    sig2 = (vix2 / v3m2 < 1.0).astype(float)
    p2s, p2h = perf(strat(px2, dates2, sig2)), perf(hold(px2, dates2))
    print("  [sens] start 2007-12-04: strat sharpe %.4f maxdd %.4f | hold sharpe %.4f maxdd %.4f  -> c1=%s" %
          (p2s["sharpe"], p2s["maxdd"], p2h["sharpe"], p2h["maxdd"], p2s["sharpe"] > p2h["sharpe"] and p2s["maxdd"] > p2h["maxdd"]))
    rows = list(csv.DictReader(open(OUT / ("h3_daily_%s.csv" % tk), encoding="utf-8")))
    ratio = vix / v3m
    mx = max(abs(float(r["strategy"]) - s[i]) for i, r in enumerate(rows))
    mr = max(abs(float(r["vix_ratio_prev_close"]) - ratio[i]) for i, r in enumerate(rows))
    dmis = sum(r["date"] != str(d_eff[i]) for i, r in enumerate(rows))
    print("  csv: rows %d, max|strategy diff| %.2e, ratio col == ratio of previous day: max diff %.2e, date mismatches %d" % (len(rows), mx, mr, dmis))

print("\n== alignment audit")
da, pa, _, _ = load_yahoo("QQQ")
common = np.array(sorted(set(dv.tolist()) & set(d3.tolist()) & set(da.tolist())), dtype="datetime64[D]")
vix = vv[np.searchsorted(dv, common)]; v3m = v3[np.searchsorted(d3, common)]; px = pa[np.searchsorted(da, common)]
dvix = np.diff(np.log(vix)); dv3 = np.diff(np.log(v3m)); rq = np.diff(np.log(px))
for lag in (-1, 0, 1):
    if lag == 0:
        a, b, c = dvix, dv3, rq
        print("  lag 0: corr(dVIX,dVIX3M)=%.3f corr(dVIX,rQQQ)=%.3f corr(dVIX3M,rQQQ)=%.3f" % (np.corrcoef(a, b)[0, 1], np.corrcoef(a, c)[0, 1], np.corrcoef(b, c)[0, 1]))
    elif lag == 1:
        print("  VIX shifted +1 day: corr(dVIX[t+1],dVIX3M[t])=%.3f corr(dVIX[t+1],rQQQ[t])=%.3f" % (np.corrcoef(dvix[1:], dv3[:-1])[0, 1], np.corrcoef(dvix[1:], rq[:-1])[0, 1]))
    else:
        print("  VIX shifted -1 day: corr(dVIX[t-1],dVIX3M[t])=%.3f corr(dVIX[t-1],rQQQ[t])=%.3f" % (np.corrcoef(dvix[:-1], dv3[1:])[0, 1], np.corrcoef(dvix[:-1], rq[1:])[0, 1]))
known = {"2008-11-20": 80.86, "2020-03-16": 82.69, "2018-02-05": 37.32, "2024-08-05": 38.57, "2010-05-20": 45.79}
ds = [str(d) for d in dv]
for k, v in known.items():
    i = ds.index(k)
    print("  VIX %s file=%.2f (known close %.2f); prev %s=%.2f next %s=%.2f" % (k, vv[i], v, ds[i - 1], vv[i - 1], ds[i + 1], vv[i + 1]))
r = px[1:] / px[:-1] - 1
o = np.argsort(r)[:5]
for i in o:
    print("  QQQ %s r=%+.3f  VIX %.2f->%.2f  VIX3M %.2f->%.2f" % (common[i + 1], r[i], vix[i], vix[i + 1], v3m[i], v3m[i + 1]))
sv, sq, s3 = set(dv.tolist()), set(da.tolist()), set(d3.tolist())
lo, hi = np.datetime64("2006-07-17"), np.datetime64("2026-10-06")
inr = lambda S: {d for d in S if lo <= np.datetime64(d) <= hi}
print("  in-range dates: VIX-only(not QQQ) %d, QQQ-only(not VIX) %d, QQQ not in VIX3M %d, VIX3M not in QQQ %d" %
      (len(inr(sv - sq)), len(inr(sq - sv)), len(inr(sq - s3)), len(inr(s3 - sq))))
print("   examples QQQ not in VIX:", sorted(str(x) for x in inr(sq - sv))[:10], " VIX not in QQQ:", sorted(str(x) for x in inr(sv - sq))[:10])
print("   QQQ not in VIX3M:", sorted(str(x) for x in inr(sq - s3))[:10], " VIX3M not in QQQ:", sorted(str(x) for x in inr(s3 - sq))[:10])
