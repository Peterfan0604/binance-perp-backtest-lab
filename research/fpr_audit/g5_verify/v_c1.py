# -*- coding: utf-8 -*-
import sys
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *

P = load_panel()
days, close, mkt = P["days"], P["close"], P["mkt_close"]
syms = [str(s) for s in P["symbols"]]
T, N = close.shape
ev_j, ev_d0, ev_tm, ev_acc = P["ev_j"].astype(int), P["ev_d0"].astype(int), P["ev_timing"].astype(str), P["ev_acc"].astype(str)
fund, med = funding_ann()
fj_all = np.array([fund.get(s, med) for s in syms])

rj = np.full((T, N), np.nan)
rj[1:] = close[1:] / close[:-1] - 1
rmk = np.full(T, np.nan)
rmk[1:] = mkt[1:] / mkt[:-1] - 1
ar = rj - rmk[:, None]

from zoneinfo import ZoneInfo
NY = ZoneInfo("America/New_York")


def et_of(s):
    t = datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=ZoneInfo("UTC"))
    return t.astimezone(NY)


ets = [et_of(s) for s in ev_acc]
tset = {str(d): i for i, d in enumerate(days)}
dd_list = [str(d) for d in days]
mism = 0
for k, t in enumerate(ets):
    ds = t.date().isoformat()
    mins = t.hour * 60 + t.minute
    if ds in tset:
        i = tset[ds]
        if mins < 570:
            d0, tm = i, "pre"
        elif mins < 960:
            d0, tm = i, "intraday"
        else:
            d0, tm = i + 1, "post"
    else:
        i = int(np.searchsorted(days, np.datetime64(ds)))
        d0, tm = i, "post"
    if d0 != ev_d0[k] or tm != ev_tm[k]:
        mism += 1
print("d0/timing re-derivation mismatches:", mism, "of", len(ets))

mask = np.isfinite(ar)
for k in range(len(ev_j)):
    j, d0 = ev_j[k], ev_d0[k]
    mask[max(0, d0 - 6): min(T, d0 + 2), j] = False
base_abs = np.abs(ar[mask])
print("baseline random days: n=%d mean|AR|=%.4f median|AR|=%.4f" % (base_abs.size, base_abs.mean(), np.median(base_abs)))

stock_base = np.array([np.nanmean(np.abs(ar[mask[:, j], j])) if mask[:, j].any() else np.nan for j in range(N)])


def grp_stats(sel, label):
    js, d0s = ev_j[sel], ev_d0[sel]
    out = {}
    for off in (-2, -1, 0, 1):
        idx = d0s + off
        ok = (idx >= 1) & (idx < T)
        a = ar[idx[ok], js[ok]]
        a = a[np.isfinite(a)]
        out[off] = (np.abs(a).mean(), np.median(np.abs(a)), a.mean(), len(a))
    sb = np.nanmean(stock_base[js])
    print("%-9s n=%4d stock-baseline mean|AR|=%.4f | " % (label, sel.sum(), sb) +
          "  ".join("d0%+d: mean|AR|=%.4f (x%.2f) med|AR|=%.4f meanAR=%+.4f" % (off, v[0], v[0] / sb, v[1], v[2]) for off, v in out.items()))
    return out, sb


print()
res = {}
for tm in ("pre", "post", "intraday"):
    res[tm] = grp_stats(ev_tm == tm, tm)

post = np.flatnonzero(ev_tm == "post")
on_tday = np.array([ets[k].date().isoformat() in tset for k in post])
print("\npost events: filed on trading day after 16:00 =", on_tday.sum(), "; filed on non-trading day =", (~on_tday).sum())
hrs = np.array([ets[k].hour + ets[k].minute / 60 for k in post])
bins = [(16, 16.5), (16.5, 17), (17, 18), (18, 20), (20, 24)]
print("post (trading-day filings) by ET filing time: n, mean|AR d0-1|, mean|AR d0|, share with |AR d0-1|>|AR d0|")
for lo, hi in bins:
    s = post[on_tday & (hrs >= lo) & (hrs < hi)]
    a1 = np.abs(ar[ev_d0[s] - 1, ev_j[s]])
    a0 = np.abs(ar[ev_d0[s], ev_j[s]])
    okm = np.isfinite(a1) & np.isfinite(a0)
    print("  %5.1f-%5.1f n=%4d  |AR-1|=%.4f |AR0|=%.4f  share(|AR-1|>|AR0|)=%.2f" % (lo, hi, len(s), np.nanmean(a1), np.nanmean(a0), (a1[okm] > a0[okm]).mean()))
s = post[~on_tday]
a1 = np.abs(ar[ev_d0[s] - 1, ev_j[s]]); a0 = np.abs(ar[ev_d0[s], ev_j[s]])
okm = np.isfinite(a1) & np.isfinite(a0)
print("  non-trading-day filings n=%d |AR-1|=%.4f |AR0|=%.4f share=%.2f" % (len(s), np.nanmean(a1), np.nanmean(a0), (a1[okm] > a0[okm]).mean()))
for tm in ("pre", "intraday"):
    s = np.flatnonzero(ev_tm == tm)
    a1 = np.abs(ar[ev_d0[s] - 1, ev_j[s]]); a0 = np.abs(ar[ev_d0[s], ev_j[s]])
    okm = np.isfinite(a1) & np.isfinite(a0)
    print("  %s: share(|AR-1|>|AR0|)=%.2f" % (tm, (a1[okm] > a0[okm]).mean()))

np.savez(r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5\c1_base.npz", ar=ar, mask=mask, stock_base=stock_base)
