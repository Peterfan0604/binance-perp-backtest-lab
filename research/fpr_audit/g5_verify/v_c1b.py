# -*- coding: utf-8 -*-
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *
from zoneinfo import ZoneInfo

P = load_panel()
days, close, mkt = P["days"], P["close"], P["mkt_close"]
syms = [str(s) for s in P["symbols"]]
T, N = close.shape
ev_j, ev_d0, ev_tm, ev_acc = P["ev_j"].astype(int), P["ev_d0"].astype(int), P["ev_timing"].astype(str), P["ev_acc"].astype(str)
B = np.load(r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5\c1_base.npz")
ar, mask = B["ar"], B["mask"]
H = np.load(r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5\h1_mine.npz")
ev5 = H["h5_ev"]
nex5 = H["h5_nex"]
k5 = ev5[:, 0]
tm5 = ev_tm[k5]
NY = ZoneInfo("America/New_York")
et_hr = np.array([datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=ZoneInfo("UTC")).astimezone(NY) for s in ev_acc])
hr = np.array([t.hour + t.minute / 60 for t in et_hr])

sig = np.full(N, np.nan)
for j in range(N):
    a = ar[mask[:, j], j]
    sig[j] = np.nanstd(a) if a.size > 50 else np.nan


def z_at(sel_k, off):
    j = ev_j[sel_k]
    i = ev_d0[sel_k] + off
    ok = (i >= 1) & (i < T)
    z = np.full(len(sel_k), np.nan)
    z[ok] = np.abs(ar[i[ok], j[ok]]) / sig[j[ok]]
    return z


zr = np.abs(ar[mask]) / np.broadcast_to(sig, ar.shape)[mask]
zr = zr[np.isfinite(zr)]

pre_k = np.flatnonzero(ev_tm == "pre")
post_k = np.flatnonzero(ev_tm == "post")
z_pre_m1, z_pre_0 = z_at(pre_k, -1), z_at(pre_k, 0)
z_post_m1, z_post_0 = z_at(post_k, -1), z_at(post_k, 0)
z_post_m2 = z_at(post_k, -2)
print("tail frequencies P(z>c): c | random | pre d0-1 | post d0-2 | post d0-1 | post d0 (reaction) | implied p (vs pre d0-1) | implied p (vs random)")
for c in (2.0, 2.5, 3.0, 4.0, 5.0):
    fr = (zr > c).mean()
    fpre = np.nanmean(z_pre_m1 > c)
    fm2 = np.nanmean(z_post_m2 > c)
    fm1 = np.nanmean(z_post_m1 > c)
    fre = np.nanmean(z_post_0 > c)
    p1 = (fm1 - fpre) / (fre - fpre)
    p2 = (fm1 - fr) / (fre - fr)
    print("  %.1f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f" % (c, fr, fpre, fm2, fm1, fre, p1, p2))

print("\nP(z<1) at reaction day: pre d0=%.4f  post d0=%.4f" % (np.nanmean(z_pre_0 < 1), np.nanmean(z_post_0 < 1)))

flag = (z_post_m1 > 3) & (z_post_m1 > z_post_0)
flag_pre = (z_pre_m1 > 3) & (z_pre_m1 > z_pre_0)
print("\nflag rate (z_-1>3 and z_-1>z_0): post %.4f (%d of %d), pre %.4f (%d of %d)" %
      (flag.mean(), flag.sum(), len(post_k), flag_pre.mean(), flag_pre.sum(), len(pre_k)))
print("excess flagged post events over pre-rate: %.1f" % (flag.sum() - flag_pre.mean() * len(post_k)))
for lo, hi in ((16, 16.5), (16.5, 17), (17, 18), (18, 24)):
    s = (hr[post_k] >= lo) & (hr[post_k] < hi)
    print("  post filed %.1f-%.1f ET: n=%d flag rate %.3f" % (lo, hi, s.sum(), flag[s].mean()))

pos_in_h1 = {int(k): i for i, k in enumerate(k5)}
fl_k = post_k[flag]
idx_fl = np.array([pos_in_h1[k] for k in fl_k if k in pos_in_h1])
print("\nflagged post events present in H1 sample:", len(idx_fl))
print("H1 mean net_ex all=%.5f ; excluding flagged=%.5f ; flagged mean=%.5f" %
      (nex5.mean(), np.delete(nex5, idx_fl).mean(), nex5[idx_fl].mean()))
ar_m1_fl = ar[ev_d0[fl_k] - 1, ev_j[fl_k]]
print("flagged events: mean AR(d0-1)=%+.4f, sum AR(d0-1)/4940=%+.5f" % (np.nanmean(ar_m1_fl), np.nansum(ar_m1_fl) / len(nex5)))
post_mask5 = tm5 == "post"
keep = np.ones(len(nex5), bool); keep[idx_fl] = False
print("post group mean net_ex: all=%.5f excl flagged=%.5f" % (nex5[post_mask5].mean(), nex5[post_mask5 & keep].mean()))
print("drop top5 all=%.5f excl flagged=%.5f" % (drop_top(nex5), drop_top(nex5[keep])))
yrs5 = H["h5_yrs"]; tr5 = H["h5_trade"].astype(bool)
print("2022+ excl flagged=%.5f  tradable excl flagged=%.5f" % (nex5[keep & (yrs5 >= 2022)].mean(), nex5[keep & tr5].mean()))

ar_m1_post = ar[ev_d0[k5[post_mask5]] - 1, ev_j[k5[post_mask5]]]
ar_m1_pre = ar[ev_d0[k5[tm5 == "pre"]] - 1, ev_j[k5[tm5 == "pre"]]]
print("\nmean AR(d0-1): post=%+.5f pre=%+.5f; random-day mean AR for post stocks=%+.5f" %
      (np.nanmean(ar_m1_post), np.nanmean(ar_m1_pre), np.nanmean([np.nanmean(ar[mask[:, j], j]) for j in ev_j[k5[post_mask5]]])))

print("\nmean daily AR at offsets (hold-5 sample):")
for g in ("pre", "post", "intraday"):
    s = k5[tm5 == g]
    vals = []
    for off in (-5, -4, -3, -2, -1):
        vals.append(np.nanmean(ar[ev_d0[s] + off, ev_j[s]]))
    rnd = np.nanmean([np.nanmean(ar[mask[:, j], j]) for j in ev_j[s]])
    print("  %-8s " % g + "  ".join("%+d:%+.4f" % (o, v) for o, v in zip((-5, -4, -3, -2, -1), vals)) + "   random-day mean AR of same stocks: %+.4f (x5=%+.4f)" % (rnd, 5 * rnd))
