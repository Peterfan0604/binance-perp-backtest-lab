# -*- coding: utf-8 -*-
import sys
from datetime import datetime
import numpy as np
sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *
from zoneinfo import ZoneInfo
P = load_panel()
days = P["days"]; syms = [str(s) for s in P["symbols"]]
ev_j, ev_d0, ev_tm, ev_acc = P["ev_j"].astype(int), P["ev_d0"].astype(int), P["ev_timing"].astype(str), P["ev_acc"].astype(str)
B = np.load("c1_base.npz"); ar, mask = B["ar"], B["mask"]
T, N = ar.shape
sig = np.array([np.nanstd(ar[mask[:, j], j]) for j in range(N)])
zr = (np.abs(ar) / sig)[mask]; zr = zr[np.isfinite(zr)]
print("random z>3 %.4f z>4 %.4f" % ((zr > 3).mean(), (zr > 4).mean()))
for g in ("pre", "post", "intraday"):
    s = np.flatnonzero(ev_tm == g)
    line = []
    for off in (-5, -4, -3, -2, -1, 0, 1):
        i = ev_d0[s] + off; ok = (i >= 1) & (i < T)
        z = np.abs(ar[i[ok], ev_j[s][ok]]) / sig[ev_j[s][ok]]
        line.append("%+d: z>3 %.4f z>4 %.4f" % (off, np.nanmean(z > 3), np.nanmean(z > 4)))
    print(g, len(s)); print("   " + " | ".join(line))
NY = ZoneInfo("America/New_York")
s = np.flatnonzero(ev_tm == "post")
zm1 = np.abs(ar[ev_d0[s] - 1, ev_j[s]]) / sig[ev_j[s]]
z0 = np.abs(ar[ev_d0[s], ev_j[s]]) / sig[ev_j[s]]
fl = s[(zm1 > 3) & (zm1 > z0)]
print("\nflagged post events (z_-1>3 and z_-1>z_0):")
for k in fl:
    et = datetime.strptime(ev_acc[k][:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=ZoneInfo("UTC")).astimezone(NY)
    j, d0 = ev_j[k], ev_d0[k]
    print("  %-5s 8-K ET %s  d0=%s  AR(d0-1)=%+.3f  AR(d0)=%+.3f  AR(d0+1)=%+.3f" % (syms[j], et.strftime("%Y-%m-%d %H:%M"), days[d0], ar[d0 - 1, j], ar[d0, j], ar[d0 + 1, j] if d0 + 1 < T else np.nan))
sp = np.flatnonzero(ev_tm == "pre")
zm1p = np.abs(ar[ev_d0[sp] - 1, ev_j[sp]]) / sig[ev_j[sp]]
z0p = np.abs(ar[ev_d0[sp], ev_j[sp]]) / sig[ev_j[sp]]
flp = sp[(zm1p > 3) & (zm1p > z0p)]
print("pre flagged mean AR(d0-1)=%+.4f n=%d" % (np.mean(ar[ev_d0[flp] - 1, ev_j[flp]]), len(flp)))
zz = np.abs(ar) / sig
cond = mask[:-1] & mask[1:] & np.isfinite(zz[:-1]) & np.isfinite(zz[1:])
a = zz[:-1][cond]; b = zz[1:][cond]
print("random analog P(z_t>3 & z_t>z_t+1) = %.4f" % ((a > 3) & (a > b)).mean())
