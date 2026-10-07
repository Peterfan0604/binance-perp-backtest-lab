# -*- coding: utf-8 -*-
import sys
import numpy as np
sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *
P = load_panel(); days, close, mkt = P["days"], P["close"], P["mkt_close"]; syms = [str(s) for s in P["symbols"]]
sd, sa, sc, _ = load_yahoo("SPY")
pos = np.searchsorted(sd, days); ok = (pos < len(sd)) & (sd[np.minimum(pos, len(sd) - 1)] == days)
a = sa[pos[ok]]; m = mkt[ok]
ra, rm = a[1:] / a[:-1] - 1, m[1:] / m[:-1] - 1
print("mkt_close vs Yahoo SPY adjclose: days matched %d/%d, max |daily ret diff| %.2e, mean diff %.2e; vs raw close max diff %.2e" %
      (ok.sum(), len(days), np.abs(ra - rm).max(), (ra - rm).mean(), np.abs((sc[pos[ok]][1:] / sc[pos[ok]][:-1] - 1) - rm).max()))
H = np.load("h1_mine.npz"); ev = H["h5_ev"]; nex = H["h5_nex"]; cal = H["h5_cal"]
fund, med = funding_ann()
fj = np.array([fund.get(syms[j], med) for j in ev[:, 1]])
adj = np.where(fj < 0, fj * cal / 365, 0.0)
print("events with negative funding: %d ; mean net_ex if no funding income: %.6f (vs %.6f)" % ((fj < 0).sum(), (nex + adj).mean(), nex.mean()))
ej, ed = P["ev_j"], P["ev_d0"]
gap_prev = np.full(len(ej), 9999)
for j in np.unique(ej):
    idx = np.flatnonzero(ej == j); o = idx[np.argsort(ed[idx])]
    gap_prev[o[1:]] = np.diff(ed[o])
k5 = ev[:, 0]
g = gap_prev[k5]
for lo, hi in ((0, 40), (40, 50), (50, 9999)):
    s = (g >= lo) & (g < hi)
    print("gap to previous 2.02 event in [%d,%d) trading days: n=%d mean net_ex %.5f" % (lo, hi, s.sum(), nex[s].mean() if s.any() else np.nan))
print("mean net_ex excluding events <50d after previous: %.5f" % nex[g >= 50].mean())
