# -*- coding: utf-8 -*-
import sys
import numpy as np
sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *
P = load_panel(); days, close, mkt = P["days"], P["close"], P["mkt_close"]; syms = [str(s) for s in P["symbols"]]
T, N = close.shape
fund, med = funding_ann(); fj_all = np.array([fund.get(s, med) for s in syms])
ev_j, ev_d0 = P["ev_j"].astype(int), P["ev_d0"].astype(int)
H = np.load("h1_mine.npz"); ev = H["h5_ev"]; nex = H["h5_nex"]; rm_real = H["h5_rm"]; r_real = H["h5_r"]
B = np.load("c1_base.npz"); mask = B["mask"]
rj = np.full((T, N), np.nan); rj[1:] = close[1:] / close[:-1] - 1
rmk = np.full(T, np.nan); rmk[1:] = mkt[1:] / mkt[:-1] - 1
beta = np.full(N, np.nan)
for j in range(N):
    m = mask[:, j] & np.isfinite(rj[:, j]) & np.isfinite(rmk)
    if m.sum() > 100:
        x, y = rmk[m], rj[m, j]
        beta[j] = np.cov(x, y)[0, 1] / x.var(ddof=1)
hold = 5
allowed = {}
for j in np.unique(ev_j):
    fb = int(P["first_bar"][j]); blk = np.zeros(T, bool)
    for d0 in ev_d0[ev_j == j]:
        blk[max(0, d0 - hold - 1): min(T - 1, d0 + 1) + 1] = True
    okp = np.isfinite(close[:, j]) & (close[:, j] > 0) & np.isfinite(mkt)
    cs = np.r_[0, np.cumsum(blk)]; e = np.arange(fb, T - hold)
    allowed[j] = e[okp[e] & okp[e + hold] & ((cs[e + hold + 1] - cs[e]) == 0)]
jj = ev[:, 1]
exp_rm = np.empty(len(ev)); exp_nex = np.empty(len(ev)); exp_badj = np.empty(len(ev))
for i, (k, j, d0, e, x) in enumerate(ev):
    a = allowed[int(j)]; c = a[(a >= e - 126) & (a <= e + 126)]
    rr = close[c + hold, j] / close[c, j] - 1; rmm = mkt[c + hold] / mkt[c] - 1
    cal = (days[c + hold] - days[c]).astype(int)
    net = rr - 0.0014 - fj_all[j] * cal / 365
    exp_rm[i] = rmm.mean(); exp_nex[i] = (net - rmm).mean(); exp_badj[i] = (net - beta[j] * rmm).mean()
net_real = nex + rm_real
badj_real = net_real - beta[jj] * rm_real
print("mean beta of event stocks %.2f (median %.2f)" % (np.nanmean(beta[jj]), np.nanmedian(beta[jj])))
print("SPY 5-day return: real windows %.5f vs placebo expectation %.5f" % (rm_real.mean(), exp_rm.mean()))
print("net_ex (minus SPY): real %.5f vs placebo expectation %.5f -> diff %.5f" % (nex.mean(), exp_nex.mean(), nex.mean() - exp_nex.mean()))
print("beta-adjusted (net - beta*SPY): real %.5f vs placebo expectation %.5f -> diff %.5f" % (np.nanmean(badj_real), np.nanmean(exp_badj), np.nanmean(badj_real) - np.nanmean(exp_badj)))
print("share of the real-vs-placebo gap explained by (beta-1)*market-return difference: %.1f%%" %
      (100 * (1 - (np.nanmean(badj_real) - np.nanmean(exp_badj)) / (nex.mean() - exp_nex.mean()))))
