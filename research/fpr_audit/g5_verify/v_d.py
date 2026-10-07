# -*- coding: utf-8 -*-
import json
import math
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *

P = load_panel()
days, close, mkt = P["days"], P["close"], P["mkt_close"]
syms = [str(s) for s in P["symbols"]]
T, N = close.shape
fund, med = funding_ann()
fj_all = np.array([fund.get(s, med) for s in syms])
ev_j, ev_d0 = P["ev_j"].astype(int), P["ev_d0"].astype(int)
H = np.load("h1_mine.npz")
rng = np.random.default_rng(12345)


def trims(x):
    x = np.sort(x)
    n = len(x); k = int(math.floor(n * 0.05))
    return x[: n - k].mean(), x[k: n - k].mean(), np.median(x)


hold = 5
ev = H["h5_ev"]; nex = H["h5_nex"]
allowed = {}
for j in np.unique(ev_j):
    fb = int(P["first_bar"][j])
    blk = np.zeros(T, bool)
    for d0 in ev_d0[ev_j == j]:
        blk[max(0, d0 - hold - 1): min(T - 1, d0 + 1) + 1] = True
    okp = np.isfinite(close[:, j]) & (close[:, j] > 0) & np.isfinite(mkt)
    cs = np.r_[0, np.cumsum(blk)]
    e = np.arange(fb, T - hold)
    allowed[j] = e[okp[e] & okp[e + hold] & ((cs[e + hold + 1] - cs[e]) == 0)]
cands = [allowed[int(j)][(allowed[int(j)] >= e - 126) & (allowed[int(j)] <= e + 126)] for (k, j, d0, e, x) in ev]
jj = ev[:, 1]
fj = fj_all[jj]
res = []
pooled = []
for b in range(300):
    pick = np.array([c[int(rng.random() * len(c))] for c in cands])
    x = pick + hold
    v = close[x, jj] / close[pick, jj] - 1 - 0.0014 - fj * (days[x] - days[pick]).astype(int) / 365 - (mkt[x] / mkt[pick] - 1)
    res.append((v.mean(),) + trims(v))
    if b < 20:
        pooled.append(v)
res = np.array(res)
real = (nex.mean(),) + trims(nex)
names = ["mean", "drop_top5_mean", "sym_trim5_mean(5%both)", "median"]
print("H1 hold-5: real vs placebo (300 runs, seed 12345)")
for i, nm in enumerate(names):
    print("  %-24s real=%+.5f | placebo median=%+.5f p5=%+.5f p95=%+.5f share>0=%.3f | real pctl=%.1f" %
          (nm, real[i], np.median(res[:, i]), np.percentile(res[:, i], 5), np.percentile(res[:, i], 95), (res[:, i] > 0).mean(), (res[:, i] <= real[i]).mean() * 100))
pv = np.concatenate(pooled)
from statistics import NormalDist
sk = ((pv - pv.mean()) ** 3).mean() / pv.std() ** 3
print("  placebo window net_ex distribution: skew=%.2f, top-5%% mean=%.4f, bottom-5%% mean=%.4f" % (sk, np.sort(pv)[-len(pv)//20:].mean(), np.sort(pv)[:len(pv)//20].mean()))
skr = ((nex - nex.mean()) ** 3).mean() / nex.std() ** 3
print("  real event net_ex: skew=%.2f, top-5%% mean=%.4f, bottom-5%% mean=%.4f, sd=%.4f" % (skr, np.sort(nex)[-247:].mean(), np.sort(nex)[:247].mean(), nex.std()))
print("  shift needed for drop-top-5%% > 0: %.4f (i.e. real mean would need to be %.4f)" % (-real[1], nex.mean() - real[1]))

tr = H["h5_trade"].astype(bool); yrs = H["h5_yrs"]
print("  real tradable: mean %+.5f drop_top5 %+.5f sym_trim %+.5f" % ((nex[tr].mean(),) + trims(nex[tr])[:2]))

fo = json.loads((HYPO / "fomc_dates.json").read_text(encoding="utf-8"))
fdates = sorted({x["date"] for x in fo["scheduled"] if not x.get("future")})
for tk in ("SPY", "QQQ"):
    dates, adj, _, _ = load_yahoo(tk)
    ds = [str(d) for d in dates]; idx = {d: i for i, d in enumerate(ds)}
    fi = {idx[t] for t in fdates if t in idx}
    ev2 = [(idx[t] - 1, idx[t]) for t in fdates if "2009-01-01" <= t <= ds[-1]]
    e = np.array([v[0] for v in ev2]); x = np.array([v[1] for v in ev2])
    net = adj[x] / adj[e] - 1 - 0.0014 - 0.005 * (dates[x] - dates[e]).astype(int) / 365
    cand = np.array([i for i in range(max(1, e.min()), len(dates)) if i not in fi and i - 1 not in fi and i + 1 not in fi])
    cn = adj[cand] / adj[cand - 1] - 1 - 0.0014 - 0.005 * (dates[cand] - dates[cand - 1]).astype(int) / 365
    rr = np.array([(lambda v: (v.mean(),) + trims(v))(cn[rng.choice(len(cand), len(ev2), replace=False)]) for _ in range(2000)])
    realh = (net.mean(),) + trims(net)
    print("H2 %s (n=%d):" % (tk, len(net)))
    for i, nm in enumerate(names):
        print("  %-24s real=%+.5f | placebo median=%+.5f share>0=%.3f | real pctl=%.1f" %
              (nm, realh[i], np.median(rr[:, i]), (rr[:, i] > 0).mean(), (rr[:, i] <= realh[i]).mean() * 100))
    print("  gross mean of non-FOMC candidate days: %+.5f ; cost per trade 0.14%%" % ((adj[cand] / adj[cand - 1] - 1).mean()))
