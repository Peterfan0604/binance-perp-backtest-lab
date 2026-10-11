# -*- coding: utf-8 -*-
import json
import time

import numpy as np

from g6common import GL, load_hd_cached, signs_like_null, flip_with_signs, low_priority, HERE, null_from_file, tnow
from evalcore import run_hd

low_priority()
reps, th = null_from_file(min_reps=1)
bars, W = load_hd_cached()
n = len(bars["o"])
t = bars["t"]
dt = np.diff(t)
brk = np.flatnonzero((dt >= 30 * 60_000) & (dt <= 3 * 3_600_000))


def shift_bars(b, w):
    out = dict(b)
    f = np.exp(-w)
    out.update(o=b["o"] * f, h=b["h"] * f, l=b["l"] * f, c=b["c"] * f)
    return out


def art(kind, wbp):
    w = np.zeros(n)
    W_ = wbp * 1e-4
    if kind in ("A", "AB"):
        for k in range(1, 11):
            idx = brk - (10 - k)
            idx = idx[idx >= 0]
            w[idx] = np.maximum(w[idx], W_ * k / 10)
    if kind in ("B", "AB"):
        for k in range(0, 10):
            idx = brk + 1 + k
            idx = idx[idx < n]
            w[idx] = np.maximum(w[idx], W_ * (1 - k / 10))
    return w


def mg(b):
    r = run_hd(b, windows=W, want_trim=False)
    return {nm: float(p["main"]["G"].mean()) for nm, p in r["cells"].items()}


X0 = flip_with_signs(bars, signs_like_null(n, 4_400_001))
g0 = mg(X0)
flips = [signs_like_null(n, 4_400_100 + j) for j in range(3)]
gf0 = [mg(flip_with_signs(X0, s)) for s in flips]
res = {}
for kind, wbp in (("AB", 5.0), ("AB", 15.0), ("C", 1.25), ("PM", 0.0)):
    if kind == "PM":
        o_, c_ = X0["o"], X0["c"]
        g_ = np.zeros(n)
        g_[1:] = np.log(o_[1:] / c_[:-1])
        r_in = np.log(c_ / o_)
        drift_close = -0.5 * np.cumsum(g_ ** 2 + r_in ** 2)
        X1 = shift_bars(X0, -drift_close)
    elif kind == "C":
        rng = np.random.default_rng(5)
        X1 = dict(X0)
        eps = rng.choice([-1.0, 1.0], size=n) * wbp * 1e-4
        c1 = X0["c"] * np.exp(eps)
        X1.update(c=c1, h=np.maximum(X0["h"], c1), l=np.minimum(X0["l"], c1))
    else:
        X1 = shift_bars(X0, art(kind, wbp))
    g1 = mg(X1)
    gf1 = [mg(flip_with_signs(X1, s)) for s in flips]
    row = {}
    for nm in g0:
        sd = th["mu"][nm]["sd_mean_G"]
        d_real = g1[nm] - g0[nm]
        d_null = [a[nm] - b[nm] for a, b in zip(gf1, gf0)]
        row[nm] = dict(shift_z=(d_real - float(np.mean(d_null))) / sd, d_real_z=d_real / sd,
                       d_null_z=float(np.mean(d_null)) / sd, d_null_sd_z=float(np.std(d_null)) / sd)
    res["%s_%gbp" % (kind, wbp)] = row
    print(tnow(), kind, wbp, {k: round(v["shift_z"], 3) for k, v in row.items()}, flush=True)
(HERE / "e4_spread.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
