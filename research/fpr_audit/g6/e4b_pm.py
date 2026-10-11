# -*- coding: utf-8 -*-
import json
import sys

import numpy as np

from g6common import GL, load_hd_cached, signs_like_null, flip_with_signs, low_priority, HERE, null_from_file, tnow
from evalcore import run_hd

low_priority()
S = int(sys.argv[1]) if len(sys.argv) > 1 else 20
reps, th = null_from_file(min_reps=300)
bars, W = load_hd_cached()
n = len(bars["o"])


def mg(b):
    r = run_hd(b, windows=W, want_trim=False)
    return {nm: float(p["main"]["G"].mean()) for nm, p in r["cells"].items()}


D = []
for s in range(S):
    X0 = flip_with_signs(bars, signs_like_null(n, 4_500_000 + s))
    o_, c_ = X0["o"], X0["c"]
    g_ = np.zeros(n)
    g_[1:] = np.log(o_[1:] / c_[:-1])
    r_in = np.log(c_ / o_)
    f = np.exp(-0.5 * np.cumsum(g_ ** 2 + r_in ** 2))
    X1 = dict(X0)
    X1.update(o=o_ * f, h=X0["h"] * f, l=X0["l"] * f, c=c_ * f)
    a, b = mg(X0), mg(X1)
    D.append({nm: (b[nm] - a[nm]) / th["mu"][nm]["sd_mean_G"] for nm in a})
    print(tnow(), s, {k: round(v, 2) for k, v in D[-1].items()}, flush=True)
res = {}
for nm in D[0]:
    x = np.array([d[nm] for d in D])
    res[nm] = dict(n=len(x), mean_shift_sd=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(len(x))))
(HERE / "e4b_pm.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
for nm, r in res.items():
    print("%-12s convexity shift %+.3f ± %.3f sd" % (nm, r["mean_shift_sd"], r["se"]))
