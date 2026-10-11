# -*- coding: utf-8 -*-
import time
import numpy as np
from g6common import GL, load_hd_cached, load_perp_cached, signs_like_null, flip_with_signs, low_priority

low_priority()
t0 = time.time()
bars, W = load_hd_cached()
perp = load_perp_cached("CLUSDT")
load_perp_cached("BZUSDT")
print("load %.1fs bars %d windows %d" % (time.time() - t0, len(bars["t"]), len(W)))

o, h, l, c = bars["o"], bars["h"], bars["l"], bars["c"]
n = len(o)
rng_ = (h > l)
print("bars with range>0: %.4f" % rng_.mean())
for nm, m in [("O==H", h == o), ("O==L", l == o), ("H==C", h == c), ("L==C", l == c),
              ("H==C & not O==L", (h == c) & (l != o)), ("L==C & not O==H", (l == c) & (h != o)),
              ("tie h-o==o-l (both>0)", (h - o == o - l) & (h > o))]:
    print("  %-26s %.4f" % (nm, m.mean()))
dec = np.round(o[:200000] * 1000) / 1000
print("price on 0.001 grid share: %.4f ; on 0.01 grid: %.4f" % (np.mean(np.abs(dec - o[:200000]) < 1e-9),
                                                             np.mean(np.abs(np.round(o[:200000] * 100) / 100 - o[:200000]) < 1e-9)))

s = signs_like_null(n, GL.SEED + 1000 + 0)
nb = flip_with_signs(bars, s)
nb_gl = GL.signflip_bars(bars, np.random.default_rng(GL.SEED + 1000 + 0))
print("flip_with_signs == GL.signflip_bars:", all(np.array_equal(nb[k], nb_gl[k]) for k in "ohlc"))
nbx = flip_with_signs(bars, s, exact=True)
for nm, a, b in [("H2==C2", nb["h"] == nb["c"], nbx["h"] == nbx["c"]), ("L2==C2", nb["l"] == nb["c"], nbx["l"] == nbx["c"]),
                 ("H2==O2", nb["h"] == nb["o"], nbx["h"] == nbx["o"]), ("L2==O2", nb["l"] == nb["o"], nbx["l"] == nbx["o"])]:
    print("  flipped %-7s GL %.4f  exact %.4f" % (nm, a.mean(), b.mean()))
print("max rel diff exact vs GL (h,l): %.2e %.2e" % (np.max(np.abs(nbx["h"] / nb["h"] - 1)), np.max(np.abs(nbx["l"] / nb["l"] - 1))))

for d in GL.DELTAS:
    A = float(nb["o"][0])
    t1 = time.time()
    sk = GL.skeleton(nb, A, d)
    t2 = time.time()
    ks = []
    for K in GL.KS:
        t3 = time.time()
        ep = GL.walk(sk, K, nb, A, d, windows=W)
        ks.append("K%d %.1fs ep%d" % (K, time.time() - t3, len(ep["G"])))
    print("delta %.4f skeleton %.1fs steps %d amb %d | %s" % (d, t2 - t1, len(sk["sbar"]), sk["n_amb_bars"], "; ".join(ks)))
t1 = time.time()
r = GL.run_series(perp, key="week")
print("perp run_series %.1fs" % (time.time() - t1))
