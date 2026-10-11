# -*- coding: utf-8 -*-
import math
import time

import numpy as np

from g6common import GL, load_hd_cached, load_perp_cached, signs_like_null, flip_with_signs, low_priority
from fastgrid import skeleton_fast, run_series_fast

low_priority()
bars, W = load_hd_cached()
perp = load_perp_cached("CLUSDT")
n = len(bars["o"])
ok_all = True


def same(a, b):
    return all(a[k] == b[k] for k in ("sbar", "sdir", "slev", "sgap", "j0", "n_amb_bars", "n_amb_steps"))


for seed in (GL.SEED + 1000 + 7, 4242, 77):
    nb = flip_with_signs(bars, signs_like_null(n, seed))
    for order in ("near", "fewest"):
        for d in GL.DELTAS:
            for ph in GL.PHASES:
                A = float(nb["o"][0]) * math.exp(-ph * d)
                t1 = time.time()
                a = GL.skeleton(nb, A, d, order=order)
                t2 = time.time()
                b = skeleton_fast(nb, A, d, order=order)
                t3 = time.time()
                ok = same(a, b)
                ok_all &= ok
                if ph == 0.0:
                    print("seed %d %s d=%.4f ph=%.2f same=%s steps=%d GL %.2fs fast %.2fs" %
                          (seed, order, d, ph, ok, len(a["sbar"]), t2 - t1, t3 - t2), flush=True)
                if not ok:
                    print("   MISMATCH", seed, order, d, ph)

rng = np.random.default_rng(11)
m = 300_000
t = np.cumsum(np.where(rng.random(m) < 0.003, 3_600_000, 60_000)).astype(np.int64)
ret = rng.standard_normal(m) * 0.0012
cl = np.round(80 * np.exp(np.cumsum(ret)), 2)
op = np.concatenate([[80.0], cl[:-1]])
op = np.where(rng.random(m) < 0.05, np.round(op * np.exp(rng.standard_normal(m) * 0.003), 2), op)
hi = np.maximum(np.maximum(op, cl), np.round(np.maximum(op, cl) * np.exp(np.abs(rng.standard_normal(m)) * 0.0008), 2))
lo = np.minimum(np.minimum(op, cl), np.round(np.minimum(op, cl) * np.exp(-np.abs(rng.standard_normal(m)) * 0.0008), 2))
sb, _ = GL.sanitize_bars(t, op, hi, lo, cl)
for order in ("near", "fewest"):
    for d in GL.DELTAS:
        for ph in GL.PHASES:
            A = float(sb["o"][0]) * math.exp(-ph * d)
            ok = same(GL.skeleton(sb, A, d, order=order), skeleton_fast(sb, A, d, order=order))
            ok_all &= ok
            if not ok:
                print("   SYN MISMATCH", order, d, ph)
print("synthetic checked", flush=True)

nb = flip_with_signs(bars, signs_like_null(n, 999))
t1 = time.time()
r1 = GL.run_series(nb, windows=W, variants=GL.VARIANTS_HD)
t2 = time.time()
r2 = run_series_fast(nb, windows=W, variants=GL.VARIANTS_HD)
t3 = time.time()
eq = all(np.array_equal(r1["cells"][v][c][k], r2["cells"][v][c][k]) for v in r1["cells"] for c in r1["cells"][v]
         for k in r1["cells"][v][c])
ok_all &= eq
print("run_series HD all cells/variants identical=%s  GL %.1fs fast %.1fs" % (eq, t2 - t1, t3 - t2))
pf = flip_with_signs(perp, signs_like_null(len(perp["o"]), 31337))
p1 = GL.run_series(pf, key="week", want_pos=True)
p2 = run_series_fast(pf, key="week", want_pos=True)
eq = all(np.array_equal(p1["cells"]["main"][c][k], p2["cells"]["main"][c][k]) for c in p1["cells"]["main"]
         for k in p1["cells"]["main"][c])
ok_all &= eq
print("run_series perp(want_pos, funding) identical=%s" % eq)
print("ALL SAME:", ok_all)
