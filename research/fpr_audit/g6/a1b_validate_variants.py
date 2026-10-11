# -*- coding: utf-8 -*-
import time, numpy as np
from g6common import GL, load_hd_cached, signs_like_null, flip_with_signs, low_priority
from evalcore import run_hd
low_priority()
bars, W = load_hd_cached()
nb = flip_with_signs(bars, signs_like_null(len(bars["o"]), 123457))
t0 = time.time(); r1 = GL.run_series(nb, windows=W, variants=GL.VARIANTS_HD); t1 = time.time()
r2 = run_hd(nb, windows=W); t2 = time.time()
worst = {}
for v in ("main", "trim", "stress"):
    for c in r1["cells"][v]:
        for k in r1["cells"][v][c]:
            a, b = r1["cells"][v][c][k], r2["cells"][c][v][k]
            if v != "stress":
                assert np.array_equal(a, b), (v, c, k)
            d = float(np.max(np.abs(a - b)) / max(1e-300, np.max(np.abs(a)))) if np.max(np.abs(a)) > 0 else 0.0
            worst[(v, k)] = max(worst.get((v, k), 0.0), d)
print("main/trim identical; worst relative diff per (variant, field):")
for kk, d in sorted(worst.items()):
    print("  ", kk, "%.2e" % d)
print("GL %.1fs  run_hd %.1fs" % (t1 - t0, t2 - t1))
