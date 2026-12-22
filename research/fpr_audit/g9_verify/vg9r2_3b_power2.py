# -*- coding: utf-8 -*-
from vg9_fast import *
from vg9r2_3_power import shift, power

w = real_seg(); B = book(w["seg"], [C, R], last=True)
for nm, k, yr in (("R", R, 177 / 16.8), ("C", C, 85 / 16.8)):
    v = B[k]["net"]; v = v[B[k]["seg"] == 1]; a, b, o = shift(v, 1.5), shift(v, 2.0), shift(v, 1.0); sd = v.std(ddof=1)
    for t, x, y in (("1.5 對 2.0", a, b), ("1.0 對 1.5", o, a), ("1.0 對 2.0", o, b)):
        dm = y.mean() - x.mean(); n80, n50 = ((1.645 + .8416) * sd / dm) ** 2, (1.645 * sd / dm) ** 2; r = {n: round(power(x, y, n), 2) for n in ((400, 500, 600) if t == "1.5 對 2.0" else (150, 200, 250) if t == "1.0 對 1.5" else (60, 80, 100))}
        print("%s PF %s:每筆平均差 %.2f%%(標準差 %.1f%%)→ 平均檢定 80%% 要 %.0f 筆 ≈ %.0f 年、50%% 要 %.0f 筆 ≈ %.0f 年;用觀察 PF 的檢定力 %s" % (nm, t, dm * 100, sd * 100, n80, n80 / yr, n50, n50 / yr, r))
