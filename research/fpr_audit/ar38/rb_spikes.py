# -*- coding: utf-8 -*-
import os
from rb_common import *
from rb_lib import *
import pandas as pd
set_idle()
P = load_panel(big=("op", "hi", "cl", "qv", "ret", "retp", "rng"))
prep_fund(P)
T = int(P["T"]); syms = [str(s) for s in P["syms"]]
E = pd.read_csv(os.path.join(OUT, "rb_L_unit_events2.csv"))
ret, retp, op, cl, hi = P["ret"], P["retp"], P["op"], P["cl"], P["hi"]
rows = []
for _, e in E.iterrows():
    a, b, j = int(e.t), int(e.b), int(e.j)
    r = ret[a + 1:b + 3, j].astype(float)
    for k in range(len(r) - 1):
        x, y = r[k], r[k + 1]
        if np.isfinite(x) and np.isfinite(y) and abs(x) > 0.30 and np.sign(y) == -np.sign(x) and abs(y) > 0.5 * abs(x) / (1 + x):
            rows.append((e.sym, ts(a + 1 + k), round(x, 3), round(y, 3)))
print("持有期間內尖刺:", len(rows))
for z in rows: print("  ", z)
E["cw_minus_bh"] = E.raw - E.bh
print(E.sort_values("cw_minus_bh")[["sym", "t", "raw", "bh", "cw_minus_bh"]].head(8).assign(t=lambda d: d.t.map(ts)).to_string())
print(E.sort_values("cw_minus_bh")[["sym", "t", "raw", "bh", "cw_minus_bh"]].tail(5).assign(t=lambda d: d.t.map(ts)).to_string())
r0 = (1599372000000 - H0) // HOUR
print("worst-hour row", ts(r0))
sim = simulate(P, E.t.values, E.j.values, -np.ones(len(E)), 168)
for e in sim["ev"]:
    if e["t"] <= r0 <= e["b"]:
        w = -1 / max(sim["n"][r0], 10)
        print("   ", syms[e["j"]], "w %.3f" % w, "retp[r+1] %.3f" % float(retp[r0 + 1, e["j"]]), "contrib %.4f" % (w * float(retp[r0 + 1, e["j"]])),
              "open r+1 %.4g open r+2 %.4g" % (op[r0 + 1, e["j"]], op[r0 + 2, e["j"]]))
