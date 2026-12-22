# -*- coding: utf-8 -*-
import sys, time
from datetime import date
import fxa as F
t0 = time.time()
d = date(2026, 12, 22)
T, ses = F.T_of(d)
hist = F.make_hist(d)
fx = F.FX(T - 20 * F.MIN, T + 10 * F.MIN, F.flat_path(45.0), hist, equity=1000.0)
rig = F.Rig(fx, targets={d.isoformat(): 0.5}, stub=False)
r = rig.run()
print("end:", r, getattr(rig, "tb", ""))
for t, m, p, k in fx.writes:
    print(F.hhmm(t), m, p, k)
for t, m in rig.pushes:
    print(F.hhmm(t), "PUSH", m.replace("\n", " | ")[:300])
print("pos", fx.pos, "algos", [(a["ps"], a["side"], a["trig"], a["qty"]) for a in fx.live_algos()], "naked_max", fx.naked_max, "bad", fx.bad_params)
print("yahoo reqs", [(F.hhmm(t), u.split("chart/")[1][:12], hd) for t, u, hd, to in fx.yf_reqs])
print("out tail:", rig.out[-600:])
print("n_pt", fx.n_pt, "secs", round(time.time() - t0, 1))
rig.done()
