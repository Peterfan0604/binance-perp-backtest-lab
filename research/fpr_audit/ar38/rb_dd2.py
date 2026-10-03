from rb_common import *
from rb_lib import *
import pandas as pd, os
set_idle()
P = load_panel(big=("cl", "qv", "retp", "rng")); prep_fund(P)
T = int(P["T"])
E = pd.read_csv(os.path.join(OUT, "rb_L_unit_events2.csv"))
t, j = E.t.values.astype(np.int64), E.j.values.astype(np.int64)
for lab, kw in (("CW", {}), ("BH", dict(wmode="bh")), ("BH stop50", dict(wmode="bh", cap=0.5)), ("BH stop25", dict(wmode="bh", cap=0.25))):
    sim = simulate(P, t, j, -np.ones(len(t)), 168, **kw)
    sl = slice(152, T - 1)
    net = sim["gross"][sl] - sim["cfix"][sl] - COEF * sim["crng"][sl]; fu = sim["fund"][sl]
    hedge = np.zeros(T); hedge[:-1] = sim["bexp"][:-1] * P["btcp"][1:] + sim["netexp"][:-1] * P["ew_residp"][1:]
    for nm, x in (("price", net), ("price+fund", net + fu), ("hedged+fund", net + fu - hedge[sl])):
        eq = np.cumprod(1 + x); pk = np.maximum.accumulate(eq)
        i = int(np.argmax(1 - eq / pk)); p = int(np.argmax(eq[:i + 1]))
        print("%-10s %-12s maxdd %.3f peak %s trough %s  end/peak %.3f  end/alltime-peak %.3f" % (lab, nm, 1 - eq[i] / eq[p], ts(152 + p), ts(152 + i), eq[-1] / eq[p], eq[-1] / pk[-1]))
