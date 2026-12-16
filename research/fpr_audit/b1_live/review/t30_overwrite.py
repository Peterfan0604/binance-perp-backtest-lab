# -*- coding: utf-8 -*-
from t23_qty import *
BAD = ("pre", E(-4509, "x"))
for late in (0.2, 0.1):
    fx = fresh3("L_flat"); fx.child_plan = [{"stages": [(0, round(1 - late, 2), P), (40_000, 1, N)]}]
    fx.hook = lambda f, m, p, q: BAD if m == "GET" and p.endswith("/order") and OPEN + 372.45 * MIN <= f.now < OPEN + 376 * MIN else None
    rig = Rig3(fx); why = rig.run(); b = rig.b1()
    st = [(round((t - OPEN) / MIN, 2), m, k.get("quantity") or next(a["qty"] for a in fx.algos.values() if str(a["id"]) == k["algoId"])) for t, m, p, k in fx.reqs if p.endswith("algoOrder") and (m == "POST" and k["side"] == "SELL" and k["positionSide"] == "LONG" or m == "DELETE")]
    print(f"先成 {1 - late:.1f}、補 {late}: 停損動作={st[:6]} 誤撤={[x[1:] for x in fx.bad_cancel]} 裸倉={fx.naked_max / 1000:.0f}s cum={b.get('cum_pnl', 0):.4f}/{fx.truth():.4f}"); rig.done()
