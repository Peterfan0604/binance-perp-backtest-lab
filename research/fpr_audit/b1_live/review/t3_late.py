# -*- coding: utf-8 -*-
from t2_sweep import *

ALLP = dict(PATHS)
ALLP["L_stop_bounce"] = steps((0, 100), (372, 100), (372.2, 104.5), (378, 104), (379, 95.5), (379.5, 99), (395, 99))
ALLP["L_then_S"] = steps((0, 100), (372, 100), (372.2, 104.5), (374, 104), (375, 95.5), (395, 94))
PATHS.update(ALLP)


def go(path, plan, stale=None, guards=None):
    fx = fresh(path); fx.child_plan = [dict(p) for p in plan]; fx.stale = stale
    fx.end = CLOSE + 45 * MIN
    rig = Rig(fx, guards)
    why = rig.run()
    b = rig.b1(); c = b.get("closed") or []
    flags = []
    if why != "Stop": flags.append(why)
    if fx.pos["LONG"][0] or fx.pos["SHORT"][0] or any(a["st"] == "NEW" for a in fx.algos.values()) or b.get("day"): flags.append("!!殘留")
    if fx.maxpos > 1.0001: flags.append("!!超量")
    if abs((b.get("cum_pnl") or 0) - fx.truth()) > 1e-6: flags.append("!!損益差")
    bd = (rig.state().get("bot_day") or {}).get("realized", 0)
    if abs(bd - fx.truth()) > 1e-6: flags.append("!!bot_day差")
    if fx.naked_max > 180_000: flags.append("!!裸倉")
    lastt = max([r["time"] for r in fx.trades], default=0)
    print(f"{path:16s} plan={plan} last={b.get('last_result')} n={b.get('n_closed')} recs={[(x['reason'], x.get('src')) for x in c]} cum={b.get('cum_pnl', 0):.4f} truth={fx.truth():.4f}"
          f" bot_day={bd:.4f} naked={fx.naked_max / 1000:.0f}s maxpos={fx.maxpos} 最後成交=收盤{(lastt - CLOSE) / 1000:+.0f}s {' '.join(flags)}", flush=True)
    rig.done()


if __name__ == "__main__":
    D = [10, 40, 65, 90, 130, 200, 400]
    for d in D:
        go("L_close", [{"delay": d * 1000}])
    for d in D:
        go("S_stop", [{}, {"delay": d * 1000}])
        go("L_stop_bounce", [{}, {"delay": d * 1000}])
    for d in D:
        go("L_close", [{}, {"delay": d * 1000}])
    for d in (40, 90, 200):
        go("L_close", [{"delay": d * 1000, "fill": 0.5}])
        go("L_close", [{}, {"delay": d * 1000, "fill": 0.5}])
        go("L_close", [{}, {"delay": d * 1000, "fill": 0.0}])
        go("L_stop_bounce", [{}, {"delay": d * 1000, "fill": 0.5}])
        go("L_then_S", [{"delay": d * 1000}])
        go("L_stop_at_close", [{}, {"delay": d * 1000}, {"delay": d * 1000}])
        go("L_close", [{"delay": d * 1000}, {"delay": d * 1000}, {"delay": d * 1000}])
