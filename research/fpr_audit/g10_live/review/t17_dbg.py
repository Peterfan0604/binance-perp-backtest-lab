# -*- coding: utf-8 -*-
import sys, copy
import fxa as F, lib as L
import t10_crash as C
name = "stopfill"
snap = C.build(name)
fx0, rig0, tg, end = snap
fx = copy.deepcopy(fx0)
fx.end, fx.n_pt, fx.crash_at = end, 0, None
rig = F.Rig(fx, targets=tg, stub=True, mem=True)
rig.mem_state = dict(rig0.mem_state)
r = rig.run()
print("end", r, "halt", rig.avg().get("halt"), "pos", fx.pos, "equity", round(fx.equity(), 2))
for t, m, p, k in fx.writes:
    if t > C.T2 - 60_000:
        print("  ", F.hhmm(t), m, p.replace("/fapi/v1/", ""), k.get("side"), k.get("quantity"), k.get("triggerPrice") or k.get("algoId") or "", "px=", fx.path(t))
for e in rig.events("kill_switch", "bot_kill_switch", "avg_flat", "avg_halt", "avg_soft_stop", "avg_closed", "avg_order_unknown", "avg_stop_set", "avg_done"):
    if L.ev_ms(e) > C.T2 - 60_000:
        print("  EV", F.hhmm(L.ev_ms(e)), {k: v for k, v in e.items() if k in ("type", "reason", "day_pnl_pct", "code", "side", "trigger", "qty")})
for t, m in rig.pushes:
    if t > C.T2 + 15 * F.MIN:
        print("  PUSH", F.hhmm(t), m.replace("\n", " | ")[:200])
print("  交易所上的單:", [(F.hhmm(o["time"]), o["side"], o["origQty"], o["executedQty"], o["status"], o["clientOrderId"][:6]) for o in fx.orders.values() if o["time"] > C.T2 - 60_000])
print("  條件單:", [(a["trig"], a["qty"], a["st"], a["oid"]) for a in fx.algos.values()])
