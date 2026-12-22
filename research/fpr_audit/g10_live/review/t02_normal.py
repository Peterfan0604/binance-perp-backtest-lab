# -*- coding: utf-8 -*-
import sys, time
from datetime import date, timedelta
import fxa as F, lib as L
t0 = time.time()
TG = {"2026-12-22": 0.30, "2026-12-23": 0.50, "2026-12-24": 0.45, "2026-12-28": 0.20, "2026-12-29": -0.40, "2026-12-30": -0.60, "2026-12-31": 0.0,
      "2027-01-04": 0.03, "2027-01-05": -0.03, "2027-01-06": 0.0}
d0, d1 = date(2026, 12, 22), date(2027, 1, 6)
T0, _ = F.T_of(d0)
T1, _ = F.T_of(d1)
start, end = T0 - 20 * F.MIN, T1 + 30 * F.MIN
path, P = L.rw_path(start, (end - start) // F.MIN + 5, 45.0, 0.0004, seed=3)
fx = F.FX(start, end, path, F.make_hist(d0), equity=1000.0)
rig = F.Rig(fx, targets=TG, mem='-m' in sys.argv)
r = rig.run()
bad = L.basics(rig, fx, r, naked_ms=5000) + L.stop_sanity(fx) + L.residual(fx)
b2, info = L.exposure(rig, fx)
bad += b2
for row in info:
    print(row)
decs = rig.events("avg_decision")
for e in decs:
    T, ses = F.T_of(date.fromisoformat(e["date"]))
    lag = L.ev_ms(e) - T
    if not 0 <= lag <= 5000:
        bad.append(f"決策時點 {e['date']} 距 T {lag} ms")
if [e["date"] for e in decs] != sorted(TG):
    bad.append(f"決策日 {[e['date'] for e in decs]} != {sorted(TG)}")
print("stops:", [(F.hhmm(t), ps, trig, q, round(px, 2)) for t, ps, side, trig, q, px, eq, pos in fx.stoplog])
print("naked_max ms", fx.naked_max, "under_max ms", fx.under_max, "writes", len(fx.writes), "yahoo", len(fx.yf_reqs))
first_open = [(F.hhmm(t), k["side"], k["quantity"]) for t, k in F.opens(fx)]
print("opens", first_open)
print("closes", [(F.hhmm(t), k["side"], k["quantity"]) for t, k in F.closes(fx)])
print("cancels", [(F.hhmm(t), k) for t, k in F.cancels(fx)])
print("final pos", fx.pos, "algos", [(a["ps"], a["trig"], a["qty"]) for a in fx.live_algos()], "equity", round(fx.equity(), 2))
print("end:", r, "| secs", round(time.time() - t0, 1))
print("VIOLATIONS:", bad if bad else "none")
if "-v" in sys.argv:
    L.show(rig, fx, 80)
import json, os
st = rig.state()
av = st.get("avg") or {}
print("狀態檔:", (os.path.getsize(rig.state_path) if not rig.mem else len(rig.mem_state[rig.state_path])), "bytes;avg 段", len(json.dumps(av)), "bytes;各鍵大小",
      sorted(((k, len(json.dumps(v))) for k, v in av.items()), key=lambda x: -x[1])[:6], ";orders", len(av.get("orders") or {}), "closed", len(av.get("closed") or []))
print("Yahoo 請求的標頭(全部):", sorted({(k, v[:40]) for t, u, hd, to in fx.yf_reqs for k, v in hd.items()}), ";逾時設定", sorted({to for t, u, hd, to in fx.yf_reqs}))
print("對外主機:", sorted({u.split('/')[2] for t, u, hd, to in fx.yf_reqs}), "+ fapi.binance.com(假交易所會擋其他主機)")
rig.done()
