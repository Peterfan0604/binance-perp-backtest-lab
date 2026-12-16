# -*- coding: utf-8 -*-
from fx3 import *
ZERO = [{"symbol": S, "positionSide": s, "positionAmt": "0", "entryPrice": "0.0", "leverage": "20", "marginType": "cross"} for s in B.SIDES]


def out(name, fx, rig, why, t0):
    b = rig.b1(); live = sum(a["st"] == "NEW" for a in fx.algos.values()); f = lambda t: round((t - t0) / 1000)
    dele = [(f(t), [(a["side"], a["ps"]) for a in fx.algos.values() if str(a["id"]) == k["algoId"]][0]) for t, m, p, k in fx.reqs if m == "DELETE" and t >= t0]
    tk = [f(datetime.fromisoformat(e["ts"]).timestamp() * 1000) for e in rig.events("b1_takeover")]
    clean = not live and not fx.pos["LONG"][0] and not fx.pos["SHORT"][0] and not b.get("day")
    print(f"{'OK ' if clean and not fx.bad_cancel else '★  '}{name}: {why[:30]} last={b.get('last_result')} 接手於={tk} 撤單(重啟後秒)={dele[:4]} 誤撤={[(f(t), *x) for t, *x in fx.bad_cancel]} 重啟後裸倉={fx.naked_max / 1000:.0f}s"
          f" 殘={live} cum={b.get('cum_pnl', 0):.4f}/{fx.truth():.4f} n={b.get('n_closed')}", flush=True); rig.done()


def lost(name, zero_s=0, crash_min=380, lose=True, path="L_close", down=5_000, hook=None, end=20):
    fx = fresh3(path); fx.end = OPEN + int(crash_min * MIN); rig = Rig3(fx); rig.run()
    if lose: os.remove(rig.state_path)
    fx.end = 10 ** 15; fx.advance(down); t0 = fx.now; fx.naked = fx.naked_max = 0; fx.bad_cancel = []; fx.end = max(CLOSE, fx.now) + end * MIN
    fx.hook = hook or (lambda f, m, p, q: ("ret", ZERO) if p.endswith("positionRisk") and f.now < t0 + zero_s * 1000 else None)
    out(name, fx, rig, rig.run(), t0)


for z in (0, 30, 55, 70, 130): lost(f"狀態遺失、有部位有停損,重啟後部位讀數誤為 0 持續 {z}s", z)
for z in (0, 70): lost(f"同上但收盤後才重啟,誤為 0 {z}s", z, 388, True, "L_close", 5 * MIN)
for z in (70, 130): lost(f"對照:狀態還在,重啟後部位讀數誤為 0 {z}s", z, 380, False)
for k in (2, 20, 48, 59, 60, 61, 62, 65, 110):
    PATHS["tmp"] = steps((0, 100), (386.1 + k / 60, 100), (386.1 + k / 60 + .004, 104.5), (420, 105))
    lost(f"狀態遺失、15:56 重啟,{k}s 後才碰價", 0, 386, True, "tmp")
fx = fresh3("L_close", 300); rig = Rig3(fx); why = rig.run(); out("正常收工後閒置 5 小時", fx, rig, why, CLOSE)
