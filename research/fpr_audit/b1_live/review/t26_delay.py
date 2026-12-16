# -*- coding: utf-8 -*-
from fx3 import *
PATHS["L_flat"] = steps((0, 100), (372, 100), (372.2, 104.5), (410, 105))
ERR = {"5xx(會重試)": (("pre", E(-1000, "x", 500)), 0), "400 其他碼": (("pre", E(-4509, "x")), 0), "逾時 10 秒": (("pre", TimeoutError("The read operation timed out")), 10)}


def go(name, a, b, which, err, ambig=False):
    fx = fresh3("L_flat", 60); act, slow = ERR[err]; cut = []

    def hook(f, m, p, q):
        if ambig and m == "POST" and p.endswith("algoOrder") and q["positionSide"] == ambig and q["side"] == B.ENTER[ambig]: return ("post", E(-1000, "unknown", 503))
        if m == "GET" and OPEN + a * MIN <= f.now < OPEN + b * MIN and (p.endswith("algoOrder") and which in ("algo", "both") or p.endswith("/order") and which in ("order", "both")):
            if slow: f.advance(slow * 1000)
            return act
    fx.hook = hook; rig = Rig3(fx); why = rig.run(); b1 = rig.b1()
    ent = [r["time"] for r in fx.trades if r["side"] == B.ENTER[r["positionSide"]]]; ex = [r["time"] for r in fx.trades if r["side"] == B.EXIT[r["positionSide"]]]
    st = [t for t, m, p, k in fx.reqs if m == "POST" and p.endswith("algoOrder") and k["side"] == B.EXIT[k["positionSide"]]]
    clean = why == "Stop" and not b1.get("day") and not fx.pos["LONG"][0] and not fx.pos["SHORT"][0] and not any(x["st"] == "NEW" for x in fx.algos.values()) and abs(b1.get("cum_pnl", 0) - fx.truth()) < 1e-6
    print(f"{'OK ' if clean else '★  '}{name:34s}|{err:10s}| last={b1.get('last_result'):15s} 成交→停損={((st[0] - ent[0]) / 1000 if st and ent else -1):6.0f}s 出場=收盤{((max(ex) - CLOSE) / 1000 if ex else 0):+6.0f}s 裸倉={fx.naked_max / 1000:4.0f}s 停損單={len(st)} 權重/分={max(fx.weights.values())} cum={b1.get('cum_pnl', 0):.3f}/{fx.truth():.3f}", flush=True); rig.done()


for err in ERR:
    go("對照:沒有失敗", 0, 0, "both", err)
    go("持倉中→收盤後 10 分 全部單查不到", 388, 400, "both", err)
    go("只有條件單查不到,跨收盤", 388, 400, "algo", err)
    go("進場前就查不到,持續到收盤後", 371, 400, "both", err)
    go("進場前就查不到,30 分鐘後恢復", 371, 381, "both", err)
    go("LONG 進場單結果不明+查不到", 369, 400, "both", err, "LONG")
    go("SHORT 進場單結果不明+查不到", 369, 400, "both", err, "SHORT")
