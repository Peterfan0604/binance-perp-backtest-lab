# -*- coding: utf-8 -*-
from fx3 import *
E5 = ("pre", E(-1000, "x", 500))
F0 = OPEN + int(372.2 * MIN)
PATHS["L_dip"] = steps((0, 100), (372, 100), (372.2, 104.5), (376, 104), (376.1, 95.8), (376.3, 99), (390, 100), (410, 100))
PATHS["L_flat"] = steps((0, 100), (372, 100), (372.2, 104.5), (410, 105))
VERB = "-v" in sys.argv


def go(name, path, plan, fails, force=(), expect=None):
    fx = fresh3(path); fx.child_plan = [dict(p) for p in plan]; todo = [(OPEN + int(m * MIN), s, r) for m, s, r in force]

    def hook(f, m, p, q):
        for x in list(todo):
            if f.now >= x[0]: todo.remove(x); f.force_close(x[1], x[2])
        if m == "GET":
            for a, b, w in fails:
                if OPEN + a * MIN <= f.now < OPEN + b * MIN and (p.endswith("algoOrder") and w in ("algo", "both") or p.endswith("/order") and w in ("order", "both")): return E5
    fx.hook = hook; rig = Rig3(fx); why = rig.run(); b = rig.b1()
    live = sum(a["st"] == "NEW" for a in fx.algos.values()); tr = fx.truth()
    fixes = [(round((datetime.fromisoformat(e["ts"]).timestamp() * 1000 - OPEN) / MIN, 2), e["side"], round(e["gap"], 4)) for e in rig.events("b1_position_fix")]
    cl = [r for r in fx.reqs if r[1] == "POST" and r[2].endswith("/order")]; st = [r for r in fx.reqs if r[1] == "POST" and r[2].endswith("algoOrder") and r[3]["side"] == B.EXIT[r[3]["positionSide"]]]
    over = max([own - act for _, _, own, act, *_ in rig.rows] or [0]); under = max([act - own for _, _, own, act, *_ in rig.rows] or [0])
    ok = why == "Stop" and not live and not fx.pos["LONG"][0] and not fx.pos["SHORT"][0] and not b.get("day") and abs(b.get("cum_pnl", 0) - tr) < 1e-6 and fx.naked_max <= 200_000 and not fx.bad_cancel and fx.maxpos <= 1.0
    print(f"{'OK ' if ok else '★  '}{name}: {why[:30]} last={b.get('last_result')} 裸倉={fx.naked_max / 1000:.0f}s 帳實不符最長={rig.mismatch():.0f}s(多{over:.2f}/少{under:.2f}) 修正={fixes} 停損單={len(st)} 平倉單={len(cl)}"
          f" 最後出場=收盤{(max([r['time'] for r in fx.trades], default=0) - CLOSE) / 1000:+.0f}s cum={b.get('cum_pnl', 0):.4f}/{tr:.4f} 誤撤={[(round((t - OPEN) / MIN, 2), *x) for t, *x in fx.bad_cancel]} 殘={live}", flush=True)
    if VERB or not ok:
        last = None
        for t, s, own, act, stop, ext, od in rig.rows:
            k = (s, own, act, stop, ext, str(od))
            if (own or act or stop) and k != last: print(f"       {(t - OPEN) / MIN:7.2f} {s} 帳{own} 實{act} 停損{stop} ext{ext} {od}")
            if own or act or stop: last = k
    rig.done(); return ok


P, X, N = "PARTIALLY_FILLED", "EXPIRED", "FILLED"
if __name__ == "__main__":
    en4 = {"stages": [(0, .4, P), (100_000, 1, N)]}; en4x = {"stages": [(0, .4, P), (100_000, .4, X)]}; en4f = {"stages": [(0, .4, P), (25_000, 1, N)]}
    go("1 進場先成 4 成、查得到,接著查詢失敗,20 秒後補滿", "L_flat", [en4f], [(372.4, 375, "both")])
    go("2 進場先成 4 成、查得到,接著查詢失敗,剩下沒成交", "L_flat", [en4x], [(372.4, 376, "both")])
    go("3 進場全程查不到(條件單端點),部分成交後補滿", "L_flat", [en4], [(372, 376, "algo")])
    go("4 進場查不到 → 接手 → 強制減倉 4 成 → 恢復", "L_flat", [{}], [(372, 378, "algo")], [(375, "LONG", .4)])
    go("5 進場查不到,接手前就被減倉 4 成 → 恢復", "L_flat", [{}], [(372, 378, "algo")], [(372.5, "LONG", .4)])
    go("6 停損先成 4 成且查不到 → 恢復", "L_dip", [{}, {"stages": [(0, .4, X)]}], [(376, 379, "algo")])
    go("7 停損成 4 成查不到 + 強制減倉 5 成 → 恢復", "L_dip", [{}, {"stages": [(0, .4, X)]}], [(376, 379, "algo")], [(377, "LONG", .5)])
    go("8 停損 4 成、50 秒後補滿、全程查不到 → 恢復", "L_dip", [{}, {"stages": [(0, .4, P), (80_000, 1, N)]}], [(376, 380, "algo")])
    go("9 強制減倉後,舊停損(1.0)在換單前觸發", "L_dip", [{}, {}], [], [(375.3, "LONG", .4)])
    go("10 強制減倉 + 換停損時查詢失敗 + 觸發", "L_dip", [{}, {}], [(375.5, 378, "algo")], [(374.5, "LONG", .4)])
    go("11 停損子單查不到(普通單端點),部分成交", "L_dip", [{}, {"stages": [(0, .6, P), (120_000, 1, N)]}], [(376, 381, "order")])
    go("12 收盤平倉單部分成交 + 查不到", "L_flat", [{}, {"stages": [(0, .5, X)]}], [(389.9, 394, "order")])
    go("13 收盤平倉單部分成交、遲到補滿、查不到", "L_flat", [{}, {"stages": [(0, .5, P), (90_000, 1, N)]}], [(389.9, 394, "both")])
    go("14 收盤前查詢全掛到收盤後 10 分 + 強制減倉", "L_flat", [{}], [(380, 400, "both")], [(385, "LONG", .3)])
    go("15 進場 4 成後查詢失敗,收盤時仍失敗", "L_flat", [{"stages": [(0, .4, P), (30_000, 1, N)]}], [(372.4, 396, "both")])
    go("16 兩次強制減倉夾一次停損部分成交(查不到)", "L_dip", [{}, {"stages": [(0, .3, X)]}], [(375.9, 381, "algo")], [(375, "LONG", .3), (378.5, "LONG", .5)])
    go("17 條件單查詢掛 1 → 17 分(停損反覆認不到)", "L_flat", [{}], [(373, 389, "algo")])
