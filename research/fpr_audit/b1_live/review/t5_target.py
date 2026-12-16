# -*- coding: utf-8 -*-
from t2_sweep import *


def rep(name, fx, rig, why, extra=""):
    b = rig.b1()
    live = [(a["side"], a["ps"], a["trig"]) for a in fx.algos.values() if a["st"] == "NEW"]
    print(f"[{name}] end={why[:90]} last={b.get('last_result')} day={'OPEN' if b.get('day') else None} 部位 L/S={fx.pos['LONG'][0]}/{fx.pos['SHORT'][0]} 掛單={live}"
          f" 裸倉最長={fx.naked_max / 1000:.0f}s cum={b.get('cum_pnl', 0):.4f} truth={fx.truth():.4f} {extra}", flush=True)


def restart_after(path, crash_min, back_min, lose, end_min, name):
    fx = FX(path, now=OPEN - 5 * MIN, end=OPEN + crash_min * MIN)
    rig = Rig(fx)
    rig.run()
    fx.end = 10 ** 15
    if lose:
        os.remove(rig.state_path)
    fx.advance(OPEN + back_min * MIN - fx.now)
    fx.end = OPEN + int(end_min * MIN)
    why = rig.run()
    rep(name, fx, rig, why, f"成交時間(開盤後分)={[round((r['time'] - OPEN) / MIN, 1) for r in fx.trades]} 推播={[m[:60] for _, m in rig.pushes][-3:]}")
    rig.done()


night = steps((0, 100), (385, 100), (600, 101), (620, 104.5), (640, 103), (900, 103))
restart_after(night, 380, 386, True, 598, "A1 狀態檔遺失,15:56 重開(too_late),到晚上 19:28 為止")
restart_after(night, 380, 386, True, 800, "A2 同上,晚上價格碰到上緣")
restart_after(night, 380, 400, True, 598, "A3 狀態檔遺失,收盤後才重開")
restart_after(night, 380, 400, False, 598, "A4 對照:狀態檔還在,收盤後才重開")
tch = steps((0, 100), (100, 100), (100.1, 104.5), (101, 104.5), (110, 95.5), (115, 99), (900, 99))
restart_after(tch, 90, 112, True, 598, "A5 狀態檔遺失,停機期間兩邊都成交")


def blockq(code_body, name, first_lost=True):
    fx = fresh("L_close")
    seen = {}

    def hook(f, m, p, q):
        if m == "POST" and p.endswith("algoOrder") and q["side"] == "SELL" and q["positionSide"] == "SHORT" and first_lost:
            seen["cid"] = q["clientAlgoId"]
            return ("pre", TimeoutError("The read operation timed out"))
        if m == "GET" and p.endswith("algoOrder") and q.get("clientAlgoId") == seen.get("cid"):
            return ("pre", code_body)
        return None
    fx.hook = hook
    fx.end = CLOSE + 30 * MIN
    rig = Rig(fx)
    why = rig.run()
    rep(name, fx, rig, why, f"推播={[m[:80] for _, m in rig.pushes][-3:]}")
    rig.done()


blockq(E(-2013, "Order does not exist."), "B0 對照:回 -2013")
blockq(E(-4509, "Algo order does not exist."), "B1 沒收到的條件單回別的錯誤碼")
blockq((500, '{"code":-1000,"msg":"internal"}'), "B2 那一張單的查詢一直 500")


def emptypos():
    fx = fresh("L_close"); t0 = OPEN + int(380 * MIN)
    fx.hook = lambda f, m, p, q: ("ret", []) if p.endswith("positionRisk") and t0 <= f.now < t0 + 70_000 else None
    fx.end = CLOSE + 30 * MIN
    rig = Rig(fx); why = rig.run(); rep("C positionRisk 回 [] 70 秒", fx, rig, why, f"推播={[m[:70] for _, m in rig.pushes][-6:]}"); rig.done()


emptypos()
