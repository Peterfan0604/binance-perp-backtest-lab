# -*- coding: utf-8 -*-
from t2_sweep import *
import itertools
T = TimeoutError("The read operation timed out")


def line(name, fx, rig, why, extra=""):
    b = rig.b1(); c = (b.get("closed") or [{}])[-1]
    sells = [round((r["time"] - CLOSE) / 1000) for r in fx.trades if r["side"] == B.EXIT[r["positionSide"]]]
    live = sum(a["st"] == "NEW" for a in fx.algos.values())
    ok = why == "Stop" and not fx.pos["LONG"][0] and not fx.pos["SHORT"][0] and not live and abs(b.get("cum_pnl", 0) - fx.truth()) < 1e-6 and not b.get("day")
    print(f"{'OK ' if ok else '★  '}{name}: 結束={why[:60]} 部位={fx.pos['LONG'][0]}/{fx.pos['SHORT'][0]} 掛單={live} 出場(距收盤秒)={sells} cum={b.get('cum_pnl', 0):.4f}/{fx.truth():.4f}"
          f" bot_day={((rig.state().get('bot_day') or {}).get('realized') or 0):.4f} n={b.get('n_closed')} day={'OPEN' if b.get('day') else None} maxpos={fx.maxpos} 裸倉={fx.naked_max / 1000:.0f}s {extra}", flush=True)
    return ok


def boot(name, down_s, slow, only=None, guards2=None, skew=0):
    fx = fresh("L_close"); fx.end = CLOSE - 10 * MIN; rig = Rig(fx); rig.run()
    fx.end = 10 ** 15; fx.advance(30_000); t0 = fx.now; fx.end = CLOSE + 20 * MIN; fx.skew = skew

    def hook(f, m, p, q):
        if f.now < t0 + down_s * 1000 and (only is None or p.endswith(only)):
            if slow: f.advance(slow * 1000)
            return ("pre", T)
    fx.hook = hook
    if guards2: rig.guards.update(guards2)
    n = len(rig.pushes); why = rig.run()
    line(name, fx, rig, why, f"退出時間=重啟後{(fx.now - t0) / 1000:.0f}s" if why != "Stop" else ""); rig.done()


print("--- 開機時連不上")
for d, s in ((30, 0), (100, 0), (130, 0), (100, 10), (200, 10), (260, 10), (600, 10)):
    boot(f"全部請求失敗 {d}s(每次{'逾時 10s' if s else '立刻失敗'})", d, s)
boot("只有讀帳戶失敗 100s", 100, 0, "v2/account")
boot("旗標已關但還有部位,讀帳戶失敗一次", 1, 0, "v2/account", {"soxl_b1": False})
boot("旗標已關但還有部位,沒有失敗(對照)", 0, 0, None, {"soxl_b1": False})
boot("重啟時本機慢 40 秒", 0, 0, None, None, -40_000)
boot("重啟時本機慢 3 秒", 0, 0, None, None, -3_000)


def savefail(name, t_fail, t_crash, t_back, recover, path="L_close"):
    fx = fresh(path); rig = Rig(fx); real = os.replace; on = [True]

    def bad(a, b, **k):
        if on[0] and str(b).endswith("_state.json") and fx.now >= t_fail: raise PermissionError(13, "存取被拒。", a, 5, b)
        return real(a, b, **k)
    os.replace = bad
    try:
        fx.end = t_crash; w1 = rig.run()
        fx.end = 10 ** 15; fx.advance(max(1000, t_back - fx.now)); fx.end = max(fx.now, CLOSE) + 20 * MIN; on[0] = not recover
        why = rig.run()
    finally:
        os.replace = real
    ok = line(f"{name} 第一段={w1}", fx, rig, why); rig.done(); return ok


print("--- 存檔從 t_fail 起一直失敗,t_crash 當機,t_back 重啟(存檔恢復)")
FILL = OPEN + int(372.2 * MIN)
F = {"掛單前": START - 1000, "掛單後未成交": START + 30_000, "停損掛上後": FILL + 60_000, "收盤那刻": CLOSE - 2000, "平倉後未對帳": CLOSE + 8_000}
C = {"成交前": FILL - 20_000, "停損剛掛上": FILL + 20_000, "持倉中": CLOSE - 8 * MIN, "收盤後30秒": CLOSE + 30_000, "對帳後": CLOSE + 4 * MIN}
bad = n = 0
for path in ("L_close", "S_stop", "L_stop_at_close"):
    for (fn, f), (cn, c), back in itertools.product(F.items(), C.items(), (5_000, 15 * MIN)):
        if f >= c: continue
        n += 1; bad += not savefail(f"[{path}] 失敗始於{fn} / 當機於{cn} / 停{back // 1000}s", f, c, c + back, True, path)
print(f"存檔失敗組合 {n},不乾淨 {bad}")
print("--- 重啟後存檔仍然失敗")
for cn in ("持倉中", "收盤後30秒"):
    savefail(f"失敗始於停損掛上後 / 當機於{cn} / 重啟仍失敗", F["停損掛上後"], C[cn], C[cn] + 5000, False)
