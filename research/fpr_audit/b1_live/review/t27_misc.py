# -*- coding: utf-8 -*-
from fx3 import *
PATHS["L_flat"] = steps((0, 100), (372, 100), (372.2, 104.5), (410, 105))
T = TimeoutError("timed out"); BAD = ("pre", E(-4509, "x"))
which = sys.argv[1]


def res(name, fx, rig, why, extra=""):
    b = rig.b1(); ex = [r["time"] for r in fx.trades if r["side"] == B.EXIT[r["positionSide"]]]
    live = sum(a["st"] == "NEW" for a in fx.algos.values())
    print(f"{name}: {why[:60]} last={b.get('last_result')} 部位={fx.pos['LONG'][0]} 掛單={live} 出場=收盤{((max(ex) - CLOSE) / 1000 if ex else float('nan')):+.0f}s day={'OPEN' if b.get('day') else None} cum={b.get('cum_pnl', 0):.4f}/{fx.truth():.4f} {extra}", flush=True); rig.done()


if which == "a":
    for start, lab in ((372.35, "停損剛掛上(還沒查到過)"), (374, "停損已查到過")):
        for dur in (30, 120, 180, 210, 300, 420, 480, 600):
            fx = fresh3("L_flat"); a, b = OPEN + start * MIN, OPEN + start * MIN + dur * 1000
            fx.hook = lambda f, m, p, q: BAD if m == "GET" and a <= f.now < b and p.rsplit("/", 1)[-1] in ("algoOrder", "order") else None
            rig = Rig3(fx); why = rig.run(); res(f"{lab} 查單失敗 {dur:3d}s", fx, rig, why, f"裸倉={fx.naked_max / 1000:.0f}s")
if which == "b":
    for kind in ("停損觸發", "收盤平倉"):
        fx = fresh3("L_stop_at_close" if kind == "停損觸發" else "L_flat"); fx.end = OPEN + 380 * MIN; rig = Rig3(fx); rig.run()
        st = rig.state(); st["b1"]["day"].pop("ext_ms", None); json.dump(st, open(rig.state_path, "w", encoding="utf-8"), ensure_ascii=False)
        fx.end = CLOSE + 20 * MIN; why = rig.run(); res(f"升級時有部位、舊狀態缺 ext_ms({kind})", fx, rig, why, f"錯誤={[e['err'][:60] for e in rig.events('error')][:2]}")
if which == "c":
    for fn in ("_drain_bot_commands", "_drain_userstream", "_refresh_clock_offset", "_reconcile_pending", "_refresh_equity", "_check_kill_switch", "_check_bot_kill_switch", "_write_heartbeat"):
        fx = fresh3("L_flat"); rig = Rig3(fx); real = getattr(lt, fn)
        setattr(lt, fn, lambda *a, _r=real, **k: (_ for _ in ()).throw(ValueError("boom")) if fx.now > OPEN + 380 * MIN else _r(*a, **k))
        try: why = rig.run()
        finally: setattr(lt, fn, real)
        res(f"{fn} 從持倉中起每輪丟例外", fx, rig, why, f"推播={[m[:46] for _, m in rig.pushes if 'tick' in m][:2]}")
if which == "d":
    for lab, body in (("亂碼", "{{{"), ("不是物件", "[1,2]"), ("空檔", ""), ("數字", "5"), ("未知指令", '{"cmd": "xyz"}')):
        fx = fresh3("L_flat"); rig = Rig3(fx); done = [0]

        def hook(f, m, p, q):
            if f.now > OPEN + 380 * MIN and not done[0]: done[0] = 1; open(os.path.join(rig.dir, "bot_cmd.json"), "w", encoding="utf-8").write(body)
        fx.hook = hook; why = rig.run(); res(f"bot_cmd.json {lab}", fx, rig, why)
