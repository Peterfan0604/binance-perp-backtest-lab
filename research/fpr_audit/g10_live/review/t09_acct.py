# -*- coding: utf-8 -*-
import sys, json, os
from datetime import date, timedelta
import fxa as F, lib as L

D = [date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 24), date(2026, 12, 28)]
TS = [F.T_of(d) for d in D]
HIST = F.make_hist(D[0])
MIN = F.MIN


def lin(points):
    def f(t):
        if t <= points[0][0]:
            return points[0][1]
        for (a, pa), (b, pb) in zip(points, points[1:]):
            if a <= t < b:
                return round(pa + (pb - pa) * (t - a) / (b - a), 4)
        return points[-1][1]
    return f


def tail(rig, key=("SOXL", "kill", "斷路器", "對帳", "保留", "暫停", "恢復")):
    return [F.hhmm(t) + " " + m.replace("\n", " | ")[:150] for t, m in rig.pushes if any(k in m for k in key)]


def ks():
    T1, S1 = TS[0]
    utc0 = F.B._utc_ms(D[1])
    p = lin([(T1 - 20 * MIN, 45.0), (T1 + 30 * MIN, 45.0), (utc0 - 10 * MIN, 47.0), (utc0 + 60 * MIN, 47.0), (utc0 + 180 * MIN, 40.6), (TS[2][0] + 60 * MIN, 41.0)])
    fx = F.FX(T1 - 16 * MIN, TS[2][0] + 20 * MIN, p, HIST, equity=1000.0)
    rig = F.Rig(fx, targets={D[0].isoformat(): 0.8, D[1].isoformat(): 0.8, D[2].isoformat(): 0.5}, mem=True)
    r = rig.run()
    av = rig.avg()
    print(f"[ks] end={r} pos={fx.pos['LONG'][0]} live={[(a['trig'], a['qty']) for a in fx.live_algos()]} halt={av.get('halt')} last_ok={av.get('last_ok')} equity={fx.equity():.1f}")
    for t, m, pth, k in fx.writes:
        if "leverage" not in pth:
            print("    ", F.hhmm(t), m, pth.replace("/fapi/v1/", ""), k.get("side"), k.get("quantity"), k.get("triggerPrice") or k.get("algoId") or "")
    for x in tail(rig):
        print("     PUSH", x)
    print("     事件:", [(e["type"], e.get("reason"), e.get("no_add")) for e in rig.events("avg_flat", "avg_halt", "avg_done", "kill_switch", "ks_flattened", "ks_flatten_err", "avg_add_stopped")])
    rig.done()


def pause():
    T1, _ = TS[0]
    sent = set()

    def hook(fx, m, pth, p):
        for name, at, cmd in (("p", TS[1][0] - 30 * MIN, "pause"), ("r", TS[2][0] + 30 * MIN, "resume")):
            if fx.now >= at and name not in sent:
                sent.add(name)
                rig.cmd(cmd)
    fx = F.FX(T1 - 16 * MIN, TS[3][0] + 20 * MIN, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
    rig = F.Rig(fx, targets=dict(zip([d.isoformat() for d in D], [0.5, 0.2, 0.8, 0.8])), mem=True)
    r = rig.run()
    b2, info = L.exposure(rig, fx, strict=False)
    print(f"[pause] end={r} pos={fx.pos['LONG'][0]} live={[(a['trig'], a['qty']) for a in fx.live_algos()]}")
    for row in info:
        print("    ", row[0], "w", row[2], "決策前", row[3]["LONG"], "→ 實際", row[5]["LONG"], "(沒暫停時應", row[4]["LONG"], ")", row[6], "no_add", row[7], "no_cut", row[8])
    print("     停損:", [(F.hhmm(t), trig, q) for t, ps, side, trig, q, px, eq, pos in fx.stoplog])
    for x in tail(rig, ("暫停", "恢復", "沒有開倉")):
        print("     PUSH", x)
    rig.done()


def reconcile():
    T1, _ = TS[0]
    for extra in ({}, {"reconcile_cancel_orphan_algos": True, "reserve_untracked_symbols": True}):
        fx = F.FX(T1 - 16 * MIN, T1 + 10 * MIN, F.flat_path(45.0), HIST, equity=1000.0)
        rig = F.Rig(fx, guards=extra, targets={D[0].isoformat(): 0.5, D[1].isoformat(): 0.8}, mem=True)
        r = rig.run()
        n_push, n_w = len(rig.pushes), len(fx.writes)
        fx.end = TS[1][0] + 10 * MIN
        r = rig.run()
        rec = rig.events("startup_reconcile")[-1]
        boot = [m[:120] for t, m in rig.pushes[n_push:n_push + 6]]
        print(f"[reconcile {extra or '帳戶設定'}] end={r} 對帳={ {k: rec[k] for k in ('clean', 'untracked_positions', 'orphan_algos', 'qty_mismatch')} } 保留={rig.events('reserved_symbols')[-1:]}"
              f" 重啟後撤單={[(F.hhmm(t), k) for t, m, p, k in fx.writes[n_w:] if m == 'DELETE' and t < TS[1][0]]} 第 2 天加碼後部位={fx.pos['LONG'][0]}")
        print("     重啟推播:", boot)
        rig.done()
    fx = F.FX(T1 - 16 * MIN, T1 + 10 * MIN, F.flat_path(45.0), HIST, equity=1000.0)
    rig = F.Rig(fx, targets={D[0].isoformat(): 0.5}, mem=True)
    r = rig.run()
    st = rig.state(); st["avg"]["book"]["LONG"]["qty"] = 5.0
    rig.mem_state[rig.state_path] = json.dumps(st)
    n_push = len(rig.pushes)
    fx.end = T1 + 20 * MIN
    r = rig.run()
    print(f"[reconcile 帳上 5.0、交易所 11.11] end={r} 推播={[m[:110] for t, m in rig.pushes[n_push:] if '對帳' in m or 'SOXL' in m]} 停損={[(a['trig'], a['qty']) for a in fx.live_algos()]} book={rig.avg()['book']['LONG']['qty']}")
    rig.done()


def botks():
    T1, _ = TS[0]
    utc0 = F.B._utc_ms(D[1])
    p = lin([(T1 - 20 * MIN, 45.0), (utc0 + 60 * MIN, 45.0), (utc0 + 180 * MIN, 41.0), (TS[2][0] + 60 * MIN, 41.0)])
    for tgt2, word in ((1.2, "加碼"), (0.3, "減倉")):
        fx = F.FX(T1 - 16 * MIN, TS[1][0] + 20 * MIN, p, HIST, equity=1000.0)
        rig = F.Rig(fx, targets={D[0].isoformat(): 0.8, D[1].isoformat(): tgt2}, mem=True)
        r = rig.run()
        dn = rig.events("avg_done")[-1]
        print(f"[botks 第 2 天目標{word} {tgt2}] end={r} pos={fx.pos['LONG'][0]} no_add={dn.get('no_add')} no_cut={dn.get('no_cut')} 斷路器事件={[e['type'] for e in rig.events('bot_kill_switch', 'kill_switch')]} "
              f"推播={[m[:60] for t, m in rig.pushes if '斷路器' in m][:2]}")
        rig.done()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        {"ks": ks, "pause": pause, "reconcile": reconcile, "botks": botks}[k]()
