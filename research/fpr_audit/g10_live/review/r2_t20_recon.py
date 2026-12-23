# -*- coding: utf-8 -*-
import sys, json
from datetime import date
import fxa as F, lib as L

D1, D2 = date(2026, 12, 22), date(2026, 12, 23)
T1, S1 = F.T_of(D1)
T2, S2 = F.T_of(D2)
HIST = F.make_hist(D1)
MIN = F.MIN


def base(end_min=120, hook=None, targets=None, guards=None, equity=1000.0, path=None):
    fx = F.FX(T1 - 16 * MIN, T1 + end_min * MIN, path or F.flat_path(45.0), HIST, equity=equity, hook=hook)
    rig = F.Rig(fx, targets=targets or {D1.isoformat(): 0.5, D2.isoformat(): 0.5}, guards=guards, mem=True)
    return fx, rig


def out(name, fx, rig, r, t_event=None, extra=""):
    av = rig.avg()
    halts = [(F.hhmm(L.ev_ms(e)), e.get("reason")) for e in rig.events("avg_halt")]
    fixes = [(F.hhmm(L.ev_ms(e)), e.get("side"), e.get("gap"), e.get("how")) for e in rig.events("avg_position_fix")]
    susp = [F.hhmm(L.ev_ms(e)) for e in rig.events("avg_position_suspect")]
    canc = [F.hhmm(t) for t, k in F.cancels(fx)]
    lat = ""
    if t_event and fixes:
        lat = f" 事件到改帳 {(L.ev_ms(rig.events('avg_position_fix')[0]) - t_event) / 1000:.0f}s"
    flag = "!!" if fx.naked_max > 300_000 else "  "
    print(f"{flag} {name}: 無停損最長 {fx.naked_max / 1000:.0f}s(停損不足 {fx.under_max / 1000:.0f}s);懷疑 {susp[:2]} 改帳 {fixes[:3]}{lat};停機 {halts[:2]};撤停損 {canc[:3]};"
          f"結束:交易所 {fx.pos['LONG'][0]}/{fx.pos['SHORT'][0]}、帳上 {av.get('book', {}).get('LONG', {}).get('qty')}、掛單 {[(a['trig'], a['qty']) for a in fx.live_algos()]} {extra}| {r}", flush=True)


def ext():
    for when, wname in ((3, "成交後 3 分鐘"), (360, "成交後 6 小時")):
        for frac in (1.0, 0.4):
            for tk, tname in (("ok", "成交紀錄正常"), ("lag180", "成交紀錄晚 180 秒"), ("fail", "成交紀錄一直逾時"), ("empty", "成交紀錄一直回空")):
                done = []

                def hook(f, m, pth, p, when=when, frac=frac, tk=tk, done=done):
                    if f.now >= T1 + when * MIN and not done:
                        done.append(f.now)
                        f.force_close("LONG", frac)
                    if pth == "/fapi/v1/userTrades" and done:
                        if tk == "fail":
                            return ("pre", TimeoutError("timed out"))
                        if tk == "empty":
                            return ("ret", [])
                fx, rig = base(end_min=when + 40, hook=hook)
                if tk == "lag180":
                    fx.lag["trades"] = 180_000
                r = rig.run()
                out(f"ext {wname} 平掉 {int(frac * 100)}% {tname}", fx, rig, r, done[0] if done else None)
                rig.done()


def wrong():
    import t03_single as M
    for when, wname in ((2, "成交後 2 分鐘起"), (360, "成交後 6 小時起")):
        for kind in ("zeros", "half", "double"):
            for dur in (3, 8, 20, 40):
                def hook(f, m, pth, p, when=when, kind=kind, dur=dur):
                    if pth == "/fapi/v2/positionRisk" and T1 + when * MIN <= f.now <= T1 + (when + dur) * MIN:
                        return M.KINDS[kind]()
                fx, rig = base(end_min=when + dur + 30, hook=hook)
                r = rig.run()
                out(f"wrong {wname} 讀數 {kind} 持續 {dur} 分鐘", fx, rig, r)
                rig.done()


def stale():
    for lag in (60, 300, 600, 880, 1000, 1200, 1800, 3600):
        fx, rig = base(end_min=max(60, lag // 60 + 40))
        fx.lag["pos"] = lambda f, lag=lag: lag * 1000 if f.now >= T1 - 30_000 else 0
        r = rig.run()
        out(f"stale 開倉後部位讀數落後 {lag}s", fx, rig, r)
        rig.done()
    for lag in (300, 1200):
        fx, rig = base(end_min=lag // 60 + 40)
        fx.lag["pos"] = lambda f, lag=lag: lag * 1000 if f.now >= T1 - 30_000 else 0
        fx.lag["trades"] = lag * 1000
        r = rig.run()
        out(f"stale 部位讀數與成交紀錄都落後 {lag}s", fx, rig, r)
        rig.done()


def more():
    for tk, tname in (("ok", "成交紀錄正常"), ("fail", "成交紀錄一直逾時"), ("lag600", "成交紀錄晚 10 分鐘")):
        done = []

        def hook(f, m, pth, p, tk=tk, done=done):
            if f.now >= T1 + 30 * MIN and not done:
                done.append(f.now)
                f.nid += 1
                q, pp = 5.0, f.pos["LONG"]
                pp[1] = (pp[0] * pp[1] + q * f.px) / (pp[0] + q)
                pp[0] = round(pp[0] + q, 8)
                f._trade(f.nid, "BUY", "LONG", q)
                f._mark()
            if pth == "/fapi/v1/userTrades" and done and tk == "fail":
                return ("pre", TimeoutError("timed out"))
        fx, rig = base(end_min=60, hook=hook)
        if tk == "lag600":
            fx.lag["trades"] = 600_000
        r = rig.run()
        out(f"more 外來加碼 5 張 {tname}", fx, rig, r, done[0] if done else None)
        rig.done()
    for tk, tname in (("ok", "成交紀錄正常"), ("fail", "成交紀錄一直逾時")):
        def hook(f, m, pth, p, tk=tk):
            if pth == "/fapi/v1/userTrades" and f.now > T1 + 9 * MIN and tk == "fail":
                return ("pre", TimeoutError("timed out"))
        fx, rig = base(end_min=10, hook=hook)
        r = rig.run()
        rig.mem_state.clear()
        t_lost = fx.now
        fx.end = T1 + 40 * MIN
        r = rig.run()
        out(f"more 狀態檔遺失後重啟 {tname}", fx, rig, r, t_lost)
        rig.done()


def misc():
    import t03_single as M

    def hook(f, m, pth, p):
        if pth == "/fapi/v2/positionRisk" and T2 - 3 * MIN <= f.now <= T2 + 1 * MIN:
            return M.KINDS["zeros"]()
    fx = F.FX(T1 - 16 * MIN, T2 + 30 * MIN, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
    rig = F.Rig(fx, targets={D1.isoformat(): 0.5, D2.isoformat(): 0.8}, mem=True)
    r = rig.run()
    decs = [(e["date"], F.hhmm(L.ev_ms(e))) for e in rig.events("avg_decision")]
    out("misc 第 2 天 T 前後讀數回 0 共 4 分鐘", fx, rig, r, extra=f"決策 {decs} 開倉 {[(F.hhmm(t), k['quantity']) for t, k in F.opens(fx)]}")
    rig.done()
    done = []

    def hook2(f, m, pth, p):
        if f.now >= T1 + 60 * MIN and not done:
            done.append(f.now)
            f.force_close("LONG", 1.0)
        if pth == "/fapi/v2/positionRisk" and T1 + 55 * MIN <= f.now <= T1 + 75 * MIN:
            return ("pre", TimeoutError("timed out"))
    fx, rig = base(end_min=110, hook=hook2)
    r = rig.run()
    out("misc 部位讀不到 20 分鐘、期間被強平", fx, rig, r, done[0])
    rig.done()
    for off in (True, False):
        done = []

        def hook3(f, m, pth, p, done=done):
            if f.now >= T1 + 360 * MIN and not done:
                done.append(f.now)
                f.force_close("LONG", 0.4)
            if pth == "/fapi/v1/userTrades" and done:
                return ("pre", TimeoutError("timed out"))
        fx, rig = base(end_min=362, hook=hook3)
        r = rig.run()
        if off:
            rig.guards["soxl_avg"] = False
        fx.end = T1 + 400 * MIN
        r = rig.run()
        out(f"misc 懷疑期間{'關旗標' if off else ''}重啟(外來平掉 40%、成交紀錄查不到)", fx, rig, r, done[0])
        rig.done()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        {"ext": ext, "wrong": wrong, "stale": stale, "more": more, "misc": misc}[k]()
