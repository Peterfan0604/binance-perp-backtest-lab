# -*- coding: utf-8 -*-
import sys, json, os
from datetime import date
import fxa as F, lib as L
import t03_single as M

D = [date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 24), date(2026, 12, 28), date(2026, 12, 29)]
TS = [F.T_of(d) for d in D]
T1, T2 = TS[0][0], TS[1][0]
HIST = F.make_hist(D[0])
MIN = F.MIN
V = "-v" in sys.argv


def tl(rig, n=14):
    out = []
    for e in rig.events("avg_position_suspect", "avg_position_fix", "avg_missed", "avg_book_writeoff", "avg_halt", "avg_flat", "avg_done", "avg_cut_stopped", "avg_soft_stop"):
        k = e["type"].replace("avg_", "")
        x = e.get("how") or e.get("own") or e.get("reason") or e.get("date") or e.get("why") or ""
        out.append((L.ev_ms(e), f"{F.hhmm(L.ev_ms(e))[:11]} {k}{'(' + str(x) + ')' if x else ''}{' ' + str(e.get('gap')) if e.get('gap') is not None else ''}"))
    return [s for _, s in sorted(out)][:n]


def show(name, fx, rig, r, extra=""):
    av = rig.avg()
    cl = [(F.hhmm(t)[:11], k["quantity"]) for t, k in F.closes(fx)]
    flag = "!!" if fx.naked_max > 300_000 or (fx.pos["LONG"][0] > 0 and not fx.live_algos() and not av.get("closing")) else "  "
    print(f"{flag} {name}: 無停損最長 {fx.naked_max / 1000:.0f}s(停損不足 {fx.under_max / 1000:.0f}s);結束:交易所 {fx.pos['LONG'][0]}、帳上 {av['book']['LONG']['qty']}、"
          f"掛單 {[(a['trig'], a['qty']) for a in fx.live_algos()]}、halt={(av.get('halt') or {}).get('reason')}、closing={(av.get('closing') or {}).get('reason')}、last_ok={av.get('last_ok')};"
          f"平倉單 {cl[:6]}(共 {len(cl)});撤單 {len(F.cancels(fx))} 次 {extra}\n      經過:{tl(rig)} | {r}", flush=True)
    if V:
        for t, m in rig.pushes:
            print("        ", F.hhmm(t), m.replace("\n", " | ")[:150])


def long_():
    t_x = T1 + 360 * MIN
    end = TS[3][0] + 30 * MIN
    cases = [("外來平倉 100%,成交紀錄一直回空", ("ext", 1.0, "empty")), ("外來平倉 100%,成交紀錄一直逾時", ("ext", 1.0, "fail")),
             ("外來平倉 40%,成交紀錄一直回空", ("ext", 0.4, "empty")), ("外來平倉 40%,成交紀錄一直逾時", ("ext", 0.4, "fail")),
             ("讀數一直回 0(實際部位沒變)", ("read", "zeros", None)), ("讀數一直回一半(實際部位沒變)", ("read", "half", None)),
             ("讀數回 0 持續 20 小時後恢復(跨過第 2 天決策)", ("read", "zeros", 20 * 60)), ("讀數回兩倍 30 分鐘後恢復", ("read", "double", 30)),
             ("外來平倉 40%、成交紀錄回空;卡住時重啟一次", ("ext+restart", 0.4, "empty"))]
    pick = [int(x) for x in os.environ.get('LONG_ONLY', '').split(',') if x]
    for name, (kind, a, b) in [c for i, c in enumerate(cases) if not pick or i in pick]:
        done = []

        def hook(f, m, pth, p, kind=kind, a=a, b=b, done=done):
            if kind.startswith("ext"):
                if f.now >= t_x and not done:
                    done.append(f.now)
                    f.force_close("LONG", a)
                if pth == "/fapi/v1/userTrades" and done:
                    return ("pre", TimeoutError("timed out")) if b == "fail" else ("ret", [])
            elif pth == "/fapi/v2/positionRisk" and f.now >= t_x and (b is None or f.now <= t_x + b * MIN):
                return M.KINDS[a]()
        fx = F.FX(T1 - 16 * MIN, end, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
        rig = F.Rig(fx, targets={d.isoformat(): 0.5 for d in D}, mem=True)
        if kind == "ext+restart":
            fx.end = t_x + 90 * MIN
            rig.run()
            fx.end = end
        r = rig.run()
        show("long " + name, fx, rig, r)
        rig.done()


def stopover():
    t_x = T1 + 60 * MIN
    t_d = T1 + 120 * MIN
    pts = [(T1 - 20 * MIN, 45.0), (t_d, 45.0), (t_d + 5 * MIN, 35.0), (T1 + 3000 * MIN, 35.0)]

    def path(t):
        if t <= pts[0][0]:
            return pts[0][1]
        for (a, pa), (b, pb) in zip(pts, pts[1:]):
            if a <= t < b:
                return round(pa + (pb - pa) * (t - a) / (b - a), 4)
        return pts[-1][1]
    tt = t_d
    while path(tt) > 36.0:
        tt += 1000
    for mode in (None, "filled", "reject_child", "reject_algo"):
        for frac in (0.4, 1.0):
            done = []

            def hook(f, m, pth, p, done=done, frac=frac):
                if f.now >= t_x and not done:
                    done.append(f.now)
                    f.force_close("LONG", frac)
                if pth == "/fapi/v1/userTrades" and done and f.now < tt:
                    return ("ret", [])
            fx = F.FX(T1 - 16 * MIN, t_d + 60 * MIN, path, HIST, equity=1000.0, hook=hook)
            fx.over_stop = mode
            rig = F.Rig(fx, guards={"daily_loss_limit_pct": 50.0, "bot_daily_loss_limit_pct": 0.0}, targets={D[0].isoformat(): 0.5}, mem=True)
            r = rig.run()
            flat_t = next((x[0] for x in fx.series if x[0] > tt and x[1] == 0), None)
            show(f"stopover 外來平掉 {int(frac * 100)}% 後卡住 → 跌破停損;交易所對過大的停損:{mode or '成交到部位為止、其餘失效(預設)'}", fx, rig, r,
                 extra=f";越過停損價 → 交易所空手 {(flat_t - tt) / 1000 if flat_t else None} 秒")
            rig.done()


def own():
    for kind, dur in (("half", 3), ("half", 20), ("zeros", 20), (None, 0)):
        st = {"cid": None, "n": 0}

        def hook(f, m, pth, p, st=st, kind=kind, dur=dur):
            if m == "POST" and pth == "/fapi/v1/order" and p.get("side") == "SELL" and f.now >= T2 and st["n"] == 0:
                st["n"], st["cid"], st["t"] = 1, p.get("newClientOrderId"), f.now
                return ("pre", TimeoutError("timed out"))
            if m == "GET" and pth == "/fapi/v1/order" and st["cid"] and p.get("origClientOrderId") == st["cid"] and f.now <= st["t"] + 90_000:
                return ("ret", {})
            if kind and pth == "/fapi/v2/positionRisk" and T2 + 5 * MIN <= f.now <= T2 + (5 + dur) * MIN:
                return M.KINDS[kind]()
        fx = F.FX(T1 - 16 * MIN, T2 + 60 * MIN, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
        rig = F.Rig(fx, targets={D[0].isoformat(): 0.5, D[1].isoformat(): 0.2}, mem=True)
        r = rig.run()
        od = [(o["kind"], o["st"], o["qty"], o["exec"]) for o in rig.avg()["orders"].values() if o["kind"] != "sl"][-3:]
        show(f"own 減倉單結果不明(其實沒成交)+ 讀數 {kind or '正常(對照)'} {dur} 分鐘", fx, rig, r, extra=f";市價單 {od};停損紀錄 {[(F.hhmm(x[0])[6:], x[3], x[4]) for x in fx.stoplog][-4:]}")
        rig.done()


def ownstop():
    t_q = T1 + 10 * MIN
    for out_s, dur in ((330, 2), (330, 0), (120, 2)):
        def hook(f, m, pth, p, out_s=out_s, dur=dur):
            if m == "GET" and pth in ("/fapi/v1/algoOrder", "/fapi/v1/openAlgoOrders") and t_q <= f.now <= t_q + out_s * 1000:
                return ("pre", TimeoutError("timed out"))
            if dur and pth == "/fapi/v2/positionRisk" and t_q + 480_000 <= f.now <= t_q + 480_000 + dur * MIN:
                return M.KINDS["zeros"]()
        fx = F.FX(T1 - 16 * MIN, T1 + 70 * MIN, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
        rig = F.Rig(fx, targets={D[0].isoformat(): 0.5}, mem=True)
        r = rig.run()
        sl = [(o["st"], o["qty"], o["exec"], bool(o.get("hit"))) for o in rig.avg()["orders"].values() if o["kind"] == "sl"]
        show(f"ownstop 條件單查詢 + 掛單清單逾時 {out_s} 秒;之後讀數回 0 持續 {dur} 分鐘", fx, rig, r, extra=f";停損單紀錄 {sl};停損掛單紀錄 {[(F.hhmm(x[0])[6:], x[4]) for x in fx.stoplog]}")
        rig.done()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if not k.startswith("-"):
            if k.startswith("long:"):
                os.environ["LONG_ONLY"] = k[5:]
                k = "long"
            {"long": long_, "stopover": stopover, "own": own, "ownstop": ownstop}[k]()
