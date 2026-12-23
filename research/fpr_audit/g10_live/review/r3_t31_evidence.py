# -*- coding: utf-8 -*-
import sys, json
from datetime import date
import fxa as F, lib as L
import t03_single as M

D = [date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 24), date(2026, 12, 28)]
TS = [F.T_of(d) for d in D]
T1, T2, T3 = TS[0][0], TS[1][0], TS[2][0]
HIST = F.make_hist(D[0])
MIN = F.MIN
V = "-v" in sys.argv


def tl(rig, since=0, n=16):
    out = []
    for e in rig.events("avg_position_suspect", "avg_position_fix", "avg_book_writeoff", "avg_halt", "avg_flat", "avg_done", "avg_order_found", "avg_resume", "avg_add_stopped", "avg_cut_stopped"):
        if L.ev_ms(e) >= since:
            x = e.get("how") or e.get("own") or e.get("reason") or e.get("date") or e.get("why") or ""
            out.append((L.ev_ms(e), f"{F.hhmm(L.ev_ms(e))[:14]} {e['type'].replace('avg_', '')}{'(' + str(x) + ')' if x else ''}{' ' + str(e.get('gap')) if e.get('gap') is not None else ''}"))
    return [s for _, s in sorted(out)][:n]


def show(name, fx, rig, r, since=0, extra=""):
    av = rig.avg()
    loose = [(o["kind"], o["st"], o["qty"], o["exec"], bool(o.get("checked"))) for o in av["orders"].values() if o["kind"] != "sl" and o["st"] in ("UNKNOWN", "STUCK", "ABSENT")]
    flag = "!!" if fx.naked_max > 300_000 or abs(av["book"]["LONG"]["qty"] - fx.pos["LONG"][0]) > 0.005 else "  "
    print(f"{flag} {name}: 無停損最長 {fx.naked_max / 1000:.0f}s(停損不足 {fx.under_max / 1000:.0f}s);結束:交易所 {fx.pos['LONG'][0]}、帳上 {av['book']['LONG']['qty']}、"
          f"掛單 {[(a['trig'], a['qty']) for a in fx.live_algos()]}、halt={(av.get('halt') or {}).get('reason')}、closing={(av.get('closing') or {}).get('reason')};"
          f"帳上留著的不明市價單 {loose} {extra}\n      經過:{tl(rig, since)} | {r}", flush=True)
    if V:
        for t, m in rig.pushes:
            if t >= since:
                print("        ", F.hhmm(t), m.replace("\n", " | ")[:160])


def lagwin(a, b):
    return lambda f: 120_000 if a <= f.now <= b else 0


def e1():
    for lost in (True, False):
        for kind, dur in (("double", 90), ("double", 180), ("double", 400)):
            t_w = T1 + 180 * MIN
            st = {"n": 0}

            def hook(f, m, pth, p, st=st, lost=lost, kind=kind, dur=dur):
                if lost and m == "POST" and pth == "/fapi/v1/order" and f.now >= T1 and st["n"] == 0:
                    st["n"] = 1
                    return ("post", TimeoutError("The read operation timed out"))
                if pth == "/fapi/v2/positionRisk" and t_w <= f.now <= t_w + dur * 1000:
                    return M.KINDS[kind]()
            fx = F.FX(T1 - 16 * MIN, t_w + 40 * MIN, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
            if lost:
                for k in ("ord", "pos", "trades"):
                    fx.lag[k] = lagwin(T1 - 30_000, T1 + 10 * MIN)
            rig = F.Rig(fx, targets={D[0].isoformat(): 0.5}, mem=True)
            r = rig.run()
            show(f"E1 {'開倉單回應遺失 + 三個讀取落後 120 秒(之後用成交紀錄接手)' if lost else '對照:正常開倉'};3 小時後讀數 {kind} 持續 {dur} 秒", fx, rig, r,
                 extra=f";買單 {[(F.hhmm(o['time'])[6:], o['executedQty']) for o in fx.orders.values() if o['side'] == 'BUY']};停損紀錄 {[(F.hhmm(x[0])[6:], x[4]) for x in fx.stoplog][-3:]}")
            rig.done()


def e2(day=2):
    for lost in (True, False):
        for dur in ((90, 180) if day == 2 else (90,)):
            t_w = TS[day][0] + 60 * MIN
            st = {"n": 0}

            def hook(f, m, pth, p, st=st, lost=lost, dur=dur):
                if lost and m == "POST" and pth == "/fapi/v1/order" and p.get("side") == "SELL" and f.now >= T2 and st["n"] == 0:
                    st["n"] = 1
                    return ("post", TimeoutError("The read operation timed out"))
                if pth == "/fapi/v2/positionRisk" and t_w <= f.now <= t_w + dur * 1000:
                    return M.KINDS["half"]()
            fx = F.FX(T1 - 16 * MIN, T2 + 60 * MIN, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
            if lost:
                for k in ("ord", "pos", "trades"):
                    fx.lag[k] = lagwin(T2 - 30_000, T2 + 10 * MIN)
            tg = {D[0].isoformat(): 0.5, D[1].isoformat(): 0.2, D[2].isoformat(): 0.5, D[3].isoformat(): 0.5}
            rig = F.Rig(fx, targets=tg, mem=True)
            r = rig.run()
            h = (rig.avg().get("halt") or {})
            mid = f"第 2 天結束:交易所 {fx.pos['LONG'][0]}、帳上 {rig.avg()['book']['LONG']['qty']}、halt={h.get('reason')}"
            if h.get("code"):
                rig.guards["soxl_avg_resume"] = h["code"]
            fx.naked_max = fx.under_max = 0
            fx.end = t_w + 45 * MIN
            r = rig.run()
            show(f"E2 {'第 2 天(12-23)減倉單回應遺失 + 三個讀取落後 120 秒' if lost else '對照:第 2 天正常減倉'};重新進場後、{D[day]} 讀數回一半 {dur} 秒", fx, rig, r, since=T2 - MIN,
                 extra=f";{mid};賣單 {[(F.hhmm(o['time'])[:11], o['executedQty']) for o in fx.orders.values() if o['side'] == 'SELL']}")
            rig.done()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if not k.startswith("-"):
            {"E1": e1, "E2": e2, "E2d": lambda: e2(3)}[k]()
