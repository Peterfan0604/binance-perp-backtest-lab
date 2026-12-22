# -*- coding: utf-8 -*-
import sys, json
from datetime import date, timedelta
import fxa as F, lib as L
B = F.B
D1, D2 = date(2026, 12, 22), date(2026, 12, 23)
T1, S1 = F.T_of(D1)
T2, S2 = F.T_of(D2)
HIST = F.make_hist(D1)
OPEN1, CLOSE1 = S1["open_ms"], S1["close_ms"]
MIN = F.MIN


def pts(*p):
    p = [(OPEN1 + int(m * MIN), x) for m, x in p]

    def f(t):
        if t <= p[0][0]:
            return p[0][1]
        for (a, pa), (b, pb) in zip(p, p[1:]):
            if a <= t < b:
                return round(pa + (pb - pa) * (t - a) / (b - a), 2)
        return p[-1][1]
    return f


def who(fx):
    return [(F.hhmm(t), m, p.replace("/fapi/v1/", ""), k.get("side"), k.get("positionSide"), k.get("quantity"), k.get("triggerPrice"), (k.get("newClientOrderId") or k.get("clientAlgoId") or k.get("algoId"))) for t, m, p, k in fx.writes if "leverage" not in p]


def owner_map(rig):
    st = rig.state()
    own = {}
    for c in (((st.get("b1") or {}).get("day") or {}).get("orders") or {}):
        own[c] = "B1"
    for c in ((st.get("avg") or {}).get("orders") or {}):
        own[c] = "AVG"
    return own


def show(name, rig, fx, r, extra=""):
    st = rig.state()
    b1, av = st.get("b1") or {}, st.get("avg") or {}
    print(f"[{name}] end={r} pos={fx.pos['LONG'][0]}/{fx.pos['SHORT'][0]} live_algos={[(a['ps'], a['side'], a['trig'], a['qty']) for a in fx.live_algos()]} "
          f"b1.day={'有' if b1.get('day') else '無'} b1.last={b1.get('last_result')} avg.last_ok={av.get('last_ok')} avg.book={ {s: g['qty'] for s, g in (av.get('book') or {}).items()} } {extra}", flush=True)
    for w in who(fx):
        print("    ", w)
    print("     推播:", [m.replace("\n", " | ")[:110] for t, m in rig.pushes if "SOXL" in m or "設定衝突" in m])


def both():
    fx = F.FX(OPEN1 - 40 * MIN, T1 + 20 * MIN, pts((0, 45), (30, 45), (31, 47.5), (390, 47.5)), HIST, equity=1000.0)
    fx.b1 = {"sigma": 0.04, "day": D1}
    rig = F.Rig(fx, guards={"soxl_b1": True, "soxl_avg": True}, targets={D1.isoformat(): 0.5}, mem=True)
    r = rig.run()
    show("both(空手)", rig, fx, r, f"opens={len(F.opens(fx))}(應 0)")
    rig.done()


def switch_to_avg():
    fx = F.FX(OPEN1 - 40 * MIN, OPEN1 + 120 * MIN, pts((0, 45), (30, 45), (31, 47.5), (390, 47.8), (600, 47.8)), HIST, equity=1000.0)
    fx.b1 = {"sigma": 0.04, "day": D1}
    rig = F.Rig(fx, guards={"soxl_b1": True, "soxl_avg": False}, targets={D1.isoformat(): 0.5}, mem=True)
    r = rig.run()
    n0 = len(fx.writes)
    print("  切換前:pos", fx.pos, "algos", [(a["ps"], a["side"], a["trig"]) for a in fx.live_algos()])
    rig.guards.update(soxl_b1=False, soxl_avg=True)
    fx.end = CLOSE1 + 30 * MIN
    r = rig.run()
    own = owner_map(rig)
    show("switch_to_avg", rig, fx, r)
    b1_ids = set(k.get("clientAlgoId") or k.get("newClientOrderId") for t, m, p, k in fx.writes[:n0])
    pre = [(F.hhmm(t), m, p, k) for t, m, p, k in fx.writes[n0:] if t < CLOSE1 and "leverage" not in p]
    print("  切換後到收盤前的寫入(應該是空的,或只有 B1 自己的單):", pre)
    post = [(F.hhmm(t), m, p.replace('/fapi/v1/', ''), k.get("side"), k.get("positionSide"), k.get("quantity")) for t, m, p, k in fx.writes[n0:] if t >= CLOSE1]
    print("  收盤後:", post)
    rig.done()


def b1_pending():
    blocked = [True]

    def hook(fx, m, pth, p):
        if pth == "/fapi/v1/userTrades" and blocked[0]:
            return ("ret", [])
    fx = F.FX(OPEN1 - 40 * MIN, OPEN1 + 120 * MIN, pts((0, 45), (30, 45), (31, 47.5), (390, 47.8), (3000, 47.8)), HIST, equity=1000.0, hook=hook)
    fx.b1 = {"sigma": 0.04, "day": D1}
    rig = F.Rig(fx, guards={"soxl_b1": True, "soxl_avg": False}, targets={D1.isoformat(): 0.5, D2.isoformat(): 0.5}, mem=True)
    r = rig.run()
    rig.guards.update(soxl_b1=False, soxl_avg=True)
    fx.end = CLOSE1 + 125 * MIN
    r = rig.run()
    st = rig.state()
    show("b1_pending(第 1 天視窗結束)", rig, fx, r, f"b1 待對帳 {sum(1 for c in st['b1']['closed'] if not c.get('final'))} 筆;AVG 的寫入 = {len([1 for t, m, p, k in fx.writes if t > CLOSE1 + 2 * MIN])}")
    blocked[0] = False
    fx.end = T2 + 20 * MIN
    r = rig.run()
    show("b1_pending(B1 對完帳 → 第 2 天)", rig, fx, r)
    rig.done()


def switch_to_b1():
    for hold_fault in (False, True):
        n = [0]

        def hook(fx, m, pth, p):
            if hold_fault and m == "POST" and pth == "/fapi/v1/order" and fx.now > S2["open_ms"] and n[0] < 6:
                n[0] += 1
                return ("pre", (503, "<html>busy</html>"))
        fx = F.FX(T1 - 16 * MIN, S2["open_ms"] + 60 * MIN, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
        fx.b1 = {"sigma": 0.04, "day": D2}
        rig = F.Rig(fx, guards={"soxl_b1": False, "soxl_avg": True}, targets={D1.isoformat(): 0.5}, mem=True)
        r = rig.run()
        n0 = len(fx.writes)
        stop_ids = [a["cid"] for a in fx.live_algos()]
        rig.guards.update(soxl_b1=True, soxl_avg=False)
        fx.end = S2["open_ms"] + 200 * MIN
        r = rig.run()
        own = owner_map(rig)
        av_ids = set((rig.state().get("avg") or {}).get("orders") or {})
        print(f"== switch_to_b1(平倉{'前 6 次失敗' if hold_fault else '順利'})end={r} pos={fx.pos['LONG'][0]}/{fx.pos['SHORT'][0]} live={[(a['ps'], a['side'], a['trig'], a['qty']) for a in fx.live_algos()]}")
        for t, m, p, k in fx.writes[n0:]:
            cid = k.get("newClientOrderId") or k.get("clientAlgoId")
            tag = "AVG" if cid in av_ids else ("B1" if cid else "?")
            if m == "DELETE":
                a = fx.algos.get(int(k["algoId"]))
                tag = ("撤 AVG 的單" if a and a["cid"] in av_ids else "撤 B1 的單") if a else "?"
            print("    ", F.hhmm(t), m, p.replace("/fapi/v1/", ""), k.get("side"), k.get("positionSide"), k.get("quantity"), k.get("triggerPrice"), "←", tag)
        print("     推播:", [m.replace("\n", " | ")[:100] for t, m in rig.pushes[-8:] if "SOXL" in m])
        rig.done()


def both_hold():
    fx = F.FX(T1 - 16 * MIN, T1 + 10 * MIN, F.flat_path(45.0), HIST, equity=1000.0)
    fx.b1 = {"sigma": 0.04, "day": D2}
    rig = F.Rig(fx, guards={"soxl_b1": False, "soxl_avg": True}, targets={D1.isoformat(): 0.5, D2.isoformat(): 0.8}, mem=True)
    r = rig.run()
    n0 = len(fx.writes)
    rig.guards.update(soxl_b1=True, soxl_avg=True)
    fx.end = T2 + 10 * MIN
    r = rig.run()
    show("both_hold(第 2 天目標加碼到 80%)", rig, fx, r, f"第 2 天的開倉單 = {len([1 for t, k in F.opens(fx) if t > T1 + 60 * MIN])}(應 0)")
    rig.done()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        {"both": both, "switch_to_avg": switch_to_avg, "b1_pending": b1_pending, "switch_to_b1": switch_to_b1, "both_hold": both_hold}[k]()
