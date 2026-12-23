# -*- coding: utf-8 -*-
import sys, json
from datetime import date
import fxa as F, lib as L

D1, D2 = date(2026, 12, 22), date(2026, 12, 23)
T1, _ = F.T_of(D1)
T2, S2 = F.T_of(D2)
HIST = F.make_hist(D1)
MIN = F.MIN


def Ex(code, msg="x", http=400):
    return (http, json.dumps({"code": code, "msg": msg}))


REJ = {"-1008": Ex(-1008, "overloaded", 503), "-2015": Ex(-2015, "Invalid API-key, IP, or permissions for action", 401), "-2019(清單以外)": Ex(-2019, "Margin is insufficient.")}
pts = [(T1 - 20 * MIN, 45.0), (T1 + 60 * MIN, 45.0), (T1 + 600 * MIN, 47.0), (T2 + 3000 * MIN, 47.0)]


def path(t):
    if t <= pts[0][0]:
        return pts[0][1]
    for (a, pa), (b, pb) in zip(pts, pts[1:]):
        if a <= t < b:
            return round(pa + (pb - pa) * (t - a) / (b - a), 4)
    return pts[-1][1]


for tg2, word in ((0.2, "減到 20%"), (-0.5, "反向 −50%")):
    for name, rej in REJ.items():
        for N in (4, 30, 130):
            log = []

            def hook(fx, m, pth, p, rej=rej, N=N, log=log):
                if m == "POST" and pth in ("/fapi/v1/order", "/fapi/v1/algoOrder") and fx.now >= T2 - 5000:
                    hit = pth == "/fapi/v1/order" and fx.now <= T2 + N * MIN
                    log.append((fx.now, pth, p.get("side"), p.get("positionSide"), p.get("quantity"), p.get("triggerPrice"), hit))
                    if hit:
                        return ("pre", rej)
            fx = F.FX(T1 - 16 * MIN, S2["close_ms"] + 135 * MIN, path, HIST, equity=1000.0, hook=hook)
            rig = F.Rig(fx, targets={D1.isoformat(): 0.5, D2.isoformat(): tg2}, mem=True)
            r = rig.run()
            av = rig.avg()
            cuts = [round((t - T2) / 1000) for t, pth, side, ps, q, tr, hit in log if pth.endswith("/order") and hit]
            stops = [(round((t - T2) / 1000), ps, tr, q) for t, pth, side, ps, q, tr, hit in log if pth.endswith("algoOrder")]
            dn = [e for e in rig.events("avg_done") if e.get("date") == D2.isoformat()]
            d = dn[0] if dn else {}
            gaps = sorted({b - a for a, b in zip(cuts, cuts[1:])})
            print(f"{'!!' if fx.naked_max > 300_000 else '  '} 目標 {word};下單端點回 {name} 持續 {N} 分鐘: 被拒的單 {len(cuts)} 張(間隔秒數 {gaps[:3]}…{gaps[-2:]});停損單 {stops};"
                  f"當天結果 no_cut={d.get('no_cut')} no_add={d.get('no_add')};結束:交易所 {fx.pos['LONG'][0]}/{fx.pos['SHORT'][0]}、掛單 {[(a['ps'], a['trig'], a['qty']) for a in fx.live_algos()]}、"
                  f"無停損最長 {fx.naked_max / 1000:.0f}s(停損不足 {fx.under_max / 1000:.0f}s)、last_ok={av.get('last_ok')} | {r}", flush=True)
            if "-v" in sys.argv:
                for t, m in rig.pushes:
                    if t >= T2 - MIN:
                        print("       ", F.hhmm(t), m.replace("\n", " | ")[:150])
            rig.done()
