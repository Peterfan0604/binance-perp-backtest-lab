# -*- coding: utf-8 -*-
import sys, json
from datetime import date, timedelta
import numpy as np
import fxa as F, lib as L

D1, D2, D3 = date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 24)
T1, S1 = F.T_of(D1)
T2, S2 = F.T_of(D2)
T3, S3 = F.T_of(D3)
HIST = F.make_hist(D1)


def path_pts(start, pts, px0=45.0):
    def f(t):
        if t <= pts[0][0]:
            return pts[0][1]
        for (a, pa), (b, pb) in zip(pts, pts[1:]):
            if a <= t < b:
                return round(pa + (pb - pa) * (t - a) / (b - a), 4)
        return pts[-1][1]
    return f


def report(name, rig, fx, r, extra=""):
    av = rig.avg()
    halt = av.get("halt") or {}
    print(f"[{name}] end={r} pos={fx.pos['LONG'][0]}/{fx.pos['SHORT'][0]} live_algos={[(a['ps'], a['trig'], a['qty']) for a in fx.live_algos()]} halt={halt.get('code')}({halt.get('reason')}) "
          f"last_ok={av.get('last_ok')} naked={fx.naked_max / 1000:.0f}s under={fx.under_max / 1000:.0f}s {extra}", flush=True)


def case_risk():
    for risk, scale, tgt in ((2.0, None, 0.3), (0.5, None, 0.6), (2.0, 0.5, 0.4), (1.0, None, -0.4), (2.0, None, -0.35), (2.5, None, 0.3), (0.0, None, 0.3)):
        fx = F.FX(T1 - 16 * F.MIN, T1 + 5 * F.MIN, F.flat_path(45.0), HIST, equity=1000.0, limit=0.1 * risk * (scale or 1))
        rig = F.Rig(fx, guards={"soxl_avg_risk": risk}, targets={D1.isoformat(): tgt}, mem=True)
        if scale:
            rig.accounts = [{"key": "k", "secret": "s", "tag": "main", "risk_scale": scale}]
        r = rig.run()
        eff = risk * (scale or 1)
        ps = "LONG" if tgt > 0 else "SHORT"
        q = fx.pos[ps][0]
        w_act = q * 45.0 / 1000.0
        exp = 0.0 if not w_act else 45.0 * (1 - 0.1 * eff / w_act) if tgt > 0 else 45.0 * (1 + 0.1 * eff / w_act)
        st = [(a["ps"], a["side"], a["trig"], a["qty"]) for a in fx.live_algos()]
        ok = len(st) == 1 and abs(st[0][2] - round(exp, 2)) <= 0.011 and st[0][3] == q and abs(w_act - eff * abs(tgt)) < 0.001 if 0 < eff <= 2 else (q == 0 and not st)
        print(f"{'  ' if ok else '!!'} risk={risk} scale={scale} target={tgt:+.2f} → 部位 {ps} {q}(占權益 {w_act:.3f},應 {eff * abs(tgt):.3f})停損 {st} 應 {exp:.2f} | {r} | 推播:{[m[:60] for t, m in rig.pushes if '還不能決策' in m]}")
        rig.done()


def case_trigger():
    start = T1 - 16 * F.MIN
    pts = [(start, 45.0), (T1 + 180 * F.MIN, 45.0), (T1 + 200 * F.MIN, 38.0), (T1 + 400 * F.MIN, 38.0), (T3 + 60 * F.MIN, 38.5)]
    fx = F.FX(start, T2 + 30 * F.MIN, path_pts(start, pts), HIST, equity=1000.0)
    TG = {D1.isoformat(): 0.8, D2.isoformat(): 0.8, D3.isoformat(): 0.5}
    rig = F.Rig(fx, targets=TG, mem=True)
    r = rig.run()
    code = (rig.avg().get("halt") or {}).get("code")
    n_open1 = len(F.opens(fx))
    report("trigger 1:停損成交", rig, fx, r, f"opens={n_open1} 停機推播={[m[:70] for t, m in rig.pushes if '停機' in m][:2]}")
    loss = 1 - fx.equity() / 1000.0
    print(f"    虧損 {loss:.1%} 權益(上限 10%);第 2 天 T 之後的開倉單 = {len([1 for t, k in F.opens(fx) if t >= T2])}(應 0)")
    fx.end = T2 + 90 * F.MIN
    rig.guards["soxl_avg_resume"] = "2026-12-99"
    r = rig.run()
    report("trigger 2:錯的代號重啟", rig, fx, r, f"opens={len(F.opens(fx))}(應 {n_open1})")
    fx.end = T3 + 30 * F.MIN
    rig.guards["soxl_avg_resume"] = code
    r = rig.run()
    report("trigger 3:對的代號重啟", rig, fx, r, f"opens={[(F.hhmm(t), k['quantity']) for t, k in F.opens(fx)]} 恢復推播={[(F.hhmm(t), m[:50]) for t, m in rig.pushes if '已恢復' in m]}")
    print("    恢復之後的推播:", [(F.hhmm(t), m.replace(chr(10), ' | ')[:110]) for t, m in rig.pushes if t > T2 + 85 * F.MIN][:6])
    print("    恢復之後的事件:", [(e["type"], e.get("why") or e.get("date")) for e in rig.events("avg_wait", "avg_decision", "avg_resume", "avg_missed", "bot_kill_switch", "kill_switch")][-6:])
    rig.done()


def case_soft():
    start = T1 - 16 * F.MIN
    t_x = T1 + 60 * F.MIN
    pts = [(start, 45.0), (t_x, 45.0), (t_x + 2 * F.MIN, 39.0), (T1 + 400 * F.MIN, 39.0)]
    for name, g in (("帳戶斷路器 10% + 清倉(這個帳戶的設定)", {}), ("帳戶斷路器關掉清倉(只看模組自己的軟體備援)", {"kill_switch_flatten": False}),
                    ("帳戶斷路器 50%(只看模組自己的軟體備援)", {"daily_loss_limit_pct": 50.0, "bot_daily_loss_limit_pct": 0.0})):
        fx = F.FX(start, T1 + 120 * F.MIN, path_pts(start, pts), HIST, equity=1000.0)
        fx.no_trigger = True
        rig = F.Rig(fx, guards=g, targets={D1.isoformat(): 0.8}, mem=True)
        r = rig.run()
        cl = [(F.hhmm(t), k["quantity"]) for t, k in F.closes(fx)]
        tt = t_x
        while fx.path(tt) > 39.375:
            tt += 1000
        why = [(e["type"], e.get("reason")) for e in rig.events("avg_flat", "avg_halt", "avg_soft_stop", "kill_switch")]
        report("soft:停損單不觸發;" + name, rig, fx, r, f"越過 {F.hhmm(tt)} 平倉單 {cl}(差 {(F.closes(fx)[0][0] - tt) / 1000 if cl else None} 秒)事件 {why} 虧損 {1 - fx.equity() / 1000:.1%}")
        rig.done()


def case_2021():
    start = T1 - 16 * F.MIN

    def hook(fx, m, pth, p):
        if m == "POST" and pth == "/fapi/v1/algoOrder":
            return ("pre", (400, json.dumps({"code": -2021, "msg": "Order would immediately trigger."})))
    fx = F.FX(start, T1 + 20 * F.MIN, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
    rig = F.Rig(fx, targets={D1.isoformat(): 0.8}, mem=True)
    r = rig.run()
    report("-2021", rig, fx, r, f"closes={[(F.hhmm(t), k['quantity']) for t, k in F.closes(fx)]}")
    rig.done()


def case_cap():
    start = T1 - 16 * F.MIN
    for name, tgt, cap, up in (("a 清單內 -4016(空 5%,停損 3 倍)", -0.05, (1.5, -4016), None), ("b 清單外 -4999(空 30%,停損 1.33 倍)", -0.30, (1.2, -4999), None),
                               ("c 清單外 -4999(空 5%,停損 3 倍)", -0.05, (1.5, -4999), None), ("d 清單內 -4184(空 12%,停損 1.83 倍)+ 之後漲過停損價", -0.12, (1.5, -4184), 83.0),
                               ("e 清單外 -4999(空 8%,停損 2.25 倍)+ 之後漲過停損價", -0.08, (1.5, -4999), 102.0)):
        pts = [(start, 45.0), (T1 + 30 * F.MIN, 45.0), (T1 + 40 * F.MIN, up or 45.0), (T1 + 400 * F.MIN, up or 45.0)]
        fx = F.FX(start, T1 + 60 * F.MIN, path_pts(start, pts), HIST, equity=1000.0)
        fx.stop_cap = cap
        rig = F.Rig(fx, targets={D1.isoformat(): tgt}, mem=True)
        r = rig.run()
        av = rig.avg()
        sp = (av.get("stop") or {}).get("SHORT") or {}
        report("cap " + name, rig, fx, r, f"spec={sp.get('px')}/{sp.get('none')} stops_sent={len([1 for t, m, p, k in fx.writes if p.endswith('algoOrder') and m == 'POST'])} "
               f"closes={[(F.hhmm(t), k['quantity']) for t, k in F.closes(fx)]} eq={fx.equity():.1f}")
        rig.done()


def case_band():
    start = T1 - 16 * F.MIN
    t_x = T1 + 60 * F.MIN
    for fill, lag in ((0.3, 30_000), (0.0, 45_000), (0.5, 120_000)):
        pts = [(start, 45.0), (t_x, 45.0), (t_x + F.MIN, 41.4), (t_x + 2 * F.MIN, 38.0), (t_x + 3 * F.MIN, 36.0), (t_x + 10 * F.MIN, 35.0), (T1 + 400 * F.MIN, 35.0)]
        fx = F.FX(start, T3 + 20 * F.MIN, path_pts(start, pts), HIST, equity=1000.0)
        fx.mark_lag, fx.band_fill = lag, fill
        rig = F.Rig(fx, targets={D1.isoformat(): 0.8, D2.isoformat(): 0.8, D3.isoformat(): 0.8}, mem=True)
        r = rig.run()
        tt = t_x
        while fx.path(tt) > 39.375:
            tt += 1000
        flat_t = next((x[0] for x in fx.series if x[0] > tt and x[1] == 0), None)
        sells = [(F.hhmm(o["time"]), o["origQty"], o["executedQty"], o["status"]) for o in fx.orders.values() if o["side"] == "SELL"]
        ev = [(e["type"], e.get("reason"), e.get("ts", "")[11:19]) for e in rig.events("avg_flat", "avg_halt", "kill_switch", "avg_soft_stop", "bot_kill_switch")]
        report(f"band fill={fill} mark_lag={lag // 1000}s", rig, fx, r, f"越過 {F.hhmm(tt)} → 平完 {F.hhmm(flat_t) if flat_t else None}({(flat_t - tt) / 1000 if flat_t else None} 秒)虧損 {1 - fx.equity() / 1000:.1%} 事件 {ev}\n    賣單 {len(sells)} 張,前 4 張 {sells[:4]}")
        nxt = [(F.hhmm(t), k["quantity"]) for t, k in F.opens(fx) if t > tt]
        print(f"    之後的開倉單 {nxt}")
        rig.done()


def case_swap():
    start = T1 - 16 * F.MIN
    drift = path_pts(start, [(start, 45.0), (T1 + 60 * F.MIN, 45.0), (T1 + 600 * F.MIN, 46.0), (T2 + 600 * F.MIN, 46.0)])
    fx = F.FX(start, T2 + 20 * F.MIN, drift, HIST, equity=1000.0)
    rig = F.Rig(fx, targets={D1.isoformat(): 0.5, D2.isoformat(): 0.52}, mem=True)
    r = rig.run()
    seq = [(F.hhmm(t), m, k.get("triggerPrice") or k.get("algoId")) for t, m, p, k in fx.writes if p.endswith("algoOrder")]
    ok = []
    for t, m, p, k in fx.writes:
        if m == "DELETE":
            others = [a for a in fx.algos.values() if a["id"] != int(k["algoId"]) and a["t"] <= t and a["ps"] == fx.algos[int(k["algoId"])]["ps"]]
            ok.append(bool(others))
    report("swap 正常(第 2 天價格 46)", rig, fx, r, f"順序 {seq};撤舊單時新單已掛上 = {ok};under_max = {fx.under_max} ms")
    rig.done()
    n = [0]

    def hook(fx, m, pth, p):
        if fx.now >= T2 and m == "POST" and pth == "/fapi/v1/algoOrder":
            n[0] += 1
            return ("pre", (400, json.dumps({"code": -4045, "msg": "Reach max stop order limit."})))
    fx = F.FX(start, T2 + 20 * F.MIN, drift, HIST, equity=1000.0, hook=hook)
    rig = F.Rig(fx, targets={D1.isoformat(): 0.5, D2.isoformat(): 0.52}, mem=True)
    r = rig.run()
    report("swap 新停損掛不上(-4045)", rig, fx, r, f"嘗試 {n[0]} 次 closes={[(F.hhmm(t), k['quantity']) for t, k in F.closes(fx)]} cancels={[(F.hhmm(t)) for t, k in F.cancels(fx)]}")
    rig.done()


CASES = {"risk": case_risk, "trigger": case_trigger, "soft": case_soft, "2021": case_2021, "cap": case_cap, "band": case_band, "swap": case_swap}
if __name__ == "__main__":
    for k in (CASES if sys.argv[1] == "all" else sys.argv[1:]):
        CASES[k]()
