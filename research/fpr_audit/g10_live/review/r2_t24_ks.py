# -*- coding: utf-8 -*-
import sys, json
from datetime import date
import fxa as F, lib as L
import t03_single as M

D = [date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 24), date(2026, 12, 28)]
TS = [F.T_of(d) for d in D]
T1 = TS[0][0]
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


def show(name, fx, rig, r, t_from=None):
    av = rig.avg()
    ev = [(e["type"].replace("avg_", ""), e.get("reason") or e.get("code") or "", F.hhmm(L.ev_ms(e))[6:]) for e in rig.events("kill_switch", "avg_flat", "avg_halt", "avg_soft_stop", "avg_resume")]
    late = [(F.hhmm(t), k["side"], k["quantity"]) for t, k in F.opens(fx) if t_from and t > t_from]
    print(f"[{name}] end={r} 交易所 {fx.pos['LONG'][0]}/{fx.pos['SHORT'][0]} 掛單 {len(fx.live_algos())} halt={(av.get('halt') or {}).get('code')}({(av.get('halt') or {}).get('reason')}) last_ok={av.get('last_ok')} "
          f"權益 {fx.equity():.1f} 事件 {ev} 之後的開倉單 {late} 無停損最長 {fx.naked_max / 1000:.0f}s", flush=True)


def real():
    utc0 = F.B._utc_ms(D[1])
    p = lin([(T1 - 20 * MIN, 45.0), (T1 + 30 * MIN, 45.0), (utc0 - 10 * MIN, 47.0), (utc0 + 60 * MIN, 47.0), (utc0 + 180 * MIN, 40.6), (TS[3][0], 41.0)])
    fx = F.FX(T1 - 16 * MIN, TS[2][0] + 20 * MIN, p, HIST, equity=1000.0)
    rig = F.Rig(fx, targets={d.isoformat(): 0.8 for d in D}, mem=True)
    r = rig.run()
    show("多 80%,斷路器先到", fx, rig, r, utc0 + 180 * MIN)
    code = (rig.avg().get("halt") or {}).get("code")
    rig.guards["soxl_avg_resume"] = code
    fx.end = TS[3][0] + 20 * MIN
    r = rig.run()
    show("  → 填恢復代號後重啟", fx, rig, r, TS[2][0] + 20 * MIN)
    rig.done()
    p = lin([(T1 - 20 * MIN, 45.0), (utc0 + 60 * MIN, 45.0), (utc0 + 180 * MIN, 50.4), (TS[3][0], 50.0)])
    fx = F.FX(T1 - 16 * MIN, TS[2][0] + 20 * MIN, p, HIST, equity=1000.0)
    rig = F.Rig(fx, targets={d.isoformat(): -0.8 for d in D}, mem=True)
    r = rig.run()
    show("空 80%,急漲", fx, rig, r, utc0 + 180 * MIN)
    rig.done()
    p = lin([(T1 - 20 * MIN, 45.0), (T1 + 30 * MIN, 45.0), (utc0 - 10 * MIN, 47.0), (utc0 + 60 * MIN, 47.0), (utc0 + 180 * MIN, 40.6), (TS[3][0], 41.0)])
    fx = F.FX(T1 - 16 * MIN, TS[1][0] + 20 * MIN, p, HIST, equity=1000.0)
    rig = F.Rig(fx, guards={"kill_switch_flatten": False}, targets={D[0].isoformat(): 0.8, D[1].isoformat(): 1.2}, mem=True)
    r = rig.run()
    dn = rig.events("avg_done")[-1]
    show("kill_switch_flatten 關", fx, rig, r, utc0)
    print("    第 2 天 no_add =", dn.get("no_add"))
    rig.done()
    def hook(f, m, pth, p_):
        if m == "POST" and pth == "/fapi/v1/order" and f.now > T1 + 60 * MIN:
            return ("pre", (503, json.dumps({"code": -1008, "msg": "overloaded"})))
    p = lin([(T1 - 20 * MIN, 45.0), (T1 + 70 * MIN, 45.0), (T1 + 80 * MIN, 39.6), (TS[3][0], 39.6)])
    fx = F.FX(T1 - 16 * MIN, T1 + 60 * MIN, p, HIST, equity=1000.0, hook=hook)
    rig = F.Rig(fx, targets={D[0].isoformat(): 0.8}, mem=True)
    r = rig.run()
    rig.guards["soxl_avg"] = False
    fx.end = T1 + 100 * MIN
    r = rig.run()
    fx.hook = None
    fx.end = T1 + 120 * MIN
    r = rig.run()
    show("關旗標平倉中(平倉單一直 -1008)斷路器才跳", fx, rig, r)
    rig.done()
    fx = F.FX(T1 - 16 * MIN, TS[1][0] + 20 * MIN, F.flat_path(45.0), HIST, equity=1000.0)
    done = []

    def hook5(f, m, pth, p_):
        if f.now > T1 - 5 * MIN and not done:
            done.append(1)
            f.cash -= 150.0
    fx.hook = hook5
    rig = F.Rig(fx, targets={D[0].isoformat(): 0.5, D[1].isoformat(): 0.5}, mem=True)
    r = rig.run()
    show("空手時斷路器跳(出金 15%)", fx, rig, r, T1 - 10 * MIN)
    print("    決策:", [(e["date"], e.get("no_add")) for e in rig.events("avg_done")])
    rig.done()


def fake():
    for kind in ("empty_dict", "nulls", "scramble", "zeros", "half", "double", "empty_list", "html"):
        for dur_name, n_bad in (("只壞 1 次", 1), ("壞 3 分鐘", None)):
            cnt = [0]
            t0 = T1 + 120 * MIN

            def hook(f, m, pth, p, kind=kind, n_bad=n_bad, cnt=cnt, t0=t0):
                if pth == "/fapi/v2/account" and f.now >= t0 and (cnt[0] < n_bad if n_bad else f.now <= t0 + 3 * MIN):
                    cnt[0] += 1
                    return M.KINDS[kind]()
            fx = F.FX(T1 - 16 * MIN, TS[1][0] + 20 * MIN, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
            rig = F.Rig(fx, targets={D[0].isoformat(): 0.5, D[1].isoformat(): 0.5}, mem=True)
            r = rig.run()
            av = rig.avg()
            ks = [e.get("day_pnl_pct") for e in rig.events("kill_switch")]
            print(f"{'!!' if av.get('halt') else '  '} 帳戶端點 {kind:10s} {dur_name}: 斷路器事件 {ks} → halt={(av.get('halt') or {}).get('reason')} 交易所部位 {fx.pos['LONG'][0]} 掛單 {len(fx.live_algos())} "
                  f"第 2 天決策 {[e['date'] for e in rig.events('avg_decision')][1:]} 推播 {[m[:46] for t, m in rig.pushes if 'kill-switch' in m or '停機:' in m][:2]}", flush=True)
            rig.done()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        {"real": real, "fake": fake}[k]()
