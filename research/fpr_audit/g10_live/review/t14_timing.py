# -*- coding: utf-8 -*-
import sys, json
from datetime import date, timedelta
import fxa as F, lib as L
MIN = F.MIN
D1, D2, D3, D4 = date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 24), date(2026, 12, 28)


def first_dec(rig):
    e = rig.events("avg_decision")
    return [(x["date"], F.hhmm(L.ev_ms(x)), "官方收盤" if x["sig"]["official"] else "永續推估", round(x["sig"]["close"], 2)) for x in e]


def late():
    T, S = F.T_of(D1)
    hist = F.make_hist(D1)
    for name, start in (("T + 10 秒才啟動", T + 10_000), ("收盤 + 1 分鐘", S["close_ms"] + 1 * MIN), ("收盤 + 5 分鐘", S["close_ms"] + 5 * MIN),
                        ("收盤 + 118 分鐘", S["close_ms"] + 118 * MIN), ("收盤 + 121 分鐘(視窗已過)", S["close_ms"] + 121 * MIN), ("T − 1 分鐘才啟動", T - 60_000)):
        path, P = L.rw_path(T - 30 * MIN, 400, 45.0, 0.0006, seed=2)
        fx = F.FX(start, max(start, S["close_ms"] + 121 * MIN) + 12 * MIN, path, hist, equity=1000.0)
        rig = F.Rig(fx, targets={D1.isoformat(): 0.5}, mem=True)
        r = rig.run()
        op = [(F.hhmm(t), k["quantity"]) for t, k in F.opens(fx)]
        print(f"[late {name}] 啟動 {F.hhmm(start)} → 決策 {first_dec(rig)} 開倉 {op} 停損 {[(a['trig'], a['qty']) for a in fx.live_algos()]} yahoo 抓 {len(fx.yf_reqs) // 3} 輪 "
              f"推播 {[m[-60:] for t, m in rig.pushes if '還不能決策' in m or '沒有完成決策' in m]} | {r}")
        rig.done()


def miss():
    T1, S1 = F.T_of(D1)
    hist = F.make_hist(D1)
    def hook(fx, m, pth, p):
        if pth.startswith("/v8/finance") and F.T_of(D2)[0] - 20 * MIN < fx.now < F.T_of(D3)[1]["close_ms"] + 125 * MIN:
            return ("pre", (429, "Too Many Requests"))
    fx = F.FX(T1 - 16 * MIN, F.T_of(D4)[0] + 10 * MIN, F.flat_path(45.0), hist, equity=1000.0, hook=hook)
    rig = F.Rig(fx, targets={d.isoformat(): 0.5 for d in (D1, D2, D3, D4)}, mem=True)
    r = rig.run()
    print(f"[miss a:Yahoo 兩天抓不到] {r} 決策 {first_dec(rig)} 平倉 {[(F.hhmm(t), k['quantity']) for t, k in F.closes(fx)]} halt={rig.avg().get('halt')} 最後部位 {fx.pos['LONG'][0]} yahoo 請求 {len(fx.yf_reqs)} 次")
    print("     推播:", [F.hhmm(t) + " " + m.replace("\n", " | ")[:100] for t, m in rig.pushes if "沒有完成" in m or "過時" in m or "已全部平倉" in m or "還不能決策" in m])
    rig.done()
    for name, restart in (("12-28 10:00 重啟", F.T_of(D4)[1]["open_ms"] + 30 * MIN), ("12-28 T − 10 分鐘重啟(今天的視窗已開)", F.T_of(D4)[0] - 10 * MIN), ("12-24 10:00 重啟(只錯過 1 天)", F.T_of(D3)[1]["open_ms"] + 30 * MIN)):
        fx = F.FX(T1 - 16 * MIN, T1 + 10 * MIN, F.flat_path(45.0), hist, equity=1000.0)
        rig = F.Rig(fx, targets={d.isoformat(): 0.5 for d in (D1, D2, D3, D4)}, mem=True)
        r = rig.run()
        fx.end = F.T_of(D4)[0] + 10 * MIN
        fx.advance(restart - fx.now)
        r = rig.run()
        print(f"[miss b:{name}] {r} 決策 {first_dec(rig)} 平倉 {[(F.hhmm(t), k['quantity']) for t, k in F.closes(fx)]} 最後部位 {fx.pos['LONG'][0]} 停損 {[(a['trig'], a['qty']) for a in fx.live_algos()]}")
        print("     推播:", [F.hhmm(t) + " " + m.replace("\n", " | ")[:90] for t, m in rig.pushes if "沒有完成" in m or "過時" in m or "已全部平倉" in m])
        rig.done()


def dst():
    for days in ((date(2027, 3, 11), date(2027, 3, 12), date(2027, 3, 15), date(2027, 3, 16)), (date(2027, 11, 4), date(2027, 11, 5), date(2027, 11, 8), date(2027, 11, 9)),
                 (date(2026, 12, 23), date(2026, 12, 24), date(2026, 12, 28)), (date(2027, 11, 24), date(2027, 11, 26), date(2027, 11, 29))):
        hist = F.make_hist(days[0])
        T0, _ = F.T_of(days[0]); T9, _ = F.T_of(days[-1])
        path, P = L.rw_path(T0 - 30 * MIN, (T9 - T0) // MIN + 80, 45.0, 0.0003, seed=4)
        fx = F.FX(T0 - 16 * MIN, T9 + 10 * MIN, path, hist, equity=1000.0)
        tg = {d.isoformat(): w for d, w in zip(days, (0.3, 0.6, 0.2, -0.3))}
        rig = F.Rig(fx, targets=tg, mem=True)
        r = rig.run()
        decs = rig.events("avg_decision")
        out = []
        for e in decs:
            T, S = F.T_of(date.fromisoformat(e["date"]))
            import datetime as _dt
            utc = _dt.datetime.fromtimestamp(L.ev_ms(e) / 1000, _dt.timezone.utc).strftime("%H:%M:%S")
            out.append((e["date"], "紐約 " + F.hhmm(L.ev_ms(e))[6:], "UTC " + utc, f"距 T {L.ev_ms(e) - T} ms"))
        b2, info = L.exposure(rig, fx)
        print(f"[dst {days[0]} ~ {days[-1]}] {r} 決策 {out} 違規 {b2 or '無'}")
        rig.done()


def closure():
    T1, S1 = F.T_of(D1)
    hist = F.make_hist(D1)

    def edit(o):
        r = o["chart"]["result"][0]
        ts = r["timestamp"]
        keep = [i for i, t in enumerate(ts) if F.A.ny_date(t * 1000).isoformat() != D2.isoformat()]
        r["timestamp"] = [ts[i] for i in keep]
        q = r["indicators"]["quote"][0]
        for k in list(q):
            q[k] = [q[k][i] for i in keep]
        return o

    def hook(fx, m, pth, p):
        if pth.startswith("/v8/finance") and (pth.endswith("SOXX") or pth.endswith("SOXL")):
            return ("edit", edit)
    fx = F.FX(T1 - 16 * MIN, F.T_of(D2)[1]["close_ms"] + 125 * MIN, F.flat_path(45.0), hist, equity=1000.0, hook=hook)
    rig = F.Rig(fx, targets={D1.isoformat(): 0.5, D2.isoformat(): -0.5}, mem=True)
    r = rig.run()
    print(f"[closure] {r} 決策 {first_dec(rig)} 最後部位 {fx.pos} 停損 {[(a['trig'], a['qty']) for a in fx.live_algos()]}")
    print("     推播:", [F.hhmm(t) + " " + m.replace("\n", " | ")[:110] for t, m in rig.pushes if "還不能" in m or "沒有完成" in m])
    rig.done()


def y2028():
    d1 = date(2027, 12, 30)
    hist = F.make_hist(d1)
    T1, S1 = F.T_of(d1)
    end = F.B._utc_ms(date(2028, 1, 6)) + 22 * 3600_000
    fx = F.FX(T1 - 16 * MIN, end, F.flat_path(45.0), hist, equity=1000.0)
    rig = F.Rig(fx, targets=lambda iso: 0.5, mem=True)
    r = rig.run()
    print(f"[y2028] {r} 決策 {first_dec(rig)} 最後部位 {fx.pos['LONG'][0]} 停損 {[(a['trig'], a['qty']) for a in fx.live_algos()]}")
    print("     推播:", [F.hhmm(t) + " " + m.replace("\n", " | ")[:110] for t, m in rig.pushes if "假日表" in m or "沒有完成" in m or "過時" in m][:8])
    print(getattr(rig, "tb", ""))
    rig.done()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        {"late": late, "miss": miss, "dst": dst, "closure": closure, "y2028": y2028}[k]()
