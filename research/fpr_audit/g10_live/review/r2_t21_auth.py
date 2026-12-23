# -*- coding: utf-8 -*-
import sys, json, socket, urllib.error, random
from datetime import date
import fxa as F, lib as L

D = [date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 24), date(2026, 12, 28), date(2026, 12, 29)]
TS = [F.T_of(d) for d in D]
T1 = TS[0][0]
HIST = F.make_hist(D[0])
MIN = F.MIN
PUBLIC = ("/fapi/v1/time", "/fapi/v1/exchangeInfo", "/fapi/v1/klines", "/fapi/v1/premiumIndex", "/fapi/v1/fundingRate", "/fapi/v1/ticker/price", "/fapi/v1/fundingInfo")
E2015 = (401, json.dumps({"code": -2015, "msg": "Invalid API-key, IP, or permissions for action, request ip: 203.0.113.7"}))


def run(name, a, b, which="signed", act=None, prob=1.0, end=None, tg=None, seed=1):
    rng = random.Random(seed)
    act = act or (lambda: ("pre", E2015))

    def hook(f, m, pth, p):
        if not a <= f.now <= b:
            return None
        yahoo = pth.startswith("/v8/finance")
        hit = (which == "signed" and not yahoo and pth not in PUBLIC) or (which == "yahoo" and yahoo) or (which == "public" and pth in PUBLIC) \
            or (which == "all" and True) or (which == "pos" and pth == "/fapi/v2/positionRisk") or (which == "binance" and not yahoo)
        if hit and rng.random() < prob:
            return act()
    end = end or (b + 150 * MIN)
    path, P = L.rw_path(T1 - 20 * MIN, (end - T1) // MIN + 30, 45.0, 0.0002, seed=3)
    fx = F.FX(T1 - 16 * MIN, end, path, HIST, equity=1000.0, hook=hook)
    tg = tg or {d.isoformat(): 0.5 for d in D}
    rig = F.Rig(fx, targets=tg, mem=True)
    r = rig.run()
    av = rig.avg()
    decs = [e["date"][5:] for e in rig.events("avg_decision")]
    halts = [(F.hhmm(L.ev_ms(e)), e.get("reason")) for e in rig.events("avg_halt")]
    flats = [(F.hhmm(L.ev_ms(e)), e.get("reason")) for e in rig.events("avg_flat")]
    fixes = [(F.hhmm(L.ev_ms(e)), e.get("gap"), e.get("how")) for e in rig.events("avg_position_fix")]
    stop_gone = fx.naked_max
    in_win = [(k, v) for k, v in fx.req_min.items() if a // MIN <= k <= b // MIN]
    rmax = max([v for k, v in in_win] or [0])
    wmax = max([fx.weights.get(k, 0) for k, v in in_win] or [0])
    ravg = sum(v for k, v in in_win) / max(1, len(in_win))
    pushes = {}
    for t, m in rig.pushes:
        if a <= t <= b + 10 * MIN:
            key = m.split(":")[0][:34]
            pushes[key] = pushes.get(key, 0) + 1
    flag = "!!" if (stop_gone > 300_000 or halts) else "  "
    print(f"{flag} {name}: 無停損最長 {stop_gone / 1000:.0f}s;決策日 {decs};停機 {halts};平倉 {flats};改帳 {fixes};結束:交易所 {fx.pos['LONG'][0]}、帳上 {av['book']['LONG']['qty']}、"
          f"掛單 {[(a_['trig'], a_['qty']) for a_ in fx.live_algos()]};故障期間每分鐘請求 最多 {rmax} / 平均 {ravg:.1f}、權重最多 {wmax};推播 {pushes} | {r}", flush=True)
    if "-v" in sys.argv:
        for t, m in rig.pushes:
            if t >= a - MIN:
                print("      ", F.hhmm(t), m.replace("\n", " | ")[:170])
    rig.done()


def part_a():
    h = T1 + 180 * MIN
    run("簽章端點 -2015 持續 10 分鐘", h, h + 10 * MIN)
    run("簽章端點 -2015 持續 3 小時", h, h + 180 * MIN)
    run("簽章端點 -2015 跨過第 2 天整個決策視窗(T − 30 分 ~ 收盤 + 125 分)", TS[1][0] - 30 * MIN, TS[1][1]["close_ms"] + 125 * MIN)
    run("簽章端點 -2015 在第 2 天 T − 5 分 ~ T + 20 分(視窗內恢復)", TS[1][0] - 5 * MIN, TS[1][0] + 20 * MIN)
    run("簽章端點 -2015 跨過 2 個交易日(第 2 天 T − 30 分 ~ 第 3 天收盤 + 125 分)", TS[1][0] - 30 * MIN, TS[2][1]["close_ms"] + 125 * MIN, end=TS[3][0] + 30 * MIN)


def part_b():
    h = T1 + 180 * MIN
    run("只有 positionRisk -2015 持續 3 小時(實盤紀錄的樣子)", h, h + 180 * MIN, which="pos")
    run("只有 positionRisk -2015 斷斷續續(30% 機率)3 小時", h, h + 180 * MIN, which="pos", prob=0.3)
    run("簽章端點 -2015 斷斷續續(50% 機率)跨過第 2 天決策", TS[1][0] - 30 * MIN, TS[1][0] + 60 * MIN, prob=0.5)
    run("只有 positionRisk -2015 跨過第 2 天整個決策視窗", TS[1][0] - 30 * MIN, TS[1][1]["close_ms"] + 125 * MIN, which="pos")
    run("DNS 失敗(全部連線)10 分鐘", h, h + 10 * MIN, which="all", act=lambda: ("pre", urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed"))))
    run("DNS 失敗(全部連線)跨過第 2 天 T − 10 分 ~ T + 10 分", TS[1][0] - 10 * MIN, TS[1][0] + 10 * MIN, which="all",
        act=lambda: ("pre", urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed"))))
    run("連線被重設(幣安全部端點,送出後)3 分鐘、剛好在第 2 天 T", TS[1][0] - 60_000, TS[1][0] + 2 * MIN, which="binance",
        act=lambda: ("post", ConnectionResetError(10054, "遠端主機已強制關閉一個現存的連線。")), tg={D[0].isoformat(): 0.5, D[1].isoformat(): -0.5, D[2].isoformat(): -0.5})
    run("連線被重設(幣安全部端點,送出前)3 分鐘、剛好在第 2 天 T", TS[1][0] - 60_000, TS[1][0] + 2 * MIN, which="binance",
        act=lambda: ("pre", ConnectionResetError(10054, "遠端主機已強制關閉一個現存的連線。")), tg={D[0].isoformat(): 0.5, D[1].isoformat(): -0.5, D[2].isoformat(): -0.5})


def part_c():
    h = T1 + 180 * MIN
    run("對照:只有 Yahoo 掛掉(逾時)3 小時(不含決策)", h, h + 180 * MIN, which="yahoo", act=lambda: ("pre", TimeoutError("timed out")))
    run("對照:只有 Yahoo 掛掉 跨過第 2 天決策視窗", TS[1][0] - 30 * MIN, TS[1][1]["close_ms"] + 125 * MIN, which="yahoo", act=lambda: ("pre", (403, "Forbidden")))
    run("對照:只有 Yahoo 掛掉 跨過 2 個交易日", TS[1][0] - 30 * MIN, TS[2][1]["close_ms"] + 125 * MIN, which="yahoo", act=lambda: ("pre", (429, "Too Many Requests")), end=TS[3][0] + 30 * MIN)
    run("對照:只有公開行情端點掛掉(逾時)3 小時", h, h + 180 * MIN, which="public", act=lambda: ("pre", TimeoutError("timed out")))
    run("對照:只有公開行情端點掛掉 跨過第 2 天決策視窗", TS[1][0] - 30 * MIN, TS[1][1]["close_ms"] + 125 * MIN, which="public", act=lambda: ("pre", (503, "<html>x</html>")))
    run("對照:只有公開行情端點掛掉 跨過 2 個交易日", TS[1][0] - 30 * MIN, TS[2][1]["close_ms"] + 125 * MIN, which="public", act=lambda: ("pre", TimeoutError("timed out")), end=TS[3][0] + 30 * MIN)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k in ("a", "b", "c"):
            {"a": part_a, "b": part_b, "c": part_c}[k]()


def part_d():
    tg = {D[0].isoformat(): 0.5, D[1].isoformat(): -0.5, D[2].isoformat(): -0.5}
    for prob in (0.2, 0.4, 0.6):
        res = []
        for seed in range(6):
            import random as _r
            rng = _r.Random(seed * 10 + int(prob * 10))
            a, b = TS[1][0] - 10 * MIN, TS[1][0] + 10 * MIN

            def hook(f, m, pth, p, rng=rng, a=a, b=b, prob=prob):
                if a <= f.now <= b and not pth.startswith("/v8/finance") and pth not in PUBLIC and rng.random() < prob:
                    return ("pre", E2015)
            end = TS[1][1]["close_ms"] + 125 * MIN
            fx = F.FX(T1 - 16 * MIN, end, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
            rig = F.Rig(fx, targets=tg, mem=True)
            r = rig.run()
            dn = [e for e in rig.events("avg_done") if e["date"] == D[1].isoformat()]
            d = dn[0] if dn else {}
            res.append((f"{fx.pos['LONG'][0]:g}/{fx.pos['SHORT'][0]:g}", (d.get("no_cut") or {}).get("LONG"), d.get("no_add"), (rig.avg().get("halt") or {}).get("reason"), round(fx.naked_max / 1000)))
            rig.done()
        bad = sum(1 for x in res if x[0] != "0/11.11" and not x[0].startswith("0/11"))
        print(f"{'!!' if bad else '  '} -2015 機率 {prob:.0%}(T ± 10 分鐘),當天目標反向:6 個種子的結果(多/空部位, no_cut, no_add, 停機, 無停損秒)= {res}", flush=True)


if __name__ == "__main__" and "d" in sys.argv[1:]:
    part_d()
