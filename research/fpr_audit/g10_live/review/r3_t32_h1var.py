# -*- coding: utf-8 -*-
import sys, json
from datetime import date
import fxa as F, lib as L

D1 = date(2026, 12, 22)
T1, _ = F.T_of(D1)
HIST = F.make_hist(D1)
MIN = F.MIN
ORDER, ALGO = "/fapi/v1/order", "/fapi/v1/algoOrder"
PUBLIC = ("/fapi/v1/time", "/fapi/v1/exchangeInfo", "/fapi/v1/klines", "/fapi/v1/premiumIndex", "/fapi/v1/fundingRate", "/fapi/v1/ticker/price", "/fapi/v1/fundingInfo")


def Ex(code, msg="x", http=400):
    return (http, json.dumps({"code": code, "msg": msg}))


E2015 = Ex(-2015, "Invalid API-key, IP, or permissions for action, request ip: 203.0.113.7", 401)


def report(name, fx, rig, st, r, base=T1, extra=""):
    av = rig.avg()
    sells = [(round((t - base) / 1000), "x" if h else "ok") for t, pth, side, h in st["log"] if pth == ORDER and side == "SELL"]
    stops = [(round((t - base) / 1000), "x" if h else "ok") for t, pth, side, h in st["log"] if pth == ALGO]
    halts = [(F.hhmm(L.ev_ms(e))[6:], e.get("reason")) for e in rig.events("avg_halt")]
    said = [m.replace("\n", " ")[:46] for t, m in rig.pushes if "平倉單被拒" in m or "沒有停損單" in m][:2]
    flag = "!!" if fx.naked_max > 300_000 else "  "
    print(f"{flag} {name}: 無停損最長 {fx.naked_max / 1000:.0f}s(停損不足 {fx.under_max / 1000:.0f}s);停損單 {stops[:6]};平倉單 {sells[:8]}(共 {len(sells)} 張);停機 {halts};"
          f"結束:交易所 {fx.pos['LONG'][0]}/{fx.pos['SHORT'][0]}、掛單 {len(fx.live_algos())}、closing={bool(av.get('closing'))} {extra}| 推播 {said} | {r}", flush=True)


def run(name, mk_hook, end_min=45, tg=0.5, guards=None, path=None, setup=None, equity=1000.0):
    st = {"t0": None, "log": [], "n": 0}
    fx = F.FX(T1 - 16 * MIN, T1 + end_min * MIN, path or F.flat_path(45.0), HIST, equity=equity, hook=mk_hook(st))
    if setup:
        setup(fx)
    rig = F.Rig(fx, guards=guards or {}, targets={D1.isoformat(): tg}, mem=True)
    r = rig.run()
    report(name, fx, rig, st, r)
    rig.done()


def hook_from_kth_stop(k, N, signed=True, rej=E2015):
    def mk(st):
        def hook(fx, m, pth, p):
            if pth.startswith("/v8/finance") or pth in PUBLIC:
                return None
            wr = m == "POST" and pth in (ORDER, ALGO)
            if m == "POST" and pth == ALGO:
                st["n"] += 1
                if st["n"] == k and st["t0"] is None:
                    st["t0"] = fx.now
                    if k > 1:
                        pass
            hit = st["t0"] is not None and fx.now <= st["t0"] + N * 1000
            early = m == "POST" and pth == ALGO and st["t0"] is None and st["n"] < k
            if wr:
                st["log"].append((fx.now, pth, p.get("side"), bool(hit or early)))
            if early:
                return ("pre", rej)
            if hit and (signed or wr):
                return ("pre", rej)
        return hook
    return mk


which = sys.argv[1] if len(sys.argv) > 1 else "V1"
if which == "V1":
    for k in (1, 2, 3):
        for N in (10, 30, 70, 150, 600):
            run(f"V1 所有簽章端點 -2015,從第 {k} 張停損單起持續 {N} 秒", hook_from_kth_stop(k, N))
elif which == "V2":
    CODES = {"-2015": E2015, "-4400(清單以外)": Ex(-4400, "Futures Trading Quantitative Rules violated"), "-2019": Ex(-2019, "Margin is insufficient."),
             "-1102(參數)": Ex(-1102, "Mandatory parameter was not sent"), "429": Ex(-1003, "Too many requests.", 429), "-1008": Ex(-1008, "overloaded", 503),
             "逾時(沒送達)": TimeoutError("timed out"), "503 HTML": (503, "<html>x</html>")}
    for name, rej in CODES.items():
        for N in (20, 90, 300):
            run(f"V2 下單類端點回 {name} 持續 {N} 秒(從第 1 張停損單起)", hook_from_kth_stop(1, N, signed=False, rej=rej))
elif which == "V5":
    CODES = {"-2015": E2015, "-4045(停損單數量上限)": Ex(-4045, "Reach max stop order limit."), "逾時(沒送達)": TimeoutError("timed out"), "503 HTML": (503, "<html>x</html>"),
             "回空物件(結果不明)": "EMPTY"}
    for name, rej in CODES.items():
        def mk(st, rej=rej):
            def hook(fx, m, pth, p):
                if m == "POST" and pth in (ORDER, ALGO):
                    hit = pth == ALGO
                    st["log"].append((fx.now, pth, p.get("side"), hit))
                    if hit:
                        return ("ret", {}) if rej == "EMPTY" else ("pre", rej)
            return hook
        run(f"V5 新開的部位,停損單一直被 {name}(平倉單正常)", mk)
elif which in ("V3", "V4"):
    def lin(points):
        def f(t):
            if t <= points[0][0]:
                return points[0][1]
            for (a, pa), (b, pb) in zip(points, points[1:]):
                if a <= t < b:
                    return round(pa + (pb - pa) * (t - a) / (b - a), 4)
            return points[-1][1]
        return f
    if which == "V3":
        for ks in (False, True):
            st = {"t0": None, "log": [], "n": 0}

            def hook(fx, m, pth, p, st=st):
                if m == "POST" and pth in (ORDER, ALGO):
                    st["log"].append((fx.now, pth, p.get("side"), False))
            pts = [(T1 - 20 * MIN, 45.0), (T1 + 10 * MIN, 45.0), (T1 + 20 * MIN, 40.0), (T1 + 60 * MIN, 40.0), (T1 + 70 * MIN, 30.0 if ks else 40.0), (T1 + 2000 * MIN, 30.0 if ks else 40.0)]
            fx = F.FX(T1 - 16 * MIN, T1 + 30 * MIN, lin(pts), HIST, equity=26.0, hook=hook)
            fx.min_on_close = True
            g = {"daily_loss_limit_pct": 5.0, "bot_daily_loss_limit_pct": 0.0} if ks else {}
            rig = F.Rig(fx, guards=g, targets={D1.isoformat(): 0.15}, mem=True)
            r = rig.run()
            rig.guards["soxl_avg"] = False
            fx.end = T1 + 240 * MIN
            r = rig.run()
            sells = [round((t - T1) / 60000) for t, pth, side, h in st["log"] if pth == ORDER and side == "SELL"]
            ev = [(e["type"], F.hhmm(L.ev_ms(e))[6:]) for e in rig.events("kill_switch", "avg_halt", "avg_flat")]
            told = sum(1 for t, m in rig.pushes if "平倉單被拒" in m)
            print(f"   V3 小部位 -4164{'+ T + 66 分鐘左右帳戶斷路器跳(上限設 5%)' if ks else ''}: 關旗標後 210 分鐘送出的平倉單 {len(sells)} 張,時刻(T 後幾分鐘){sells[:26]};事件 {ev};"
                  f"「平倉單被拒」推播 {told} 次;停損還在 = {len(fx.live_algos())};部位 {fx.pos['LONG'][0]} | {r}", flush=True)
            rig.done()
    else:
        for word, g in (("帳戶斷路器 10% + 清倉", {}), ("對照:斷路器 50%", {"daily_loss_limit_pct": 50.0, "bot_daily_loss_limit_pct": 0.0})):
            st = {"t0": None, "log": [], "n": 0}

            def hook(fx, m, pth, p, st=st):
                if m == "POST" and pth in (ORDER, ALGO):
                    hit = pth == ALGO or (p.get("side") == "SELL" and fx.now < T1 + 5 * MIN)
                    st["log"].append((fx.now, pth, p.get("side"), hit))
                    if hit:
                        return ("pre", E2015)
            pts = [(T1 - 20 * MIN, 45.0), (T1 + 30_000, 45.0), (T1 + 90_000, 39.0), (T1 + 2000 * MIN, 39.0)]
            fx = F.FX(T1 - 16 * MIN, T1 + 30 * MIN, lin(pts), HIST, equity=1000.0, hook=hook)
            rig = F.Rig(fx, guards=g, targets={D1.isoformat(): 0.8}, mem=True)
            r = rig.run()
            ev = [(e["type"], e.get("reason"), F.hhmm(L.ev_ms(e))[6:]) for e in rig.events("kill_switch", "avg_halt", "avg_flat", "avg_ks_unconfirmed")]
            report(f"V4 停損掛不上 + 平倉單前 5 分鐘 -2015 + 急跌;{word}", fx, rig, st, r, extra=f"事件 {ev} 虧損 {1 - fx.equity() / 1000:.1%} ")
            rig.done()
