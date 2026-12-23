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


REJ = {"-2015": Ex(-2015, "Invalid API-key, IP, or permissions for action, request ip: 203.0.113.7", 401),
       "-4400(清單以外)": Ex(-4400, "Futures Trading Quantitative Rules violated, only reduceOnly order is allowed, please try again later."),
       "-1008(暫時性,對照)": Ex(-1008, "Server is currently overloaded with other requests. Please try again in a few minutes.", 503)}


def run(name, mk_hook, end_min=45, tg=0.5, guards=None, path=None, setup=None, cross=None):
    st = {"t0": None, "log": [], "n": 0}
    fx = F.FX(T1 - 16 * MIN, T1 + end_min * MIN, path or F.flat_path(45.0), HIST, equity=1000.0, hook=mk_hook(st))
    if setup:
        setup(fx)
    rig = F.Rig(fx, guards=guards or {}, targets={D1.isoformat(): tg}, mem=True)
    r = rig.run()
    av = rig.avg()
    sells = [(t, hit) for t, pth, side, hit in st["log"] if pth == ORDER and side == "SELL"]
    stops = [(t, hit) for t, pth, side, hit in st["log"] if pth == ALGO]
    rej = [t for t, hit in sells if hit]
    nxt = [t for t, hit in sells if rej and t > rej[-1]]
    gap = (nxt[0] - rej[-1]) / 1000 if rej and nxt else None
    base = cross if cross is not None else T1
    halts = [(F.hhmm(L.ev_ms(e))[6:], e.get("reason")) for e in rig.events("avg_halt")]
    flag = "!!" if fx.naked_max > 300_000 or (gap is not None and gap > 120) else "  "
    print(f"{flag} {name}: 無停損最長 {fx.naked_max / 1000:.0f}s;停損單 {[(round((t - base) / 1000), 'x' if h else 'ok') for t, h in stops][:6]};"
          f"平倉單 {[(round((t - base) / 1000), 'x' if h else 'ok') for t, h in sells][:8]}(秒,相對於{'越過停損價' if cross else ' T'});"
          f"最後一張被拒的平倉單 → 下一張 {gap} 秒;停機 {halts};結束:交易所 {fx.pos['LONG'][0]}/{fx.pos['SHORT'][0]}、掛單 {len(fx.live_algos())}、closing={bool(av.get('closing'))} | {r}", flush=True)
    if "-v" in sys.argv:
        for t, m in rig.pushes:
            print("      ", F.hhmm(t), m.replace("\n", " | ")[:170])
    rig.done()


def hook_A(N, rej):
    def mk(st):
        def hook(fx, m, pth, p):
            if m != "POST" or pth not in (ORDER, ALGO):
                return None
            if pth == ALGO and st["t0"] is None:
                st["t0"] = fx.now
            hit = st["t0"] is not None and fx.now <= st["t0"] + N * 1000
            st["log"].append((fx.now, pth, p.get("side"), hit))
            return ("pre", rej) if hit else None
        return hook
    return mk


def hook_B(N, rej):
    def mk(st):
        def hook(fx, m, pth, p):
            if pth.startswith("/v8/finance") or pth in PUBLIC:
                return None
            if m == "POST" and pth == ALGO and st["t0"] is None:
                st["t0"] = fx.now
            hit = st["t0"] is not None and fx.now <= st["t0"] + N * 1000
            if m == "POST" and pth in (ORDER, ALGO):
                st["log"].append((fx.now, pth, p.get("side"), hit))
            return ("pre", rej) if hit else None
        return hook
    return mk


def hook_C(rej, n_rej=1, algo_err=True):
    def mk(st):
        def hook(fx, m, pth, p):
            if m != "POST" or pth not in (ORDER, ALGO):
                return None
            if pth == ALGO:
                st["log"].append((fx.now, pth, p.get("side"), algo_err))
                return ("pre", Ex(-2021, "Order would immediately trigger.")) if algo_err else None
            hit = p.get("side") == "SELL" and st["n"] < n_rej
            st["n"] += p.get("side") == "SELL"
            st["log"].append((fx.now, pth, p.get("side"), hit))
            return ("pre", rej) if hit else None
        return hook
    return mk


which = sys.argv[1] if len(sys.argv) > 1 else "A"
if which == "A":
    for k, rej in REJ.items():
        for N in (20, 40, 120):
            run(f"A 下單類端點回 {k} 持續 {N} 秒(從第一張停損單起)", hook_A(N, rej))
elif which == "B":
    for N in (10, 20, 40, 120, 300):
        run(f"B 所有簽章端點 -2015 持續 {N} 秒(從第一張停損單起)", hook_B(N, REJ["-2015"]))
elif which == "B0":
    def hook_B0(N):
        def mk(st):
            def hook(fx, m, pth, p):
                if pth.startswith("/v8/finance") or pth in PUBLIC:
                    return None
                hit = st["t0"] is not None and fx.now <= st["t0"] + N * 1000
                if m == "POST" and pth == ORDER and st["t0"] is None and p.get("side") == "BUY":
                    st["t0"] = fx.now
                    st["log"].append((fx.now, pth, p.get("side"), False))
                    return None
                if m == "POST" and pth in (ORDER, ALGO):
                    st["log"].append((fx.now, pth, p.get("side"), hit))
                return ("pre", REJ["-2015"]) if hit else None
            return hook
        return mk
    for N in (20, 60, 300):
        run(f"B0 對照:所有簽章端點 -2015 持續 {N} 秒(從開倉單送達起,成交還沒查到)", hook_B0(N))
elif which == "R":
    import random
    p, a, n = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    bad, halts, flat, worst = 0, 0, 0, 0
    for seed in range(a, a + n):
        rng = random.Random(seed)

        def hook(fx, m, pth, q, rng=rng):
            if pth.startswith("/v8/finance") or pth in PUBLIC or not T1 - MIN <= fx.now <= T1 + 5 * MIN:
                return None
            return ("pre", REJ["-2015"]) if rng.random() < p else None
        fx = F.FX(T1 - 16 * MIN, T1 + 45 * MIN, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
        rig = F.Rig(fx, targets={D1.isoformat(): 0.5}, mem=True)
        r = rig.run()
        h = [e.get("reason") for e in rig.events("avg_halt")]
        bad += fx.naked_max > 300_000
        halts += bool(h)
        flat += fx.pos["LONG"][0] == 0
        worst = max(worst, fx.naked_max)
        if fx.naked_max > 300_000:
            print(f"!! 種子 {seed}: 無停損最長 {fx.naked_max / 1000:.0f}s 停機 {h} 結束部位 {fx.pos['LONG'][0]} | {r}", flush=True)
        rig.done()
    print(f"每個簽章請求 {p:.0%} 機率 -2015(T − 1 分 ~ T + 5 分),種子 {a} ~ {a + n - 1}:沒有停損超過 300 秒 {bad} / {n};停機 {halts};結束時空手 {flat};最長 {worst / 1000:.0f}s", flush=True)
elif which == "P":
    start, t_x = T1 - 16 * MIN, T1 + 60 * MIN
    pts = [(start, 45.0), (t_x, 45.0), (t_x + MIN, 41.4), (t_x + 2 * MIN, 38.0), (t_x + 3 * MIN, 36.0), (t_x + 10 * MIN, 35.0), (T1 + 400 * MIN, 35.0)]

    def path(t, pts=pts):
        if t <= pts[0][0]:
            return pts[0][1]
        for (a, pa), (b, pb) in zip(pts, pts[1:]):
            if a <= t < b:
                return round(pa + (pb - pa) * (t - a) / (b - a), 4)
        return pts[-1][1]
    tt = t_x
    while path(tt) > 39.375:
        tt += 1000

    def setup(fx):
        fx.mark_lag, fx.band_fill = 30_000, 0.3
    for k, rej in list(REJ.items()) + [("(沒有被拒,對照)", None)]:
        st = {"t0": None, "log": [], "n": 0}
        fx = F.FX(start, T1 + 100 * MIN, path, HIST, equity=1000.0, hook=hook_C(rej, n_rej=1 if rej else 0, algo_err=False)(st))
        setup(fx)
        rig = F.Rig(fx, targets={D1.isoformat(): 0.8}, mem=True)
        r = rig.run()
        flat_t = next((x[0] for x in fx.series if x[0] > tt and x[1] == 0), None)
        sells = [(round((t_ - tt) / 1000), "x" if h else "ok") for t_, pth, side, h in st["log"] if pth == ORDER and side == "SELL"]
        halts = [(F.hhmm(L.ev_ms(e))[6:], e.get("reason")) for e in rig.events("avg_halt")]
        left = [(round((x[0] - tt) / 1000), x[1]) for x in fx.series if x[0] > tt][:4]
        print(f"{'!!' if flat_t is None or flat_t - tt > 300_000 else '  '} P 停損只成交 30%;第一張平倉單被 {k} 拒絕一次: 越過停損價 → 平完 {(flat_t - tt) / 1000 if flat_t else None} 秒;"
              f"無停損最長 {fx.naked_max / 1000:.0f}s;虧損 {1 - fx.equity() / 1000:.1%};部位變化(秒, 數量){left};模組的平倉單 {sells[:8]};停機 {halts} | {r}", flush=True)
        rig.done()
elif which == "B2":
    D2 = date(2026, 12, 23)
    T2, _ = F.T_of(D2)
    for tg2, word in ((0.8, "加碼到 80%"), (0.5, "不調整(只換停損)"), (0.2, "減到 20%")):
        for N in (20, 120):
            st = {"t0": None, "log": []}

            def hook(fx, m, pth, p, st=st, N=N):
                if pth.startswith("/v8/finance") or pth in PUBLIC or fx.now < T2 - 5000:
                    return None
                if m == "POST" and pth == ALGO and st["t0"] is None:
                    st["t0"] = fx.now
                hit = st["t0"] is not None and fx.now <= st["t0"] + N * 1000
                if m == "POST" and pth in (ORDER, ALGO):
                    st["log"].append((fx.now, pth, p.get("side"), hit))
                return ("pre", REJ["-2015"]) if hit else None
            path, P = L.rw_path(T1 - 20 * MIN, (T2 - T1) // MIN + 90, 45.0, 0.0002, seed=3)
            fx = F.FX(T1 - 16 * MIN, T2 + 45 * MIN, path, HIST, equity=1000.0, hook=hook)
            rig = F.Rig(fx, targets={D1.isoformat(): 0.5, D2.isoformat(): tg2}, mem=True)
            r = rig.run()
            sells = [(round((t_ - T2) / 1000), "x" if h else "ok") for t_, pth, side, h in st["log"] if pth == ORDER and side == "SELL"]
            stops = [(round((t_ - T2) / 1000), "x" if h else "ok") for t_, pth, side, h in st["log"] if pth == ALGO]
            halts = [(F.hhmm(L.ev_ms(e))[6:], e.get("reason")) for e in rig.events("avg_halt")]
            print(f"{'!!' if halts or fx.naked_max > 300_000 else '  '} B2 第 2 天{word};換停損那一刻起所有簽章端點 -2015 持續 {N} 秒: 無停損最長 {fx.naked_max / 1000:.0f}s(停損不足 {fx.under_max / 1000:.0f}s);"
                  f"停損單 {stops[:6]};平倉 / 減倉單 {sells[:6]};停機 {halts};結束:交易所 {fx.pos['LONG'][0]}、掛單 {[(a['trig'], a['qty']) for a in fx.live_algos()]} | {r}", flush=True)
            rig.done()
elif which == "C":
    for k, rej in REJ.items():
        run(f"C 停損單 -2021 → 平倉;第一張平倉單被 {k} 拒絕一次", hook_C(rej))
    run("C 對照:平倉單沒有被拒", hook_C(None, n_rej=0))
elif which == "E":
    start, t_x = T1 - 16 * MIN, T1 + 20 * MIN
    pts = [(start, 45.0), (t_x, 45.0), (t_x + 2 * MIN, 39.0), (T1 + 400 * MIN, 39.0)]

    def path(t, pts=pts):
        for (a, pa), (b, pb) in zip(pts, pts[1:]):
            if a <= t <= b:
                return pa + (pb - pa) * (t - a) / max(1, b - a)
        return pts[-1][1]
    tt = t_x
    while path(tt) > 39.375:
        tt += 1000

    def setup(fx):
        fx.no_trigger = True
    G = {"daily_loss_limit_pct": 50.0, "bot_daily_loss_limit_pct": 0.0}
    for k, rej in REJ.items():
        run(f"E 停損單到價不觸發 → 軟體備援;第一張平倉單被 {k} 拒絕一次", hook_C(rej, algo_err=False), end_min=60, tg=0.8, guards=G, path=path, setup=setup, cross=tt)
    run("E 對照:平倉單沒有被拒", hook_C(None, n_rej=0, algo_err=False), end_min=60, tg=0.8, guards=G, path=path, setup=setup, cross=tt)
