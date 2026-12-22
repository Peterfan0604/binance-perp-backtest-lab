# -*- coding: utf-8 -*-
import sys, json, random, time
from datetime import date, timedelta
import numpy as np
import fxa as F, lib as L

MIN = F.MIN
STARTS = [date(2026, 12, 22), date(2027, 1, 11), date(2027, 3, 10), date(2027, 5, 26), date(2027, 11, 3), date(2027, 11, 22)]
HISTS = {}


def Ex(code, msg="x", http=400):
    return (http, json.dumps({"code": code, "msg": msg}))


KINDS = [lambda: ("pre", TimeoutError("timed out")), lambda: ("post", TimeoutError("The read operation timed out")), lambda: ("pre", (503, "<html>x</html>")),
         lambda: ("post", Ex(-1001, "Internal error", 503)), lambda: ("pre", Ex(-1003, "Too many requests.", 429)), lambda: ("pre", Ex(-1021, "Timestamp")),
         lambda: ("pre", Ex(-2019, "Margin is insufficient.")), lambda: ("ret", []), lambda: ("ret", {}), lambda: ("ret", None), lambda: ("ret", b"<html>"),
         lambda: ("delay", 12_000), lambda: ("post", ConnectionResetError(10054, "reset"))]
PATHS = ["/fapi/v1/order", "/fapi/v1/algoOrder", "/fapi/v1/openAlgoOrders", "/fapi/v2/positionRisk", "/fapi/v2/account", "/fapi/v1/ticker/price",
         "/fapi/v1/premiumIndex", "/v8/finance/chart/", "/fapi/v1/userTrades", ""]


def trading_days(d0, n):
    out, d = [], d0
    while len(out) < n:
        if F.ses_of(d):
            out.append(d)
        d += timedelta(days=1)
    return out


def scen(seed, verbose=False):
    rng = random.Random(seed)
    d0 = rng.choice(STARTS)
    days = trading_days(d0, rng.choice([4, 5]))
    if d0 not in HISTS:
        HISTS[d0] = F.make_hist(days[0], seed=7)
    hist = HISTS[d0]
    risk = rng.choice([1.0, 1.0, 2.0, 0.5])
    equity = rng.choice([26.0, 60.0, 300.0, 1000.0, 1000.0, 20000.0])
    tg = {}
    for d in days:
        u = rng.random()
        t = 0.0 if u < 0.15 else rng.uniform(0.02, 0.09) if u < 0.35 else rng.uniform(0.1, 0.5) if u < 0.8 else rng.uniform(0.5, 0.81)
        tg[d.isoformat()] = t * rng.choice([1, 1, -1])
    T0, _ = F.T_of(days[0])
    T9, S9 = F.T_of(days[-1])
    start, end = T0 - rng.choice([16, 40, 3]) * MIN, T9 + 40 * MIN
    n_min = (end - start) // MIN + 5
    vol = rng.choice([0.0004, 0.001, 0.002])
    jumps = [(rng.randrange(n_min), rng.choice([-1, 1]) * rng.uniform(0.03, 0.08)) for _ in range(rng.choice([0, 2, 6, 15]))]
    if rng.random() < 0.4:
        k0, sgn = rng.randrange(n_min - 30), rng.choice([-1, 1])
        jumps += [(k0 + i, sgn * rng.uniform(0.01, 0.03)) for i in range(rng.choice([5, 10, 20]))]
    if rng.random() < 0.5:
        k0 = (F.T_of(rng.choice(days))[0] - start) // MIN + rng.randrange(5, 600)
        sgn = rng.choice([-1, 1])
        jumps += [(k0 + i, sgn * rng.uniform(0.02, 0.06)) for i in range(rng.choice([3, 6, 10]))]
    path, P = L.rw_path(start, n_min, 45.0, vol, seed=seed, jumps=jumps)
    bursts = []
    for _ in range(rng.choice([0, 2, 5, 10])):
        near = rng.random() < 0.6
        t = (F.T_of(rng.choice(days))[0] + rng.randrange(-120, 900) * 1000) if near else rng.randrange(start, end)
        bursts.append((t, t + rng.choice([10, 40, 120, 600, 1800]) * 1000, rng.choice(PATHS), rng.choice(["GET", "POST", "DELETE", None]), rng.randrange(len(KINDS)), rng.choice([1.0, 0.5])))
    crashes = sorted((F.T_of(rng.choice(days))[0] + rng.randrange(-300, 1200) * 1000) if rng.random() < 0.7 else rng.randrange(start, end) for _ in range(rng.choice([0, 0, 1, 2, 3])))
    downs = [rng.choice([5, 40, 300, 1500]) for _ in crashes]
    lags = [(rng.randrange(start, end) if rng.random() < 0.4 else F.T_of(rng.choice(days))[0] - 30_000, rng.choice([60, 300, 1200]) * 1000, rng.choice(["pos", "ord", "algo"]), rng.choice([20, 70, 200]) * 1000)
            for _ in range(rng.choice([0, 1, 3]))]
    stale_px = [(F.T_of(rng.choice(days))[0] - 20_000, rng.choice([30, 200, 4000]) * 1000)] if rng.random() < 0.15 else []
    frng = random.Random(seed * 7 + 1)
    ci = [0]

    def hook(fx, m, pth, p):
        if ci[0] < len(crashes) and fx.now >= crashes[ci[0]]:
            raise F.Crash("time")
        for a, b, pat, meth, k, prob in bursts:
            if a <= fx.now <= b and pth.startswith(pat or "/") and (meth is None or meth == m) and frng.random() < prob:
                return KINDS[k]()
    fx = F.FX(start, end, path, hist, equity=equity, hook=hook, limit=0.10 * risk)
    for a, dur, key, lag in lags:
        prev = fx.lag[key]
        fx.lag[key] = (lambda f, a=a, dur=dur, lag=lag, prev=prev: lag if a <= f.now <= a + dur else (prev(f) if callable(prev) else 0))
    if stale_px:
        a, dur = stale_px[0]
        fx.px_age = lambda f: 90_000 if a <= f.now <= a + dur else 300
    if rng.random() < 0.4:
        fx.mark_lag, fx.band_fill = rng.choice([20_000, 45_000]), rng.choice([0.0, 0.3, 0.7])
    fx.min_on_close = rng.random() < 0.3
    if rng.random() < 0.3:
        fx.stop_cap = (rng.choice([1.3, 1.6, 2.5]), rng.choice([-4016, -4184, -4999]))
    if rng.random() < 0.1:
        fx.empty_pos_when_flat = True
    rig = F.Rig(fx, guards={"soxl_avg_risk": risk}, targets=tg, stub=True, mem=True)
    down_total, reasons = [], []
    while True:
        r = rig.run()
        reasons.append(r)
        if r != "Crash":
            break
        dt = downs[ci[0]]
        ci[0] += 1
        down_total.append(dt)
        if rng.random() < 0.1:
            rig.mem_state.clear()
            reasons.append("STATE-LOST")
        try:
            fx.advance(dt * 1000)
        except F.Stop:
            r = "Stop"
            break
    bad = L.basics(rig, fx, r, naked_ms=None)
    b2, info = L.exposure(rig, fx, strict=False)
    lost = "STATE-LOST" in reasons
    if not lost:
        bad += b2
    av = rig.avg()
    halts = rig.events("avg_halt")
    if halts and not lost:
        th = L.ev_ms(halts[0])
        late = [(F.hhmm(t), k["quantity"]) for t, k in F.opens(fx) if t > th + 2000]
        if late:
            bad.append(f"(f) 停機({halts[0]['code']} {halts[0]['reason']} @{F.hhmm(th)})之後還有開倉單 {late[:3]}")
    if av.get("halt") and not av.get("closing"):
        if any(fx.pos[s][0] > 1e-9 for s in F.SIDES) or fx.live_algos():
            hm = (av["halt"] or {}).get("ms", 0)
            if fx.now - hm > 180_000:
                bad.append(f"(d) 停機中但交易所上還有部位 / 掛單:{fx.pos} {len(fx.live_algos())}")
    bad += L.residual(fx)
    allow = 300_000 + max(down_total or [0]) * 1000
    if fx.naked_max > allow:
        bad.append(f"(b) 該有停損而沒有:最長 {fx.naked_max / 1000:.0f} 秒(到 {F.hhmm(fx.naked_at)};最長停機 {max(down_total or [0])} 秒)")
    line = (f"{'!!' if bad else '  '} seed={seed} {days[0]}+{len(days)}d eq={equity:g} risk={risk} vol={vol} bursts={len(bursts)} crashes={len(down_total)} lags={len(lags)} "
            f"dec={len(info)}/{len(days)} done={len(rig.events('avg_done'))} halts={len(halts)} flats={len(rig.events('avg_flat'))} fix={len(rig.events('avg_position_fix'))} "
            f"orders={len(fx.orders)} naked={fx.naked_max / 1000:.0f}s under={fx.under_max / 1000:.0f}s end={'/'.join(x[:12] for x in reasons)[:60]}")
    print(line, flush=True)
    for x in bad:
        print("      ", x[:400])
    if verbose:
        for row in info:
            print("     ", row)
        L.show(rig, fx, 70)
        print(getattr(rig, "tb", ""))
    rig.done()
    return bad, fx.naked_max


if __name__ == "__main__":
    a, n = int(sys.argv[1]), int(sys.argv[2])
    t0, nb, worst = time.time(), 0, 0
    for s in range(a, a + n):
        bad, nk = scen(s, "-v" in sys.argv)
        nb += bool(bad)
        worst = max(worst, nk)
        if time.time() - t0 > 75:
            print(f"(時間到,停在種子 {s})")
            break
    print(f"種子 {a} ~ {s}:違規 {nb} 組;無停損最長 {worst / 1000:.0f}s;secs {time.time() - t0:.0f}")
