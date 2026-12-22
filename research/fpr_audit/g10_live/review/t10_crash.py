# -*- coding: utf-8 -*-
import sys, copy, json, time
from datetime import date
import fxa as F, lib as L

D1, D2 = date(2026, 12, 22), date(2026, 12, 23)
T1, S1 = F.T_of(D1)
T2, S2 = F.T_of(D2)
HIST = F.make_hist(D1)
MIN = F.MIN
SC = {"open": (0.0, 0.5), "add": (0.3, 0.6), "cut": (0.6, 0.2), "rev": (0.5, -0.5), "close": (0.5, 0.0), "swap": (0.5, 0.52), "stopfill": (0.5, 0.8), "real": (0.5, -0.5)}


def path_for(name):
    if name != "stopfill":
        return F.flat_path(45.0)
    a, b = T2 + 20 * MIN, T2 + 24 * MIN

    def f(t):
        return 45.0 if t <= a else 38.0 if t >= b else round(45.0 + (38.0 - 45.0) * (t - a) / (b - a), 4)
    return f


def build(name):
    w1, w2 = SC[name]
    end = T2 + (60 if name == "stopfill" else 14) * MIN
    fx = F.FX(T1 - 16 * MIN, T2 - 5 * MIN, path_for(name), HIST, equity=1000.0)
    tg = {D1.isoformat(): w1, D2.isoformat(): w2}
    rig = F.Rig(fx, targets=tg, stub=True, mem=(name != "real"))
    r = rig.run()
    assert r == "Stop", (r, getattr(rig, "tb", ""))
    return fx, rig, tg, end


def outcome(fx, rig):
    av = rig.avg()
    fills = sorted((o["side"], o["positionSide"], o["executedQty"]) for o in fx.orders.values() if o["executedQty"] > 0 and o["time"] >= T2 - 5 * MIN)
    return dict(pos=(fx.pos["LONG"][0], fx.pos["SHORT"][0]), algos=sorted((a["ps"], a["side"], a["trig"], a["qty"]) for a in fx.live_algos()),
                fills=fills, halt=bool(av.get("halt")), last_ok=av.get("last_ok"), plan=bool(av.get("plan")), closing=bool(av.get("closing")))


def one(name, snap, n, dt):
    fx0, rig0, tg, end = snap
    fx = copy.deepcopy(fx0)
    fx.end, fx.n_pt, fx.crash_at = end, 0, n
    fx.naked_max = fx.under_max = 0
    rig = F.Rig(fx, targets=tg, stub=True, mem=rig0.mem)
    if rig0.mem:
        rig.mem_state = dict(rig0.mem_state)
    else:
        import shutil, os
        shutil.rmtree(rig.dir)
        shutil.copytree(rig0.dir, rig.dir)
    r1 = rig.run() if n else "nocrash"
    where = fx.crash_name
    if n and r1 == "Crash":
        fx.crash_at = None
        try:
            fx.advance(dt * 1000)
            r2 = rig.run()
        except F.Stop:
            r2 = "Stop(停機中結束)"
    elif n:
        r2 = r1
    else:
        fx.crash_at = None
        r2 = rig.run()
    out = outcome(fx, rig)
    out.update(r1=r1, r2=r2, where=where, naked=fx.naked_max, under=fx.under_max, bad=L.basics(rig, fx, r2 if r2.startswith("Stop") else r2, naked_ms=None, expect=("Stop",)) + L.residual(fx), n_pt=fx.n_pt,
               both=fx.both_max)
    rig.done()
    return out


if __name__ == "__main__":
    name, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    dts = [int(sys.argv[4])] if len(sys.argv) > 4 else [3, 45, 400]
    t0 = time.time()
    snap = build(name)
    base = one(name, snap, 0, 0)
    print(f"[{name}] 沒當機:{ {k: base[k] for k in ('pos', 'algos', 'fills', 'halt', 'last_ok')} } naked={base['naked']}ms 呼叫點共 {base['n_pt']} 個", flush=True)
    worst, nbad, ran, never = 0, 0, 0, 0
    for n in range(max(1, lo), hi + 1):
        dt = dts[n % len(dts)]
        o = one(name, snap, n, dt)
        if o["r1"] != "Crash":
            never += 1
            continue
        ran += 1
        diff = [k for k in ("pos", "algos", "fills", "halt", "last_ok", "plan", "closing") if o[k] != base[k]]
        worst = max(worst, o["naked"])
        if diff or o["bad"] or not o["r2"].startswith("Stop"):
            nbad += 1
            print(f"  !! 點 {n}({o['where']})停機 {dt}s → {o['r2']} 不同:{ {k: (o[k], base[k]) for k in diff} } bad={o['bad']} naked={o['naked'] / 1000:.0f}s", flush=True)
        elif o["naked"] > 60_000:
            print(f"     點 {n}({o['where']})停機 {dt}s:結果相同,無停損 {o['naked'] / 1000:.0f}s", flush=True)
    print(f"[{name}] 點 {lo} ~ {hi}:實際當機 {ran} 次(沒到的 {never}),結果不同 / 違規 {nbad} 次,無停損最長 {worst / 1000:.0f}s | secs {time.time() - t0:.0f}", flush=True)
    snap[1].done()
