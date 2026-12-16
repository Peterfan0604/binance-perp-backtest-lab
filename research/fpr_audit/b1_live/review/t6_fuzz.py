# -*- coding: utf-8 -*-
from fx import *
import http.client


def walk(seed, vol, t0):
    rng = random.Random(seed * 7 + 1)
    px, out = 100.0, {}
    cache = [100.0]

    def f(t):
        k = (t - t0) // 1000
        if k <= 0:
            return 100.0
        while len(cache) <= k:
            cache.append(round(max(20.0, cache[-1] * (1 + rng.gauss(0, vol))), 2))
        return cache[k]
    return f


def errs(rng):
    return rng.choice([("pre", TimeoutError("The read operation timed out")), ("post", TimeoutError("The read operation timed out")),
                       ("post", ConnectionResetError(10054, "遠端主機已強制關閉一個現存的連線。")), ("pre", E(-1003, "Too many requests", 429)),
                       ("post", E(-1000, "Unknown error, please check your request or try again later.", 503)), ("pre", (502, "<html>Bad Gateway</html>")),
                       ("post", http.client.RemoteDisconnected("Remote end closed connection without response")), ("post", E(-1007, "Timeout waiting for response", 408))])


def run(seed, verbose=False):
    rng = random.Random(seed)
    start = OPEN + rng.choice([0, 300, 330, 370]) * MIN if rng.random() < 0.9 else OPEN - 2 * MIN
    start = OPEN + 300 * MIN if start < OPEN + 300 * MIN and rng.random() < 0.8 else start
    fx = FX(walk(seed, rng.choice([0.0005, 0.001, 0.002]), start), now=OPEN - 5 * MIN, end=CLOSE + 45 * MIN)
    fx.advance(max(0, start - fx.now))
    p_err, lag, late, forced = rng.choice([0, 0, 0.01, 0.05]), rng.choice([0, 0, 3000, 12_000]), rng.random() < 0.4, rng.random() < 0.15
    crashy, restart_mode = rng.random() < 0.4, rng.choice(["keep", "keep", "old", "lost"])
    calm = CLOSE + 8 * MIN
    info = dict(p=p_err, lag=lag, late=late, forced=forced, crash=crashy, mode=restart_mode)

    def hook(f, m, path, q):
        if f.now >= calm:
            return None
        if late and (m == "POST") and rng.random() < 0.3:
            f.child_plan = [{"delay": rng.choice([0, 3000, 20_000, 70_000, 150_000]), "fill": rng.choice([1, 1, 1, 0.5, 0.0])}]
        if forced and rng.random() < 0.0008:
            f.force_close(rng.choice(["LONG", "SHORT"]), rng.choice([1.0, 0.4]))
        if p_err and rng.random() < p_err:
            return errs(rng)
        return None
    fx.hook = hook
    fx.stale = lambda f: rng.randint(0, lag) if lag and f.now < calm else 0
    rig = Rig(fx)
    snaps, resets, why, downs = [], [], None, 0
    naked_worst = 0
    for attempt in range(12):
        if crashy and fx.now < calm and attempt < 6:
            n = fx.n_http + int(rng.expovariate(1 / 250)) + 1
            fx.crash_at = rng.choice([1, -1]) * n
        else:
            fx.crash_at = None
        fx.naked = fx.naked_max = 0
        why = rig.run()
        naked_worst = max(naked_worst, fx.naked_max)
        if why == "Stop":
            break
        downs += 1
        if os.path.exists(rig.state_path):
            snaps.append(open(rig.state_path, encoding="utf-8").read())
        if why == "Crash" and restart_mode != "keep" and rng.random() < 0.5 and fx.now < calm:
            if restart_mode == "lost":
                if os.path.exists(rig.state_path): os.remove(rig.state_path)
                resets.append("lost")
            elif len(snaps) > 1:
                open(rig.state_path, "w", encoding="utf-8").write(snaps[rng.randrange(len(snaps))]); resets.append("old")
        try:
            fx.advance(rng.choice([1000, 5000, 60_000, 600_000]))
        except Stop:
            fx.end += 40 * MIN
    b = rig.b1(); bad = []
    if why != "Stop": bad.append("end " + str(why)[:100])
    live = [(a["side"], a["ps"], a["trig"]) for a in fx.algos.values() if a["st"] == "NEW"]
    if fx.pos["LONG"][0] or fx.pos["SHORT"][0]: bad.append(f"殘留部位 {fx.pos}")
    if live: bad.append(f"殘留掛單 {live}")
    if b.get("day"): bad.append("day 未結束")
    plan_q = max([e["qty"] for e in rig.events("b1_armed")], default=0)
    if fx.maxpos > plan_q + 1e-6: bad.append(f"超量 {fx.maxpos} 計畫 {plan_q}")
    if fx.bad_params: bad.append(f"參數 {fx.bad_params[:1]}")
    truth = fx.truth()
    pend = [c for c in b.get("closed") or [] if not c.get("final")]
    if not resets:
        if pend: bad.append(f"未定案 {len(pend)}")
        elif abs((b.get("cum_pnl") or 0) - truth) > 1e-6: bad.append(f"損益 {b.get('cum_pnl')} vs {truth}")
        bd = (rig.state().get("bot_day") or {}).get("realized") or 0
        if not pend and abs(bd - truth) > 1e-6: bad.append(f"bot_day {bd} vs {truth}")
    elif (b.get("cum_pnl") or 0) and not pend and abs(b["cum_pnl"] - truth) > 1e-6:
        bad.append(f"(重置後)損益 {b.get('cum_pnl'):.4f} vs {truth:.4f}")
    if naked_worst > 200_000: bad.append(f"裸倉 {naked_worst / 1000:.0f}s")
    res = dict(seed=seed, **info, downs=downs, resets=resets, last=b.get("last_result"), n=b.get("n_closed"), trades=len(fx.trades), naked=round(naked_worst / 1000),
               w=max(fx.weights.values()), bad=bad)
    if verbose:
        return res, fx, rig
    rig.done()
    return res


if __name__ == "__main__":
    a, z = int(sys.argv[1]), int(sys.argv[2])
    agg = {"n": 0, "bad": 0, "traded": 0, "wmax": 0, "naked": []}
    for s in range(a, z):
        try:
            r = run(s)
        except Exception as e:
            import traceback
            print("HARNESS", s, type(e).__name__, e, traceback.format_exc()[-600:], flush=True); continue
        agg["n"] += 1; agg["traded"] += r["trades"] > 0; agg["wmax"] = max(agg["wmax"], r["w"]); agg["naked"].append(r["naked"])
        if r["bad"]:
            agg["bad"] += 1
            print(json.dumps(r, ensure_ascii=False), flush=True)
    agg["naked"] = sorted(agg["naked"])[-5:]
    print("AGG", json.dumps(agg), flush=True)
