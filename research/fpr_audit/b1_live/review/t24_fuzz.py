# -*- coding: utf-8 -*-
from fx3 import *
from t6_fuzz import walk, errs
import t6_fuzz, http.client
B.tick = REAL_TICK
CODES = {"500": ("pre", E(-1000, "x", 500)), "-1102": ("pre", E(-1102, "boom")), "-4509": ("pre", E(-4509, "Algo order does not exist.")), "逾時": ("pre", TimeoutError("timed out"))}


def stages(rng):
    n = rng.choice([1, 2, 2, 3]); t, fr, out = 0, 0.0, []
    for i in range(n):
        t += rng.choice([0, 2000, 15_000, 45_000, 80_000]); fr = min(1.0, round(fr + rng.choice([0.0, 0.3, 0.5, 0.7]), 2))
        out.append((t, fr, "PARTIALLY_FILLED"))
    end = rng.choice([1.0, 1.0, fr]); out.append((t + rng.choice([0, 5000, 70_000]), end, "FILLED" if end == 1.0 else "EXPIRED"))
    return {"stages": [(d, f, s if f or s != "PARTIALLY_FILLED" else "NEW") for d, f, s in out]}


def run(seed, keep=False):
    rng = random.Random(seed); start = OPEN + rng.choice([300, 330, 370]) * MIN
    t6_fuzz.walk
    fx = FX3(walk(seed, rng.choice([0.001, 0.002, 0.003]), start), now=OPEN - 5 * MIN, end=CLOSE + 60 * MIN); fx.advance(start - fx.now)
    calm = CLOSE + rng.choice([4, 12]) * MIN
    p_err, lag, part = rng.choice([0, 0, 0.01]), rng.choice([0, 0, 3000, 12_000]), rng.random() < 0.6
    forces = sorted(start + rng.randrange(0, max(1, CLOSE - start)) for _ in range(rng.choice([0, 0, 1, 2]))); fr = [rng.choice([0.3, 0.5, 1.0]) for _ in forces]
    wins = [(a := start + rng.randrange(0, CLOSE + 3 * MIN - start), a + rng.choice([20, 70, 150, 400, 1500]) * 1000, rng.choice(["algo", "order", "both", "one"]), rng.choice(list(CODES)), rng.randrange(3)) for _ in range(rng.choice([0, 1, 1, 2, 3]))]
    sf = [(a := start + rng.randrange(0, CLOSE + 2 * MIN - start), a + rng.choice([1, 60, 600, 4000]) * 1000) for _ in range(rng.choice([0, 0, 1]))]
    crashy, lost = rng.random() < 0.35, rng.random() < 0.25
    info = dict(err=p_err, lag=lag, part=part, force=[round((f - CLOSE) / 1000) for f in forces], wins=[(round((a - CLOSE) / 1000), round((b - CLOSE) / 1000), w, c) for a, b, w, c, _ in wins], save=[(round((a - CLOSE) / 1000), round((b - CLOSE) / 1000)) for a, b in sf], crash=crashy)
    todo = list(zip(forces, fr)); cids = []

    def hook(f, m, p, q):
        for x in list(todo):
            if f.now >= x[0] and (f.pos["LONG"][0] or f.pos["SHORT"][0]):
                todo.remove(x); f.force_close("LONG" if f.pos["LONG"][0] else "SHORT", x[1])
        if f.now >= calm: return None
        if m == "POST" and part and rng.random() < 0.6: f.child_plan = [stages(rng)]
        c = q.get("clientAlgoId") or q.get("newClientOrderId")
        if m == "POST" and c and c not in cids: cids.append(c)
        if m == "GET" and p.rsplit("/", 1)[-1] in ("algoOrder", "order"):
            for a, b, w, code, k in wins:
                if a <= f.now < b:
                    hit = p.endswith("algoOrder") if w == "algo" else p.endswith("/order") if w == "order" else True if w == "both" else (q.get("clientAlgoId") or q.get("origClientOrderId")) == (cids[-1 - k] if len(cids) > k else None)
                    if hit: return CODES[code]
        return errs(rng) if p_err and rng.random() < p_err else None
    fx.hook = hook; fx.stale = lambda f: rng.randint(0, lag) if lag and f.now < calm else 0
    rig = Rig3(fx); real = os.replace; resets, why, nk = 0, None, 0

    def rep(a, b, **k):
        if str(b).endswith("_state.json") and any(x <= fx.now < y for x, y in sf) and fx.now < calm: raise PermissionError(13, "x", a, 5, b)
        return real(a, b, **k)
    os.replace = rep
    try:
        for att in range(12):
            fx.crash_at = rng.choice([1, -1]) * (fx.n_http + int(rng.expovariate(1 / 200)) + 1) if crashy and fx.now < calm and att < 5 else None
            fx.naked = fx.naked_max = 0; why = rig.run(); nk = max(nk, fx.naked_max)
            if why == "Stop": break
            if why == "Crash" and lost and rng.random() < 0.5 and fx.now < calm and os.path.exists(rig.state_path): os.remove(rig.state_path); resets += 1
            try: fx.advance(rng.choice([1000, 5000, 60_000]))
            except Stop: fx.end += 40 * MIN
    finally:
        os.replace = real
    b, bad = rig.b1(), []
    if why != "Stop": bad.append("結束 " + str(why)[:90])
    live = [(a["side"], a["ps"], a["trig"]) for a in fx.algos.values() if a["st"] == "NEW"]
    if fx.pos["LONG"][0] or fx.pos["SHORT"][0]: bad.append(f"殘留部位 {fx.pos}")
    if live: bad.append(f"殘留掛單 {live}")
    if b.get("day"): bad.append("day 未結束")
    en = [float(k["quantity"]) for t, m, p, k in fx.reqs if m == "POST" and p.endswith("algoOrder") and k["side"] == B.ENTER[k["positionSide"]]]
    if fx.maxpos > max(en, default=0) + 1e-9: bad.append(f"超量 {fx.maxpos}")
    if fx.bad_params: bad.append(f"參數 {fx.bad_params[:1]}")
    tr, pend = fx.truth(), [c for c in b.get("closed") or [] if not c.get("final")]
    bd = (rig.state().get("bot_day") or {}).get("realized") or 0
    if pend: bad.append("未定案")
    elif not resets and (abs(b.get("cum_pnl", 0) - tr) > 1e-6 or abs(bd - tr) > 1e-6): bad.append(f"損益 {b.get('cum_pnl', 0):.4f} bot_day {bd:.4f} 真 {tr:.4f}")
    if nk > 300_000: bad.append(f"裸倉 {nk / 1000:.0f}s")
    if fx.bad_cancel: bad.append(f"誤撤 {[(round((t - CLOSE) / 1000), *x) for t, *x in fx.bad_cancel][:3]}")
    fixes = len(rig.events("b1_position_fix"))
    if fixes > 8: bad.append(f"修正 {fixes} 次")
    ex = [r["time"] for r in fx.trades if r["side"] == B.EXIT[r["positionSide"]]]
    res = dict(seed=seed, bad=bad, naked=round(nk / 1000), mism=round(rig.mismatch()), fixes=fixes, late=round((max(ex, default=0) - CLOSE) / 1000) if ex else None, last=b.get("last_result"), resets=resets, trades=len(fx.trades), w=max(fx.weights.values()), **info)
    if keep: return res, fx, rig
    rig.done(); return res


if __name__ == "__main__":
    agg = {"n": 0, "bad": 0, "traded": 0, "w": 0, "naked": [], "late": [], "mism": [], "fixes": 0}
    for s in range(int(sys.argv[1]), int(sys.argv[2])):
        try: r = run(s)
        except Exception as e:
            import traceback; print("HARNESS", s, type(e).__name__, e, traceback.format_exc()[-500:].replace("\n", " | "), flush=True); continue
        agg["n"] += 1; agg["bad"] += bool(r["bad"]); agg["traded"] += r["trades"] > 0; agg["w"] = max(agg["w"], r["w"]); agg["fixes"] += r["fixes"] > 0
        for k in ("naked", "mism"): agg[k] = sorted(agg[k] + [r[k]])[-6:]
        if r["late"] is not None: agg["late"] = sorted(agg["late"] + [r["late"]])[-6:]
        if r["bad"]: print(json.dumps(r, ensure_ascii=False), flush=True)
    print("AGG", json.dumps(agg), flush=True)
