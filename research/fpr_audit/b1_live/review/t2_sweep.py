# -*- coding: utf-8 -*-
import itertools
from fx import *

START = OPEN + 370 * MIN
PATHS = {
    "L_close": steps((0, 100), (372, 100), (372.2, 104.5), (390, 106)),
    "S_stop": steps((0, 100), (372, 100), (372.2, 95.5), (378, 95), (379, 104.7), (395, 103)),
    "L_stop_at_close": steps((0, 100), (372, 100), (372.2, 104.5), (389.8, 104), (390.02, 95.5), (395, 97)),
}


def fresh(path):
    fx = FX(PATHS[path], now=OPEN - 5 * MIN, end=CLOSE + 12 * MIN)
    fx.advance(START - fx.now)
    fx.n_http = 0
    return fx


def faults():
    T = TimeoutError("The read operation timed out")
    R = ConnectionResetError(10054, "遠端主機已強制關閉一個現存的連線。")
    return {
        "timeout_pre": ("pre", T), "timeout_post": ("post", T), "reset_post": ("post", R),
        "503_post": ("post", E(-1000, "Unknown error, please check your request or try again later.", 503)),
        "503_pre": ("pre", (503, "Service Unavailable")), "429": ("pre", E(-1003, "Too many requests", 429)), "418": ("pre", E(-1003, "banned", 418)),
        "403": ("pre", (403, "<html>WAF</html>")), "1021": ("pre", E(-1021, "Timestamp for this request is outside of the recvWindow.")),
        "badjson": ("ret", None), "empty": ("ret", []),
    }


def one(path, idx, kind):
    fx = fresh(path)
    rig = Rig(fx)
    lost = None
    if kind.startswith("crash"):
        fx.crash_at = idx if "pre" in kind else -idx
    else:
        act = faults()[kind]
        if kind == "badjson":
            act = ("post", json.JSONDecodeError("Expecting value", "<html>", 0))

        def hook(f, m, p, q):
            return act if f.n_http == idx else None
        fx.hook = hook
    why = rig.run()
    restarts = []
    while why != "Stop":
        restarts.append(why)
        if len(restarts) > 3:
            break
        fx.crash_at = None
        if why != "Crash":
            fx.advance(60_000)
        if "lost" in kind and os.path.exists(rig.state_path):
            os.remove(rig.state_path)
        try:
            if "late" in kind:
                fx.end += 30 * MIN
                fx.advance(max(0, CLOSE + 5 * MIN - fx.now))
            why = rig.run()
        except Stop:
            break
    b = rig.b1()
    bad = []
    if why != "Stop":
        bad.append("end=" + why)
    if restarts and not kind.startswith("crash"):
        bad.append("主程式結束:" + restarts[0][:120])
    if fx.pos["LONG"][0] or fx.pos["SHORT"][0] or any(a["st"] == "NEW" for a in fx.algos.values()):
        bad.append(f"殘留 pos={fx.pos} algos={[a for a in fx.algos.values() if a['st'] == 'NEW']}")
    if b.get("day"):
        bad.append("day 沒結束")
    if fx.maxpos > 1.0 + 1e-9:
        bad.append(f"超量 {fx.maxpos}")
    truth = fx.truth()
    if abs((b.get("cum_pnl") or 0) - truth) > 1e-6:
        c = (b.get("closed") or [{}])[-1]
        bad.append(f"損益 bot={b.get('cum_pnl')} 真={truth:.6f} src={c.get('src')} final={c.get('final')} n={b.get('n_closed')}")
    if fx.bad_params:
        bad.append(f"參數 {fx.bad_params[:1]}")
    bd = (rig.state().get("bot_day") or {}).get("realized")
    if bd is not None and abs(bd - truth) > 1e-6 and "lost" not in kind:
        bad.append(f"bot_day={bd} 真={truth:.6f}")
    res = (fx.naked_max / 1000, b.get("last_result"), bad, len(fx.trades))
    rig.done()
    return res


def windows(path):
    fx = fresh(path)
    rig = Rig(fx)
    rig.run()
    hot = [t for t, m, p, k in fx.reqs if m != "GET"]
    n0 = len(fx.reqs) - 0
    base = [i + 1 for i, (t, m, p, k) in enumerate(fx.reqs)]
    hot = [h for h in hot] + [CLOSE]
    sel = [i for i, (t, m, p, k) in zip(base, fx.reqs) if any(-17_000 <= t - h <= 34_000 for h in hot) or t > CLOSE and t < CLOSE + 130_000]
    rig.done()
    return sel, fx.reqs


if __name__ == "__main__":
    part, total = int(sys.argv[1]), int(sys.argv[2])
    kinds = list(faults()) + ["crash_pre", "crash_post", "crash_post_lost", "crash_post_late", "crash_post_lost_late"]
    jobs = []
    for path in PATHS:
        sel, reqs = windows(path)
        jobs += [(path, i, k, reqs[i - 1][1] + " " + reqs[i - 1][2]) for i in sel for k in kinds]
    mine = jobs[part::total]
    if part == 0:
        print("總工作", len(jobs), flush=True)
    worst = {}
    for path, i, k, what in mine:
        try:
            nk, last, bad, ntr = one(path, i, k)
        except Exception as e:
            print("HARNESS", path, i, k, what, type(e).__name__, e, flush=True); continue
        w = worst.setdefault((path, k), [0, None])
        if nk > w[0]:
            worst[(path, k)] = [nk, (i, what)]
        if bad or nk > 130:
            print(json.dumps([path, i, k, what, "naked=%.0f" % nk, last, bad], ensure_ascii=False), flush=True)
    print("WORST", json.dumps({f"{a}|{b}": v for (a, b), v in sorted(worst.items())}, ensure_ascii=False), flush=True)
