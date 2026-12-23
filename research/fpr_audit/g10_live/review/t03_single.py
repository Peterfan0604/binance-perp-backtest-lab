# -*- coding: utf-8 -*-
import sys, time, json
from datetime import date
import fxa as F, lib as L

EP = {"P_ORDER": ("POST", "/fapi/v1/order"), "G_ORDER": ("GET", "/fapi/v1/order"), "P_ALGO": ("POST", "/fapi/v1/algoOrder"),
      "G_ALGO": ("GET", "/fapi/v1/algoOrder"), "D_ALGO": ("DELETE", "/fapi/v1/algoOrder"), "G_OPENALGOS": ("GET", "/fapi/v1/openAlgoOrders"),
      "G_POS": ("GET", "/fapi/v2/positionRisk"), "G_ACCOUNT": ("GET", "/fapi/v2/account"), "G_PRICE": ("GET", "/fapi/v1/ticker/price"),
      "G_PREMIUM": ("GET", "/fapi/v1/premiumIndex"), "YAHOO": ("GET", "/v8/finance/chart/"), "P_LEVERAGE": ("POST", "/fapi/v1/leverage"),
      "G_TRADES": ("GET", "/fapi/v1/userTrades"), "G_TIME": ("GET", "/fapi/v1/time"),
      "G_EXINFO": ("GET", "/fapi/v1/exchangeInfo"), "G_DUAL": ("GET", "/fapi/v1/positionSide/dual"), "P_MARGIN": ("POST", "/fapi/v1/marginType"),
      "G_INCOME": ("GET", "/fapi/v1/income"), "G_FUNDINFO": ("GET", "/fapi/v1/fundingInfo")}


def scramble(o):
    if isinstance(o, list):
        return [scramble(x) for x in o]
    if isinstance(o, dict):
        return {k: ("" if isinstance(v, str) else scramble(v)) for k, v in list(o.items())[::2]}
    return o


def nulls(o):
    if isinstance(o, list):
        return [nulls(x) for x in o]
    if isinstance(o, dict):
        return {k: (None if isinstance(v, (str, int, float)) else nulls(v)) for k, v in o.items()}
    return o


NUMKEYS = ("positionAmt", "entryPrice", "totalMarginBalance", "totalWalletBalance", "price", "executedQty", "avgPrice", "markPrice", "quantity", "qty")


def scale_nums(f):
    def g(o):
        if isinstance(o, list):
            return [g(x) for x in o]
        if isinstance(o, dict):
            return {k: (str(float(v) * f) if k in NUMKEYS and isinstance(v, (str, int, float)) and str(v).strip() not in ("", "None") else g(v) if isinstance(v, (list, dict)) else v)
                    for k, v in o.items()}
        return o
    return g


def one_row(o):
    return o[:1] if isinstance(o, list) else o


def wrong_sym(o):
    if isinstance(o, list):
        return [wrong_sym(x) for x in o]
    if isinstance(o, dict):
        return {k: ("XXXUSDT" if k == "symbol" else v) for k, v in o.items()}
    return o


def Ex(code, msg="x", http=400):
    return (http, json.dumps({"code": code, "msg": msg}))


KINDS = {
    "timeout_pre": lambda: ("pre", TimeoutError("timed out")),
    "timeout_post": lambda: ("post", TimeoutError("The read operation timed out")),
    "reset_post": lambda: ("post", ConnectionResetError(10054, "Connection reset by peer")),
    "503_pre": lambda: ("pre", (503, "<html>Service Unavailable</html>")),
    "503_post": lambda: ("post", Ex(-1001, "Internal error; unable to process your request. Please try again.", 503)),
    "500_unknown": lambda: ("post", Ex(-1000, "An unknown error occurred while processing the request.", 500)),
    "429": lambda: ("pre", Ex(-1003, "Too many requests.", 429)),
    "418": lambda: ("pre", Ex(-1003, "Way too many requests; IP banned.", 418)),
    "m1021": lambda: ("pre", Ex(-1021, "Timestamp for this request is outside of the recvWindow.")),
    "m2015": lambda: ("pre", Ex(-2015, "Invalid API-key, IP, or permissions for action.", 401)),
    "m2019": lambda: ("pre", Ex(-2019, "Margin is insufficient.")),
    "m4164": lambda: ("pre", Ex(-4164, "Order's notional must be no smaller than 5 (unless you choose reduce only).")),
    "m4131": lambda: ("pre", Ex(-4131, "The counterparty's best price does not meet the PERCENT_PRICE filter limit.")),
    "m2021": lambda: ("pre", Ex(-2021, "Order would immediately trigger.")),
    "m4045": lambda: ("pre", Ex(-4045, "Reach max stop order limit.")),
    "m1102": lambda: ("pre", Ex(-1102, "Mandatory parameter was not sent, was empty/null, or malformed.")),
    "empty_list": lambda: ("ret", []),
    "empty_dict": lambda: ("ret", {}),
    "null": lambda: ("ret", None),
    "html": lambda: ("ret", b"<html><body>502 Bad Gateway</body></html>"),
    "scramble": lambda: ("edit", scramble),
    "nulls": lambda: ("edit", nulls),
    "delay20": lambda: ("delay", 20_000),
    "zeros": lambda: ("edit", scale_nums(0.0)), "double": lambda: ("edit", scale_nums(2.0)), "half": lambda: ("edit", scale_nums(0.5)),
    "onerow": lambda: ("edit", one_row), "wrongsym": lambda: ("edit", wrong_sym),
    "m2015g": lambda: ("pre", Ex(-2015, "Invalid API-key, IP, or permissions for action, request ip: 1.2.3.4", 401)),
    "stale60": None, "stale600": None,
}
D1, D2 = date(2026, 12, 22), date(2026, 12, 23)
T1, _ = F.T_of(D1)
T2, _ = F.T_of(D2)
WIN = {"W1": (T1 - 30_000, T1 + 3 * F.MIN), "W2": (T2 - 30_000, T2 + 3 * F.MIN), "W3": (T2 - 30_000, T2 + 30 * F.MIN), "W4": (T1 + 5 * F.MIN, T2 + 40 * F.MIN),
       "W5": (T1 - 30_000, T1 + 30 * F.MIN), "W6": (T1 - 30_000, T2 + 40 * F.MIN),
       "W7": (T1 + 360 * F.MIN, T1 + 372 * F.MIN), "W8": (T1 + 20 * F.MIN, T1 + 26 * F.MIN), "W9": (T2 - 4 * F.MIN, T2 + 150 * F.MIN),
       "W0": (T1 - 17 * F.MIN, T1 + 30 * F.MIN)}
AFTER = {"A1": (T1, 1), "A2c": (T2, 1), "A2": (T2, 2)}
HIST = F.make_hist(D1)


def run(ep, kind, win, verbose=False, targets=None, seed=5):
    m_, path_ = EP[ep]
    start, end = T1 - 16 * F.MIN, T2 + 40 * F.MIN
    path, P = L.rw_path(start, (end - start) // F.MIN + 5, 45.0, 0.0003, seed=seed)
    if win in AFTER:
        t_from, k_th = AFTER[win]
        seen, arm = [0], [None]

        class _W:
            def __contains__(self, now):
                return arm[0] is not None and arm[0] < now <= arm[0] + 30 * F.MIN
        inwin = _W()

        def hook(fx, m, pth, p):
            if arm[0] is None and fx.now >= t_from and m == "POST" and pth == "/fapi/v1/order":
                seen[0] += 1
                if seen[0] == k_th:
                    arm[0] = fx.now
                return None
            if fx.now in inwin and m == m_ and pth.startswith(path_) and KINDS[kind]:
                return KINDS[kind]()
        a = b = None
    else:
        a, b = WIN[win]

        class _W2:
            def __contains__(self, now):
                return a <= now <= b
        inwin = _W2()

        def hook(fx, m, pth, p):
            if a <= fx.now <= b and m == m_ and pth.startswith(path_) and KINDS[kind]:
                return KINDS[kind]()
    fx = F.FX(start, end, path, HIST, equity=1000.0, hook=hook)
    if kind.startswith("stale"):
        lag = int(kind[5:]) * 1000
        key = {"G_POS": "pos", "G_ORDER": "ord", "G_ALGO": "algo", "G_OPENALGOS": "algo"}.get(ep)
        if key is None:
            return None
        fx.lag[key] = lambda f: lag if f.now in inwin else 0
    rig = F.Rig(fx, targets=targets or {D1.isoformat(): 0.5, D2.isoformat(): -0.5}, mem=True)
    r = rig.run()
    bad = L.basics(rig, fx, r, naked_ms=300_000) + L.residual(fx)
    b2, info = L.exposure(rig, fx, strict=False)
    bad += b2
    av = rig.avg()
    line = dict(ep=ep, kind=kind, win=win, end=r[:40], pos=(fx.pos["LONG"][0], fx.pos["SHORT"][0]), algos=len(fx.live_algos()),
                naked_s=round(fx.naked_max / 1000), under_s=round(fx.under_max / 1000), halt=(av.get("halt") or {}).get("code"),
                last_ok=av.get("last_ok"), plan=bool(av.get("plan")), closing=(av.get("closing") or {}).get("reason"),
                opens=len(F.opens(fx)), closes=len(F.closes(fx)), stops=len(F.stops(fx)), dec=len(info), bad=bad)
    if verbose:
        L.show(rig, fx, 60)
        print(getattr(rig, "tb", ""))
        print(json.dumps(av.get("orders"), ensure_ascii=False)[:3000])
    rig.done()
    return line


if __name__ == "__main__":
    ep = sys.argv[1]
    wins = sys.argv[2].split(",") if len(sys.argv) > 2 and all(w in WIN or w in AFTER for w in sys.argv[2].split(",")) else list(WIN)
    only = sys.argv[sys.argv.index("-v") + 1] if "-v" in sys.argv else None
    kinds = sys.argv[sys.argv.index("-k") + 1].split(",") if "-k" in sys.argv else list(KINDS)
    t0 = time.time()
    for w in wins:
        for k in kinds:
            if only and k != only:
                continue
            x = run(ep, k, w, verbose=bool(only))
            if x is None:
                continue
            flag = "!!" if x["bad"] else "  "
            print(f"{flag} {ep:11s} {k:13s} {w} end={x['end']:5s} pos={x['pos']} algos={x['algos']} naked={x['naked_s']}s under={x['under_s']}s halt={x['halt']} "
                  f"last_ok={x['last_ok']} plan={x['plan']} closing={x['closing']} o/c/s={x['opens']}/{x['closes']}/{x['stops']} dec={x['dec']}"
                  + (f"\n      BAD: {x['bad']}" if x["bad"] else ""), flush=True)
    print("secs", round(time.time() - t0, 1))
