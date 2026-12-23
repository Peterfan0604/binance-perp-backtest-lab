# -*- coding: utf-8 -*-
import sys, json
from datetime import date
import fxa as F, lib as L

D1, D2 = date(2026, 12, 22), date(2026, 12, 23)
T1, S1 = F.T_of(D1)
T2, S2 = F.T_of(D2)
HIST = F.make_hist(D1)
MIN = F.MIN
PUBLIC = ("/fapi/v1/time", "/fapi/v1/exchangeInfo", "/fapi/v1/klines", "/fapi/v1/premiumIndex", "/fapi/v1/fundingRate", "/fapi/v1/ticker/price", "/fapi/v1/fundingInfo")
E = lambda code, http=400: (http, json.dumps({"code": code, "msg": "x"}))
CASES = [
    ("沒有故障(對照)", lambda m, p: False, None),
    ("positionRisk 逾時", lambda m, p: p == "/fapi/v2/positionRisk", lambda: ("pre", TimeoutError("timed out"))),
    ("positionRisk 503", lambda m, p: p == "/fapi/v2/positionRisk", lambda: ("pre", (503, "<html>"))),
    ("positionRisk -2015", lambda m, p: p == "/fapi/v2/positionRisk", lambda: ("pre", E(-2015, 401))),
    ("positionRisk 回空清單", lambda m, p: p == "/fapi/v2/positionRisk", lambda: ("ret", [])),
    ("ticker/price 逾時", lambda m, p: p == "/fapi/v1/ticker/price", lambda: ("pre", TimeoutError("timed out"))),
    ("ticker/price 503", lambda m, p: p == "/fapi/v1/ticker/price", lambda: ("pre", (503, "<html>"))),
    ("查停損單(GET algoOrder)-2015", lambda m, p: m == "GET" and p == "/fapi/v1/algoOrder", lambda: ("pre", E(-2015, 401))),
    ("查停損單 + 掛單清單 都逾時", lambda m, p: m == "GET" and p in ("/fapi/v1/algoOrder", "/fapi/v1/openAlgoOrders"), lambda: ("pre", TimeoutError("timed out"))),
    ("查停損單 + 掛單清單 都回空物件", lambda m, p: m == "GET" and p in ("/fapi/v1/algoOrder", "/fapi/v1/openAlgoOrders"), lambda: ("ret", {})),
    ("所有簽章端點 -2015", lambda m, p: p not in PUBLIC and not p.startswith("/v8"), lambda: ("pre", E(-2015, 401))),
    ("所有簽章端點 429", lambda m, p: p not in PUBLIC and not p.startswith("/v8"), lambda: ("pre", E(-1003, 429))),
    ("所有幣安端點逾時", lambda m, p: not p.startswith("/v8"), lambda: ("pre", TimeoutError("timed out"))),
    ("所有幣安端點 503", lambda m, p: not p.startswith("/v8"), lambda: ("pre", (503, "<html>"))),
]


def run(name, match, act, with_decision=False, ext=False):
    a = (T2 - 10 * MIN) if with_decision else T1 + 120 * MIN
    b = a + 60 * MIN
    done = []

    def hook(f, m, pth, p):
        if ext and f.now >= a + 2 * MIN and not done:
            done.append(1)
            f.force_close("LONG", 0.4)
        if act and a <= f.now <= b and match(m, pth):
            return act()
    fx = F.FX(T1 - 16 * MIN, b + 20 * MIN, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
    fx.keep_all = True
    rig = F.Rig(fx, targets={D1.isoformat(): 0.5, D2.isoformat(): 0.7}, mem=True)
    r = rig.run()
    mins = range(a // MIN + 1, b // MIN)
    per = [fx.req_all.get(k, 0) for k in mins]
    wts = [fx.w_all.get(k, 0) for k in mins]
    post10 = max([v for k, v in fx.post10.items() if a // 10_000 <= k <= b // 10_000] or [0])
    sleeps = sum(s for t, s in rig.clock.sleeps if a <= t <= b)
    n_sleep = sum(1 for t, s in rig.clock.sleeps if a <= t <= b)
    av = rig.avg()
    print(f"   {name:28s}{'(含第 2 天決策)' if with_decision else ''}{'(同時有部位差異在核對)' if ext else ''}: 每分鐘請求 最多 {max(per)} / 平均 {sum(per) / len(per):.1f};權重 最多 {max(wts)} / 平均 {sum(wts) / len(wts):.0f}"
          f"(上限 2,400);每 10 秒下單 最多 {post10}(上限 300);主迴圈輪數 {n_sleep}、睡 {sleeps:.0f}s / 3600s;停機 {(av.get('halt') or {}).get('reason')} 無停損 {fx.naked_max / 1000:.0f}s | {r}", flush=True)
    rig.done()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "hold"
    for name, match, act in CASES:
        run(name, match, act, with_decision=(which == "dec"), ext=(which == "ext"))
