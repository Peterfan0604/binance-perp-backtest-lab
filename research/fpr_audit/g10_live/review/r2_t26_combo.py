# -*- coding: utf-8 -*-
import sys, json
from datetime import date
import fxa as F, lib as L
import t03_single as M

D1 = date(2026, 12, 22)
T1, S1 = F.T_of(D1)
HIST = F.make_hist(D1)
MIN = F.MIN
TO = lambda: ("pre", TimeoutError("timed out"))
CASES = [
    ("查單回空物件 + 部位逾時", {"GET /fapi/v1/order": lambda: ("ret", {}), "GET /fapi/v2/positionRisk": TO}),
    ("查單逾時 + 部位逾時", {"GET /fapi/v1/order": TO, "GET /fapi/v2/positionRisk": TO}),
    ("查單逾時 + 部位逾時 + 成交紀錄逾時", {"GET /fapi/v1/order": TO, "GET /fapi/v2/positionRisk": TO, "GET /fapi/v1/userTrades": TO}),
    ("查單回空物件 + 部位回 0(格式正確)", {"GET /fapi/v1/order": lambda: ("ret", {}), "GET /fapi/v2/positionRisk": M.KINDS["zeros"]}),
    ("查單 -2013(落後)+ 部位落後 + 成交紀錄正常", "lag_ord_pos"),
    ("查單 -2013 + 部位落後 + 成交紀錄也落後(三個都落後 120 秒;開倉單回應逾時)", "lag_all"),
    ("查單 -2013 + 部位即時 + 成交紀錄落後 120 秒(開倉單回應逾時)", "lag_ord_trades"),
    ("查停損單逾時 + 掛單清單逾時", {"GET /fapi/v1/algoOrder": TO, "GET /fapi/v1/openAlgoOrders": TO}),
    ("查停損單回空物件 + 掛單清單回空清單(停損其實掛著)", {"GET /fapi/v1/algoOrder": lambda: ("ret", {}), "GET /fapi/v1/openAlgoOrders": lambda: ("ret", [])}),
    ("掛停損逾時(其實掛上了)+ 查停損單逾時", {"POST /fapi/v1/algoOrder": lambda: ("post", TimeoutError("timed out")), "GET /fapi/v1/algoOrder": TO}),
    ("掛停損逾時(其實掛上了)+ 查停損單 -2013(落後 120 秒)", "lag_algo_post"),
]
for name, spec in CASES:
    arm = [None]
    n_to = [0]

    def hook(f, m, pth, p, spec=spec):
        if arm[0] is None and f.now >= T1 and m == "POST" and pth == "/fapi/v1/order":
            arm[0] = f.now
            if spec in ("lag_all", "lag_ord_trades") and n_to[0] == 0:
                n_to[0] += 1
                return ("post", TimeoutError("The read operation timed out"))
            return None
        if arm[0] is None or f.now > arm[0] + 30 * MIN:
            return None
        if isinstance(spec, dict):
            act = spec.get(f"{m} {pth}")
            if act:
                return act()
        if spec == "lag_algo_post" and m == "POST" and pth == "/fapi/v1/algoOrder" and n_to[0] == 0:
            n_to[0] += 1
            return ("post", TimeoutError("timed out"))
    fx = F.FX(T1 - 16 * MIN, T1 + 50 * MIN, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
    win = lambda f: arm[0] is not None and f.now <= arm[0] + 30 * MIN
    if spec == "lag_ord_pos":
        fx.lag["ord"] = lambda f: 120_000 if win(f) else 0
        fx.lag["pos"] = lambda f: 120_000 if win(f) else 0
    if spec == "lag_all":
        for k in ("ord", "pos"):
            fx.lag[k] = lambda f: 120_000 if f.now >= T1 else 0
        fx.lag["trades"] = 120_000
    if spec == "lag_ord_trades":
        fx.lag["ord"] = lambda f: 120_000 if f.now >= T1 else 0
        fx.lag["trades"] = 120_000
    if spec == "lag_algo_post":
        fx.lag["algo"] = lambda f: 120_000 if f.now >= T1 else 0
    rig = F.Rig(fx, targets={D1.isoformat(): 0.5}, mem=True)
    r = rig.run()
    av = rig.avg()
    buys = [(F.hhmm(o["time"])[6:], o["executedQty"]) for o in fx.orders.values() if o["side"] == "BUY"]
    stops_ = [(F.hhmm(t)[6:], q) for t, ps, side, trig, q, px, eq, pos in fx.stoplog]
    flag = "!!" if (fx.naked_max > 300_000 or fx.pos["LONG"][0] > 11.12) else "  "
    print(f"{flag} {name}: 無停損最長 {fx.naked_max / 1000:.0f}s;買單 {buys};掛過的停損 {stops_[:5]};結束:部位 {fx.pos['LONG'][0]}、掛單 {len(fx.live_algos())}、"
          f"halt={(av.get('halt') or {}).get('reason')}、帳上 {av['book']['LONG']['qty']} | {r}", flush=True)
    rig.done()
