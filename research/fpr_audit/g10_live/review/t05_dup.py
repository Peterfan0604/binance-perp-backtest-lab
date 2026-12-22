# -*- coding: utf-8 -*-
import sys
from datetime import date
import fxa as F, lib as L

D1 = date(2026, 12, 22)
T1, ses = F.T_of(D1)
HIST = F.make_hist(D1)
for lag_ord, lag_pos, n_to in ((20, 0, 1), (45, 0, 1), (45, 45, 1), (120, 0, 1), (120, 120, 1), (45, 0, 2), (200, 0, 6)):
    start, end = T1 - 16 * F.MIN, T1 + 30 * F.MIN
    path, P = L.rw_path(start, (end - start) // F.MIN + 5, 45.0, 0.0003, seed=5)
    cnt = [0]

    def hook(fx, m, pth, p, cnt=cnt, n_to=n_to):
        if fx.now >= T1 and m == "POST" and pth == "/fapi/v1/order" and cnt[0] < n_to:
            cnt[0] += 1
            return ("post", TimeoutError("The read operation timed out"))
    fx = F.FX(start, end, path, HIST, equity=1000.0, hook=hook)
    fx.lag["ord"] = lambda f, lag=lag_ord: lag * 1000 if f.now >= T1 else 0
    fx.lag["pos"] = lambda f, lag=lag_pos: lag * 1000 if f.now >= T1 else 0
    rig = F.Rig(fx, targets={D1.isoformat(): 0.5}, mem=True)
    r = rig.run()
    bad = L.basics(rig, fx, r, naked_ms=300_000)
    b2, info = L.exposure(rig, fx, strict=False)
    want = info[0][4] if info else None
    filled = [(F.hhmm(o["time"]), o["side"], o["executedQty"]) for o in fx.orders.values() if o["side"] == "BUY"]
    eq = fx.equity()
    print(f"{'!!' if bad + b2 else '  '} 查單落後 {lag_ord}s 部位落後 {lag_pos}s 逾時 {n_to} 張 | 目標 {want} | 實際部位 {fx.pos['LONG'][0]}(占權益 {fx.pos['LONG'][0] * fx.px / eq:.0%})"
          f"| 交易所成交的買單 {filled} | 停損 {[(a['trig'], a['qty']) for a in fx.live_algos()]} | 無停損最長 {fx.naked_max / 1000:.0f}s | {r}", flush=True)
    for x in bad + b2:
        print("      ", x)
    if "-v" in sys.argv:
        L.show(rig, fx, 30)
    rig.done()
