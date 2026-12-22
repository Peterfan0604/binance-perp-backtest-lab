# -*- coding: utf-8 -*-
import sys, json
from datetime import date
import fxa as F, lib as L

D1, D2 = date(2026, 12, 22), date(2026, 12, 23)
T1, _ = F.T_of(D1)
T2, ses2 = F.T_of(D2)
HIST = F.make_hist(D1)


def Ex(code, msg="x", http=400):
    return (http, json.dumps({"code": code, "msg": msg}))


FAULTS = {
    "一次 -1021(時鐘 / 延遲)": (1, ("pre", Ex(-1021, "Timestamp for this request is outside of the recvWindow."))),
    "一次 -1008(系統過載,503)": (1, ("pre", Ex(-1008, "Server is currently overloaded with other requests. Please try again in a few minutes.", 503))),
    "一次 418(IP 被暫時封鎖)": (1, ("pre", Ex(-1003, "Way too many requests; IP banned.", 418))),
    "連續 3 次 429(約 3 秒)": (3, ("pre", Ex(-1003, "Too many requests.", 429))),
    "一次 -4131(對手價超出範圍)": (1, ("pre", Ex(-4131, "The counterparty's best price does not meet the PERCENT_PRICE filter limit."))),
    "一次 503 HTML(閘道)": (1, ("pre", (503, "<html>Service Unavailable</html>"))),
    "一次逾時(沒送達)": (1, ("pre", TimeoutError("timed out"))),
    "一次 -2019(保證金不足)": (1, ("pre", Ex(-2019, "Margin is insufficient."))),
}
for tgt2, word in ((-0.5, "反向"), (0.0, "歸零"), (0.2, "減倉")):
    for name, (n, act) in FAULTS.items():
        start, end = T1 - 16 * F.MIN, ses2["close_ms"] + 125 * F.MIN
        path, P = L.rw_path(start, (end - start) // F.MIN + 5, 45.0, 0.0003, seed=5)
        cnt = [0]

        def hook(fx, m, pth, p, n=n, act=act, cnt=cnt):
            if fx.now >= T2 and m == "POST" and pth == "/fapi/v1/order" and cnt[0] < n:
                cnt[0] += 1
                return act
        fx = F.FX(start, end, path, HIST, equity=1000.0, hook=hook)
        rig = F.Rig(fx, targets={D1.isoformat(): 0.5, D2.isoformat(): tgt2}, mem=True)
        r = rig.run()
        dn = [e for e in rig.events("avg_done") if e["date"] == D2.isoformat()]
        d = dn[0] if dn else {}
        want = {k: float(v) for k, v in (d.get("want") or {}).items()}
        got = {s: fx.pos[s][0] for s in F.SIDES}
        ok = all(abs(got[s] - want.get(s, -1)) < 1e-6 for s in F.SIDES)
        print(f"{'  ' if ok else '!!'} 目標 {word:2s} | {name:22s} | 視窗結束時部位 {got} vs 計畫 {want} | no_cut={d.get('no_cut')} no_add={d.get('no_add')} | 失敗 {cnt[0]} 次 | {r}", flush=True)
        rig.done()
