# -*- coding: utf-8 -*-
import json
from datetime import date
import fxa as F, lib as L
import r2_t24_ks as K

D1 = date(2026, 12, 22)
T1, _ = F.T_of(D1)
MIN = F.MIN
for word, drop in (("跌到 38.5(斷路器跳)", 38.5), ("只跌到 41(斷路器不跳,對照)", 41.0)):
    def hook(f, m, pth, p_):
        if m == "POST" and pth == "/fapi/v1/order" and T1 + 60 * MIN < f.now < T1 + 100 * MIN:
            return ("pre", (503, json.dumps({"code": -1008, "msg": "overloaded"})))
    p = K.lin([(T1 - 20 * MIN, 45.0), (T1 + 70 * MIN, 45.0), (T1 + 80 * MIN, drop), (T1 + 2000 * MIN, drop)])
    fx = F.FX(T1 - 16 * MIN, T1 + 60 * MIN, p, K.HIST, equity=1000.0, hook=hook)
    fx.no_trigger = True
    rig = F.Rig(fx, targets={D1.isoformat(): 0.8}, mem=True)
    r = rig.run()
    rig.guards["soxl_avg"] = False
    fx.end = T1 + 130 * MIN
    r = rig.run()
    K.show("關旗標平倉中(平倉單被 -1008 拒絕 40 分鐘);" + word, fx, rig, r)
    print("    推播:", [m.replace("\n", " | ")[:90] for t, m in rig.pushes if t > T1 + 60 * MIN and ("停機" in m or "kill" in m or "平倉" in m)][:6])
    rig.done()
