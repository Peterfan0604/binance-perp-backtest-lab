# -*- coding: utf-8 -*-
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bet_mech as B
import numpy as np

kw = dict(stop="A", cap=0.25, exit1h=True, disaster=0.5)
evs = [B.sim_event(int(a), int(jj), **kw) for a, jj in zip(B.t_all, B.j_all)]
net = np.array([e["net"] for e in evs]); price = np.array([e["price"] for e in evs])
fund = np.array([e["fund"] for e in evs]); cost = np.array([e["cost"] for e in evs])
rsn = np.array([e["reason"] for e in evs])
out = {}
for nm, m in (("全部", np.ones(len(net), bool)), ("排除換幣", B.cls == "new"), ("2025~26", B.years >= 2025),
              ("2025~26 排除換幣", (B.years >= 2025) & (B.cls == "new"))):
    x = net[m]
    out[nm] = dict(n=int(m.sum()), mean=float(x.mean()), median=float(np.median(x)), sd=float(x.std(ddof=1)),
                   t=float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))), price=float(price[m].mean()), fund=float(fund[m].mean()),
                   cost=float(cost[m].mean()), win=float((x > 0).mean()),
                   reasons={r: float((rsn[m] == r).mean()) for r in ("time", "stop", "disaster", "fund1h")})
for k, v in out.items():
    print(k, json.dumps(v, ensure_ascii=False))
json.dump(out, open(os.path.join(B.OUTD, "bet_mech3.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
