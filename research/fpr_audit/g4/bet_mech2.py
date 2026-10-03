# -*- coding: utf-8 -*-
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bet_mech as B
import numpy as np
import pandas as pd

OUTD = B.OUTD
t_all, j_all, years = B.t_all, B.j_all, B.years
res = {}
var = {
    "A25+1h(無保險)": dict(stop="A", cap=0.25, exit1h=True),
    "A25+1h+保險50%": dict(stop="A", cap=0.25, exit1h=True, disaster=0.5),
    "A25+1h+保險75%": dict(stop="A", cap=0.25, exit1h=True, disaster=0.75),
    "A25+1h+保險100%": dict(stop="A", cap=0.25, exit1h=True, disaster=1.0),
    "停擺:只有保險50%": dict(stop=None, cap=None, disaster=0.5),
    "停擺:只有保險100%": dict(stop=None, cap=None, disaster=1.0),
}
EV = {}
rows = []
for name, kw in var.items():
    evs = [B.sim_event(int(a), int(jj), **kw) for a, jj in zip(t_all, j_all)]
    EV[name] = evs
    net = np.array([e["net"] for e in evs]); rsn = np.array([e["reason"] for e in evs])
    for per, m in (("全部", np.ones(len(net), bool)), ("2025~26", years >= 2025)):
        x = net[m]
        rows.append(dict(variant=name, period=per, n=int(m.sum()), mean=x.mean(), median=np.median(x), t=x.mean() / (x.std(ddof=1) / np.sqrt(len(x))),
                         worst=x.min(), p05=np.quantile(x, 0.05), stop=(rsn[m] == "stop").mean(), disaster=(rsn[m] == "disaster").mean(),
                         fund1h=(rsn[m] == "fund1h").mean()))
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(R.round(4).to_string())
res["variants"] = R.to_dict(orient="records")

port = []
for name in ("A25+1h(無保險)", "A25+1h+保險50%", "A25+1h+保險100%"):
    for s in (0.05, 0.10):
        for per, sel in (("全部", None), ("2025~26", years >= 2025)):
            eqs, sk, tk = B.portfolio(EV[name], s=s, kmax=6, sel=sel)
            st_ = B.pstats(eqs, 0)
            port.append(dict(variant=name, size=s, kmax=6, period=per, skipped=sk, **st_))
PT = pd.DataFrame(port)
print(PT.round(4).to_string())
res["portfolio"] = PT.to_dict(orient="records")

rng_ = np.random.default_rng(20261003)
chosen = np.array([e["net"] for e in EV["A25+1h+保險50%"]])
recent = chosen[years >= 2025]
dists = {"2025~26 實際": recent, "全期實際": chosen, "零優勢(全期去平均)": chosen - chosen.mean(),
         "負優勢(每筆 −2%)": chosen - chosen.mean() - 0.02}
cal = []
for nm, x in dists.items():
    for s in (0.05, 0.10):
        sims = 20000
        draws = rng_.choice(x, size=(sims, 200), replace=True)
        eq = np.cumprod(1.0 + s * draws, axis=1)
        k1_100 = (eq[:, :100].min(axis=1) <= 0.80).mean()
        k1_200 = (eq.min(axis=1) <= 0.80).mean()
        k2 = (draws[:, :50].mean(axis=1) < 0).mean()
        any_100 = ((eq[:, :100].min(axis=1) <= 0.80) | (draws[:, :50].mean(axis=1) < 0)).mean()
        t100 = draws[:, :100].mean(axis=1) / (draws[:, :100].std(axis=1, ddof=1) / 10.0)
        cal.append(dict(dist=nm, size=s, mean_event=float(x.mean()), p_k1_100=k1_100, p_k1_200=k1_200, p_k2_50=k2, p_any_by100=any_100,
                        p_t100_gt2=(t100 > 2).mean(), p_t100_lt0=(t100 < 0).mean(), med_eq100=float(np.median(eq[:, 99])),
                        p_eq100_lt1=(eq[:, 99] < 1).mean()))
C = pd.DataFrame(cal)
print(C.round(4).to_string())
res["kill_calibration"] = C.to_dict(orient="records")
json.dump(res, open(os.path.join(OUTD, "bet_mech2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print("done2")
