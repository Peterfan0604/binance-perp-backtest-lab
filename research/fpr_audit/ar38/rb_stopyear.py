# -*- coding: utf-8 -*-
import os, json
from rb_common import *
from rb_lib import *
import pandas as pd
set_idle()
P = load_panel(big=("cl", "qv", "retp", "rng"))
prep_fund(P)
T = int(P["T"])
E = pd.read_csv(os.path.join(OUT, "rb_L_unit_events2.csv"))
t, j = E.t.values.astype(np.int64), E.j.values.astype(np.int64)
d = -np.ones(len(t)); H = 168
hrs = pd.to_datetime(H0 + np.arange(T, dtype=np.int64) * HOUR, unit="ms", utc=True)
OUTJ = {}
g = E.groupby("year").agg(n=("h", "size"), median_h=("h", "median"), frac_win=("h", lambda s: float((s > 0).mean())), mean_h=("h", "mean"),
                          median_hnet_fund=("hnet", lambda s: float((s + E.loc[s.index, "fund"]).median())), mean_hnet_fund=("hnet", lambda s: float((s + E.loc[s.index, "fund"]).mean())))
print(g.round(4).to_string()); OUTJ["event_by_year"] = g.reset_index().to_dict(orient="records")
for lab, kw in (("CW 登記", dict(wmode="cw")), ("BH", dict(wmode="bh")), ("BH 停損50%", dict(wmode="bh", cap=0.5)), ("BH 停損25%", dict(wmode="bh", cap=0.25))):
    for per, m in (("全部", np.ones(len(t), bool)), ("2020~24", E.year.values <= 2024), ("2025~26", E.year.values >= 2025)):
        sim = simulate(P, t[m], j[m], d[m], H, **kw)
        s0 = int(np.nonzero(sim["gexp"][:T - 1] > 0)[0][0]); sl = slice(s0, T - 1)
        net = sim["gross"][sl] - sim["cfix"][sl] - COEF * sim["crng"][sl]; fu = sim["fund"][sl]
        hedge = np.zeros(T); hedge[:-1] = sim["bexp"][:-1] * P["btcp"][1:] + sim["netexp"][:-1] * P["ew_residp"][1:]
        h = hedge[sl]; x1 = P["btcp"][1:][sl.start:sl.stop]; x2 = P["ewp"][1:][sl.start:sl.stop]
        o = dict(ann_fund=float((net + fu).mean() * ANN), hedged_fund=float((net + fu - h).mean() * ANN), t_fund=resid_t(net + fu - h, [x1, x2], H),
                 maxdd_fund=maxdd(net + fu), sharpe_fund=float((net + fu).mean() / (net + fu).std(ddof=1) * np.sqrt(ANN)))
        OUTJ["%s|%s" % (lab, per)] = o
        print("%-10s %-8s ann+fund %.3f hedged+fund %.3f t %.2f maxdd %.2f sharpe %.2f" % (lab, per, o["ann_fund"], o["hedged_fund"], o["t_fund"], o["maxdd_fund"], o["sharpe_fund"]))
json.dump(OUTJ, open(os.path.join(OUT, "rb_stopyear.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
