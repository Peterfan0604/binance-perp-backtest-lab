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
OUTJ = {}
def go(m, lab):
    sim = simulate(P, t[m], j[m], d[m], H)
    s0 = int(np.nonzero(sim["gexp"][:T - 1] > 0)[0][0]); sl = slice(s0, T - 1)
    g = sim["gross"][sl]; net = g - sim["cfix"][sl] - COEF * sim["crng"][sl]; fu = sim["fund"][sl]
    hedge = np.zeros(T); hedge[:-1] = sim["bexp"][:-1] * P["btcp"][1:] + sim["netexp"][:-1] * P["ew_residp"][1:]
    h = hedge[sl]; x1 = P["btcp"][1:][sl.start:sl.stop]; x2 = P["ewp"][1:][sl.start:sl.stop]
    o = dict(n=int(m.sum()), ann=float(net.mean() * ANN), t=resid_t(net - h, [x1, x2], H), t_gross=resid_t(g - h, [x1, x2], H), t_fund=resid_t(net + fu - h, [x1, x2], H),
             ann_fund=float((net + fu).mean() * ANN))
    OUTJ[lab] = o
    print("%-14s n %3d ann %.3f +fund %.3f t %.2f t_gross %.2f t_fund %.2f" % (lab, o["n"], o["ann"], o["ann_fund"], o["t"], o["t_gross"], o["t_fund"]))
for y in range(2020, 2027):
    go(E.year.values != y, "去 %d" % y)
o = np.argsort(E.t.values)
half = np.zeros(len(t), bool); half[o[:len(t) // 2]] = True
go(half, "前半事件"); go(~half, "後半事件")
json.dump(OUTJ, open(os.path.join(OUT, "rb_loyo.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("split at", ts(E.t.values[o[len(t) // 2]]))
