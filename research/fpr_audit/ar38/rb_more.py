# -*- coding: utf-8 -*-
import os, json
from rb_common import *
from rb_lib import *
from rb_events import per_event_table
import pandas as pd

set_idle()
P = load_panel(big=("cl", "qv", "ret", "retp", "rng"))
prep_fund(P)
T = int(P["T"]); syms = [str(s) for s in P["syms"]]
fh, lh = P["fh"], P["lh"]
em, dead = entry_max(P)
E = pd.read_csv(os.path.join(OUT, "rb_L_unit_events2.csv"))
t, j = E.t.values.astype(np.int64), E.j.values.astype(np.int64)
d = -np.ones(len(t)); H = 168
OUTJ = {}
hrs = pd.to_datetime(H0 + np.arange(T, dtype=np.int64) * HOUR, unit="ms", utc=True)


def port(mask, label, s0=None):
    sim = simulate(P, t[mask], j[mask], d[mask], H)
    if s0 is None:
        s0 = int(np.nonzero(sim["gexp"][:T - 1] > 0)[0][0])
    sl = slice(s0, T - 1)
    g = sim["gross"][sl]; net = g - sim["cfix"][sl] - COEF * sim["crng"][sl]; fu = sim["fund"][sl]
    hedge = np.zeros(T); hedge[:-1] = sim["bexp"][:-1] * P["btcp"][1:] + sim["netexp"][:-1] * P["ew_residp"][1:]
    h = hedge[sl]
    x1 = P["btcp"][1:][sl.start:sl.stop]; x2 = P["ewp"][1:][sl.start:sl.stop]
    out = dict(label=label, n=int(mask.sum()), first=ts(s0), ann=float(net.mean() * ANN), ann_fund=float((net + fu).mean() * ANN),
               ann_hedged=float((net - h).mean() * ANN), ann_hedged_fund=float((net + fu - h).mean() * ANN),
               t=resid_t(net - h, [x1, x2], H), t_gross=resid_t(g - h, [x1, x2], H), t_fund=resid_t(net + fu - h, [x1, x2], H),
               sharpe_fund=float((net + fu).mean() / (net + fu).std(ddof=1) * np.sqrt(ANN)), maxdd=maxdd(net), maxdd_fund=maxdd(net + fu))
    yrs = hrs[sl].year.values
    by = {}
    for y in sorted(set(yrs)):
        m = yrs == y
        by[int(y)] = dict(ann=float(net[m].mean() * ANN), ann_fund=float((net[m] + fu[m]).mean() * ANN), ann_hedged=float((net[m] - h[m]).mean() * ANN),
                          ann_hedged_fund=float((net[m] + fu[m] - h[m]).mean() * ANN), t_hedged_fund=nw_t(net[m] + fu[m] - h[m], H))
    out["by_year"] = by
    return out


allm = np.ones(len(t), bool)
for lab, m in (("全部", allm), ("2021~2026(去 2020)", E.year.values >= 2021), ("2023~2026", E.year.values >= 2023), ("2024~2026", E.year.values >= 2024),
               ("2025~2026", E.year.values >= 2025), ("2020~2024", E.year.values <= 2024)):
    o = port(m, lab)
    OUTJ[lab] = o
    print("%-18s n %3d ann %.3f +fund %.3f | hedged %.3f hedged+fund %.3f | t %.2f t_gross %.2f t_fund %.2f | sharpe_fund %.2f maxdd %.2f/%.2f" % (
        lab, o["n"], o["ann"], o["ann_fund"], o["ann_hedged"], o["ann_hedged_fund"], o["t"], o["t_gross"], o["t_fund"], o["sharpe_fund"], o["maxdd"], o["maxdd_fund"]))
print("by year (全部):")
for y, v in OUTJ["全部"]["by_year"].items():
    print("  %d ann %.3f +fund %.3f hedged %.3f hedged+fund %.3f (t %.2f)" % (y, v["ann"], v["ann_fund"], v["ann_hedged"], v["ann_hedged_fund"], v["t_hedged_fund"]))
yrf = (E.t.values / 8760.0) + 2020.0
for col in ("h", "hnet", "hnet_fund"):
    yv = E.h.values if col == "h" else (E.hnet.values if col == "hnet" else (E.hnet + E.fund).values)
    X = np.column_stack([np.ones(len(yv)), yrf - 2023])
    b, *_ = np.linalg.lstsq(X, yv, rcond=None)
    e = yv - X @ b
    u, inv = np.unique(E.month.values, return_inverse=True)
    G = np.zeros((len(u), 2)); np.add.at(G, inv, X * e[:, None])
    iXX = np.linalg.inv(X.T @ X); V = iXX @ (G.T @ G) @ iXX
    OUTJ["trend_" + col] = dict(level_2023=float(b[0]), slope_per_year=float(b[1]), t_slope=float(b[1] / np.sqrt(V[1, 1])))
    print("trend", col, OUTJ["trend_" + col])
rng = np.random.default_rng(7)
u, inv = np.unique(E.month.values, return_inverse=True)
neg = (E.h.values < 0).astype(float)
sn, cn = np.bincount(inv, weights=neg), np.bincount(inv)
bs = []
for _ in range(10000):
    s = rng.integers(0, len(u), len(u)); bs.append(sn[s].sum() / cn[s].sum())
OUTJ["frac_neg_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
print("frac(h<0) %.3f month-cluster 95%% CI %s" % (neg.mean(), OUTJ["frac_neg_ci"]))
def trims(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    out = {}
    for p in (0.01, 0.05):
        k = int(round(p * n))
        out["both%g" % p] = float(x[k:n - k].mean()); out["exworst%g" % p] = float(x[k:].mean()); out["exbest%g" % p] = float(x[:n - k].mean())
    out["median"] = float(np.median(x)); out["mean"] = float(x.mean())
    return out


real_tr = trims(E.h.values)
B = P["B"]; U = P["U"]
na, nb = [], []
for r in range(40):
    ta, ja, tb, jb = [], [], [], []
    for i in range(len(t)):
        jj = j[i]; a0 = int(fh[jj])
        kmax = min(83, (int(em[jj]) - a0 - 24) // 24)
        if kmax >= 7:
            ta.append(a0 + 24 + 24 * int(rng.integers(7, kmax + 1))); ja.append(jj)
        dd = int(t[i]) // 24
        mem = np.nonzero(U[dd])[0]
        mem = mem[(mem != jj) & (em[mem] >= t[i]) & ((t[i] - fh[mem]) >= 90 * 24)]
        if len(mem):
            tb.append(t[i]); jb.append(int(rng.choice(mem)))
    na.append(trims(per_event_table(P, np.array(ta), np.array(ja), -np.ones(len(ta)), H).h.values))
    nb.append(trims(per_event_table(P, np.array(tb), np.array(jb), -np.ones(len(tb)), H).h.values))
NA, NB = pd.DataFrame(na), pd.DataFrame(nb)
tab = pd.DataFrame({"real": pd.Series(real_tr), "nullA_mean": NA.mean(), "nullA_sd": NA.std(ddof=1), "nullB_mean": NB.mean(), "nullB_sd": NB.std(ddof=1)})
tab["zA"] = (tab.real - tab.nullA_mean) / tab.nullA_sd; tab["zB"] = (tab.real - tab.nullB_mean) / tab.nullB_sd
print(tab.round(4).to_string())
OUTJ["trim_null"] = tab.reset_index().to_dict(orient="records")
json.dump(OUTJ, open(os.path.join(OUT, "rb_more.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
print("done")
