# -*- coding: utf-8 -*-
import os, json, time, sys
from rb_common import *
from rb_lib import *
from rb_events import per_event_table, MIGR
import pandas as pd

set_idle()
P = load_panel(big=("cl", "qv", "ret", "retp", "rng"))
prep_fund(P)
T = int(P["T"]); N = int(P["N"]); syms = [str(s) for s in P["syms"]]
fh, lh = P["fh"], P["lh"]
em, dead = entry_max(P)
t, j, fd = l_candidates(P)
k = keep_entry(P, t, j)
t, j, fd = t[k], j[k], fd[k]
d = -np.ones(len(t))
H = 168
OUTJ = {}
E = pd.read_csv(os.path.join(OUT, "rb_L_unit_events.csv"))
assert len(E) == len(t) and (E.t.values == t).all()
hrs_all = pd.to_datetime(H0 + np.arange(T, dtype=np.int64) * HOUR, unit="ms", utc=True)


def stats_ext(sim, s0=None, mode="std", coef=COEF, with_fund=False):
    if s0 is None:
        s0 = int(np.nonzero(sim["gexp"][:T - 1] > 0)[0][0])
    sl = slice(s0, T - 1)
    g = sim["gross"][sl]
    net = g - sim["cfix"][sl] - coef * sim["crng"][sl]
    if with_fund:
        net = net + sim["fund"][sl]; g = g + sim["fund"][sl]
    btcp, ewp, ewrp = P["btcp"], P["ewp"], P["ew_residp"]
    hedge = np.zeros(T)
    if mode in ("std", "noreg"):
        hedge[:-1] = sim["bexp"][:-1] * btcp[1:] + sim["netexp"][:-1] * ewrp[1:]
    elif mode == "btc_only":
        hedge[:-1] = sim["bexp"][:-1] * btcp[1:]
    h = hedge[sl]
    x1 = btcp[1:][sl.start:sl.stop]; x2 = ewp[1:][sl.start:sl.stop]
    if mode in ("std", "btc_only"):
        tn, tg = resid_t(net - h, [x1, x2], H), resid_t(g - h, [x1, x2], H)
    else:
        tn, tg = nw_t(net - h, H), nw_t(g - h, H)
    return dict(ann=float(net.mean() * ANN), ann_gross=float(g.mean() * ANN), t=tn, t_gross=tg, sharpe=float(net.mean() / net.std(ddof=1) * np.sqrt(ANN)),
                maxdd=maxdd(net), ann_hedged=float((net - h).mean() * ANN)), net


base = simulate(P, t, j, d, H)
s0 = int(np.nonzero(base["gexp"][:T - 1] > 0)[0][0])
st0, net0 = stats_ext(base)
print("base", {k_: round(v, 4) for k_, v in st0.items()})
OUTJ["base"] = st0

x = E.h.values; xn = E.hnet.values
OUTJ["sign"] = dict(n=len(x), frac_h_neg=float((x < 0).mean()), frac_hnet_neg=float((xn < 0).mean()), median_h=float(np.median(x)), median_hnet=float(np.median(xn)),
                    mean_h=float(x.mean()), mean_hnet=float(xn.mean()), frac_raw_neg=float((E.raw < 0).mean()), median_raw=float(E.raw.median()),
                    frac_bh_neg=float((E.bh < 0).mean()), median_bh=float(E.bh.median()))
print("sign", OUTJ["sign"])
rng = np.random.default_rng(99)
B = P["B"]; U = P["U"]
fr_b, med_b, mean_b, fr_a, med_a, mean_a = [], [], [], [], [], []
for r in range(60):
    tb, jb = [], []
    for i in range(len(t)):
        dd = int(t[i]) // 24
        mem = np.nonzero(U[dd])[0]
        mem = mem[(mem != j[i]) & (em[mem] >= t[i]) & ((t[i] - fh[mem]) >= 90 * 24)]
        if len(mem):
            tb.append(t[i]); jb.append(int(rng.choice(mem)))
    Eb = per_event_table(P, np.array(tb), np.array(jb), -np.ones(len(tb)), H)
    fr_b.append(float((Eb.h < 0).mean())); med_b.append(float(Eb.h.median())); mean_b.append(float(Eb.h.mean()))
    ta, ja = [], []
    for i in range(len(t)):
        jj = j[i]; a0 = int(fh[jj])
        kmax = min(83, (int(em[jj]) - a0 - 24) // 24)
        if kmax < 7:
            continue
        ta.append(a0 + 24 + 24 * int(rng.integers(7, kmax + 1))); ja.append(jj)
    Ea = per_event_table(P, np.array(ta), np.array(ja), -np.ones(len(ta)), H)
    fr_a.append(float((Ea.h < 0).mean())); med_a.append(float(Ea.h.median())); mean_a.append(float(Ea.h.mean()))
OUTJ["sign_null"] = dict(b_frac_neg_mean=float(np.mean(fr_b)), b_frac_neg_sd=float(np.std(fr_b, ddof=1)), b_median_mean=float(np.mean(med_b)), b_median_sd=float(np.std(med_b, ddof=1)),
                         b_mean_mean=float(np.mean(mean_b)), b_mean_sd=float(np.std(mean_b, ddof=1)),
                         a_frac_neg_mean=float(np.mean(fr_a)), a_frac_neg_sd=float(np.std(fr_a, ddof=1)), a_median_mean=float(np.mean(med_a)), a_median_sd=float(np.std(med_a, ddof=1)),
                         a_mean_mean=float(np.mean(mean_a)), a_mean_sd=float(np.std(mean_a, ddof=1)))
print("sign_null", {k_: round(v, 4) for k_, v in OUTJ["sign_null"].items()})

def cluster_boot(vals, cl, nb=10000, seed=5):
    r_ = np.random.default_rng(seed)
    u, inv = np.unique(cl, return_inverse=True)
    sums = np.bincount(inv, weights=vals); cnts = np.bincount(inv)
    m = []
    for _ in range(nb):
        s = r_.integers(0, len(u), len(u))
        m.append(sums[s].sum() / cnts[s].sum())
    m = np.array(m)
    return dict(mean=float(vals.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)), p_le0=float((m <= 0).mean()), n_clusters=int(len(u)),
                se=float(m.std(ddof=1)), t=float(vals.mean() / m.std(ddof=1)))


OUTJ["boot_month"] = {"h": cluster_boot(E.h.values, E.month.values), "hnet": cluster_boot(E.hnet.values, E.month.values),
                      "hnet_fund": cluster_boot((E.hnet + E.fund).values, E.month.values), "hnet_bh": cluster_boot(E.hnet_bh.values, E.month.values),
                      "hnet_bh_fund": cluster_boot((E.hnet_bh + E.fund_bh).values, E.month.values)}
q = pd.to_datetime(E.month).dt.to_period("Q").astype(str).values
OUTJ["boot_quarter"] = {"h": cluster_boot(E.h.values, q), "hnet": cluster_boot(E.hnet.values, q), "hnet_fund": cluster_boot((E.hnet + E.fund).values, q)}
for kk, v in OUTJ["boot_month"].items():
    print("boot_month", kk, {k_: round(v_, 4) for k_, v_ in v.items()})
for kk, v in OUTJ["boot_quarter"].items():
    print("boot_quarter", kk, {k_: round(v_, 4) for k_, v_ in v.items()})

ret = P["ret"]; btc_r = ret[:, int(P["bi"])].astype(float)


def beta_post(a, jj, n):
    rows = np.arange(a + 1, min(a + 1 + n, int(lh[jj]) + 1))
    y = ret[rows, jj].astype(float); xx = btc_r[rows]
    m = np.isfinite(y) & np.isfinite(xx)
    if m.sum() < 48:
        return np.nan
    return float(np.cov(y[m], xx[m], ddof=0)[0, 1] / xx[m].var())


bp30 = np.array([beta_post(int(t[i]), int(j[i]), 720) for i in range(len(t))])
bp7 = np.array([beta_post(int(t[i]), int(j[i]), 168) for i in range(len(t))])
OUTJ["beta_post"] = dict(b30_median=float(np.nanmedian(bp30)), b30_mean=float(np.nanmean(bp30)), b30_q=[float(x_) for x_ in np.nanpercentile(bp30, [10, 25, 75, 90])],
                         b7_median=float(np.nanmedian(bp7)), b7_mean=float(np.nanmean(bp7)))
print("beta_post", OUTJ["beta_post"])
bs = {}
for name, bv in (("b0", np.zeros(len(t))), ("b0.5", np.full(len(t), 0.5)), ("b1(登記)", np.ones(len(t))), ("b1.5", np.full(len(t), 1.5)), ("b2", np.full(len(t), 2.0)),
                 ("事後30天β", np.nan_to_num(bp30, nan=1.0)), ("持有期間β(樣本內)", np.nan_to_num(bp7, nan=1.0))):
    s_ = simulate(P, t, j, d, H, beta=bv)
    for mode in ("std", "noreg"):
        st, _ = stats_ext(s_, s0=s0, mode=mode)
        bs["%s|%s" % (name, mode)] = st
for mode in ("btc_only", "none"):
    st, _ = stats_ext(base, s0=s0, mode=mode)
    bs["b1|%s" % mode] = st
OUTJ["beta_sens"] = bs
for kk, v in bs.items():
    print("beta", kk, "t %.2f t_gross %.2f ann_hedged %.3f" % (v["t"], v["t_gross"], v["ann_hedged"]))
sl = slice(s0, T - 1)
hedge = np.zeros(T); hedge[:-1] = base["bexp"][:-1] * P["btcp"][1:] + base["netexp"][:-1] * P["ew_residp"][1:]
y = net0 - hedge[sl]
X = np.column_stack([np.ones(len(y)), P["btcp"][1:][sl.start:sl.stop], P["ewp"][1:][sl.start:sl.stop]])
bb, *_ = np.linalg.lstsq(X, y, rcond=None)
OUTJ["insample_coef"] = dict(const_ann=float(bb[0] * ANN), b_btc=float(bb[1]), b_ew=float(bb[2]))
print("insample coef", OUTJ["insample_coef"])

order = np.argsort(E.h.values)
tr = {}
for pct in (0.01, 0.05):
    m_ = int(round(pct * len(t)))
    worst = set(order[:m_]); best = set(order[-m_:])
    for name, drop in (("去最差%g%%" % (pct * 100), worst), ("去最好%g%%" % (pct * 100), best), ("兩端各去%g%%" % (pct * 100), worst | best)):
        kk_ = np.array([i not in drop for i in range(len(t))])
        s_ = simulate(P, t[kk_], j[kk_], d[kk_], H)
        st, _ = stats_ext(s_, s0=s0)
        st_f, _ = stats_ext(s_, s0=s0, with_fund=True)
        st["ann_net_fund"] = st_f["ann"]; st["n"] = int(kk_.sum())
        tr[name] = st
OUTJ["trim"] = tr
for kk, v in tr.items():
    print("trim", kk, "n %d ann %.3f t %.2f t_gross %.2f maxdd %.2f ann+fund %.3f" % (v["n"], v["ann"], v["t"], v["t_gross"], v["maxdd"], v["ann_net_fund"]))
sl_res = {}
for name, kw in (("CW(登記)", dict(wmode="cw")), ("BH 不停損", dict(wmode="bh")), ("BH 停損 −100%", dict(wmode="bh", cap=1.0)), ("BH 停損 −50%", dict(wmode="bh", cap=0.5)),
                 ("BH 停損 −25%", dict(wmode="bh", cap=0.25))):
    s_ = simulate(P, t, j, d, H, **kw)
    st, nn = stats_ext(s_, s0=s0)
    st_f, nf = stats_ext(s_, s0=s0, with_fund=True)
    st["ann_net_fund"] = st_f["ann"]; st["t_fund"] = st_f["t"]; st["maxdd_fund"] = st_f["maxdd"]; st["sharpe_fund"] = st_f["sharpe"]
    st["n_stopped"] = int(sum(1 for e in s_["ev"] if e["stop"] is not None))
    st["worst_event_contrib"] = float(min(e["gross"] for e in s_["ev"]))
    st["worst_hour"] = float(nn.min())
    sl_res[name] = st
OUTJ["stops"] = sl_res
for kk, v in sl_res.items():
    print("stop", kk, "ann %.3f t %.2f t_g %.2f maxdd %.2f | +fund ann %.3f t %.2f maxdd %.2f sharpe %.2f | stopped %d worst ev %.3f worst hr %.3f" % (
        v["ann"], v["t"], v["t_gross"], v["maxdd"], v["ann_net_fund"], v["t_fund"], v["maxdd_fund"], v["sharpe_fund"], v["n_stopped"], v["worst_event_contrib"], v["worst_hour"]))

eq = np.cumprod(1 + net0); pk = np.maximum.accumulate(eq); dd_ = 1 - eq / pk
tr_i = int(np.argmax(dd_)); pk_i = int(np.argmax(eq[:tr_i + 1]))
r_pk, r_tr = s0 + pk_i, s0 + tr_i
contrib = []
for e in base["ev"]:
    a, b_ = e["t"], e["b"]
    lo_, hi_ = max(a, r_pk + 1), min(b_, r_tr)
    if lo_ > hi_:
        continue
    rows = np.arange(lo_, hi_ + 1)
    w = e["d"] / np.maximum(base["n"][rows], 10)
    c = float((w * np.nan_to_num(P["retp"][rows + 1, e["j"]].astype(float))).sum())
    contrib.append((syms[e["j"]], ts(a), c))
contrib.sort(key=lambda z: z[2])
cum_net = float(eq[tr_i] / eq[pk_i] - 1)
OUTJ["mdd"] = dict(peak=ts(r_pk), trough=ts(r_tr), dd=float(dd_[tr_i]), n_events=len(contrib), worst=contrib[:10], sum_gross=float(sum(c for *_, c in contrib)),
                   cum_net=cum_net)
print("MDD", OUTJ["mdd"]["peak"], "->", OUTJ["mdd"]["trough"], "dd %.3f" % OUTJ["mdd"]["dd"], "events", len(contrib), "sum gross contrib %.3f" % OUTJ["mdd"]["sum_gross"])
for c in contrib[:10]:
    print("   ", c)
eqs = pd.Series(eq, index=hrs_all[s0:T - 1])
ddm = (1 - eqs / eqs.cummax())
ev_c = sorted([(syms[e["j"]], ts(e["t"]), e["gross"]) for e in base["ev"]], key=lambda z: z[2])
OUTJ["single_event"] = dict(worst=ev_c[:8], best=ev_c[-8:], worst_hour=float(net0.min()), worst_hour_time=ts(s0 + int(np.argmin(net0))),
                            best_hour=float(net0.max()))
print("single worst", ev_c[:8]); print("single best", ev_c[-8:])
print("worst hour", OUTJ["single_event"]["worst_hour"], OUTJ["single_event"]["worst_hour_time"])

ev_df = pd.DataFrame([dict(sym=syms[e["j"]], t=e["t"], gross=e["gross"], cost=e["cost_fix"] + COEF * e["cost_rng"], fund=e["fund"]) for e in base["ev"]])
ev_df["year"] = pd.to_datetime(H0 + ev_df.t.values.astype(np.int64) * HOUR, unit="ms", utc=True).year
by = ev_df.groupby("year").agg(n=("t", "size"), gross=("gross", "sum"), cost=("cost", "sum"), fund=("fund", "sum"))
by["net"] = by.gross - by.cost
by["net_fund"] = by.net + by.fund
tot = by.sum()
by["share_net"] = by.net / tot.net
by["share_net_fund"] = by.net_fund / tot.net_fund
OUTJ["by_year_contrib"] = by.reset_index().to_dict(orient="records")
print(by.round(3).to_string())
yrs = hrs_all[s0:T - 1].year.values
yr_stats = {}
for y_ in sorted(set(yrs)):
    m_ = yrs == y_
    hh = hedge[sl][m_]
    yr_stats[int(y_)] = dict(ann=float(net0[m_].mean() * ANN), ann_hedged=float((net0[m_] - hh).mean() * ANN), t_hedged=nw_t(net0[m_] - hh, H))
OUTJ["by_year_hedged"] = yr_stats
print("by year hedged", {k_: {kk: round(vv, 3) for kk, vv in v.items()} for k_, v in yr_stats.items()})
k25 = E.year.values != 2025
s_ = simulate(P, t[k25], j[k25], d[k25], H)
st, _ = stats_ext(s_, s0=s0)
st_f, _ = stats_ext(s_, s0=s0, with_fund=True)
st["ann_net_fund"] = st_f["ann"]
OUTJ["ex2025"] = st
print("ex 2025", {k_: round(v, 4) for k_, v in st.items()})
E["up"] = E.btc30 > 0
E["bp30"] = bp30; E["bp7"] = bp7
g = E.groupby("up").agg(n=("h", "size"), raw=("raw", "mean"), hedge_btc=("hedge_btc", "mean"), hedge_ew=("hedge_ew", "mean"), h=("h", "mean"), hnet=("hnet", "mean"),
                        btc_sum=("btc_sum", "mean"), ew_sum=("ew_sum", "mean"), bp30=("bp30", "median"), bp7=("bp7", "median"), fund=("fund", "mean"),
                        med_h=("h", "median"), frac_neg=("h", lambda s: float((s < 0).mean())))
OUTJ["btc_regime_events"] = g.reset_index().to_dict(orient="records")
print(g.round(4).to_string())
E["h_bp7"] = E.raw - (-1) * E.btc_sum * np.nan_to_num(E.bp7, nan=1.0) - E.hedge_ew
print("h with in-hold beta by regime", E.groupby("up").h_bp7.mean().round(4).to_dict())
OUTJ["btc_regime_h_bp7"] = E.groupby("up").h_bp7.mean().to_dict()
by_cls = E.groupby("cls").agg(n=("h", "size"), h=("h", "mean"), hnet=("hnet", "mean"), med=("h", "median")).reset_index().to_dict(orient="records")
OUTJ["by_cls"] = by_cls
kc = (E.cls.values == "new")
s_ = simulate(P, t[kc], j[kc], d[kc], H)
st, _ = stats_ext(s_, s0=s0)
OUTJ["ex_migr"] = st
print("ex migr/relist", {k_: round(v, 4) for k_, v in st.items()})
E.to_csv(os.path.join(OUT, "rb_L_unit_events2.csv"), index=False)
json.dump(OUTJ, open(os.path.join(OUT, "rb_tests.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
print("done")
