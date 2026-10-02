#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os, io, json, math, time, hashlib, uuid, argparse
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from datetime import datetime, timezone
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import equity_panel
from xs_lab import (target_weights, overlap, simulate, nw_t, max_drawdown, perf as _perf_x, alpha_beta as _alpha_beta_x,
                    resid_t, rolling_beta, rotation_index, rotate_signal, null_stats, threshold_interval,
                    _atomic_write_text, _atomic_write_json, _atomic_write_df, _pct, _num, _yn)

ANN = 252
COST = 0.0007
COST2X = 0.0014
Q = 0.2
MIN_NAMES = 10
CAP = 0.10
NW_LAG = 10
BETA_WIN, BETA_MIN = 90, 30
SEASON_DAYS = 365
VOL_WIN, VOL_MIN = 60, 40
Z_WIN, Z_MIN = 252, 20
N_MIN_EVENTS = 10
DELAY = 1
MIN_GAP = 60
GDELT_MIN_COVERAGE = 0.90
BLOCK_EVENTS = int(os.environ.get("EVENT_LAB_BLOCK", 4))
METHOD_VERSION = "event_lab-3"

PREREG = dict(n_runs=300, seed=777, delay=1, seasoned=True,
              panel_sha256="5ad92d19bd6e20f9a85db46b0574be4393eb7efabe5cd29a6190d65d200a5936",
              fnspid_raw_sha256="5d4c018036bd82ca821da71b7a9c0c7db3289642e0fc6f897ea69f4a0c5135c3",
              lm_sha256="8fc9dbfc2e66e0c1a99e8f03fb30f5e255f7bd401d33b63facd2c85a2d061729",
              gdelt_query_sha256=hashlib.sha256(json.dumps(equity_panel.GDELT_QUERY, sort_keys=True).encode("utf-8")).hexdigest())

FAMILIES = {
    "E1": dict(kind="event", grid=[dict(q=q, H=H) for q in (0.5, 1.0) for H in (20, 40, 60)], primary=dict(q=1.0, H=60), min_grid_pos=5,
               label="財報日反應後漂移"),
    "E2a": dict(kind="news", src="tone_fn", grid=[dict(L=L, H=H) for L in (1, 5, 20) for H in (1, 5, 20)], primary=dict(L=5, H=5), min_grid_pos=7,
                label="新聞語調(FNSPID 標題 × LM 字典)"),
    "E2b": dict(kind="news", src="tone_gd", grid=[dict(L=L, H=H) for L in (1, 5, 20) for H in (1, 5, 20)], primary=dict(L=5, H=5), min_grid_pos=7,
                label="新聞語調(GDELT)"),
    "E2p": dict(kind="price", grid=[dict(L=L, H=H) for L in (1, 5, 20) for H in (1, 5, 20)], primary=dict(L=5, H=5), min_grid_pos=7,
                label="價格對照(最近 L 日報酬的逐檔 z)", gated=False),
}
for _f, _s in FAMILIES.items():
    _s.setdefault("gated", True)
GATED = [f for f, s_ in FAMILIES.items() if s_["gated"]]


def cfg_id(fam, p):
    if FAMILIES[fam]["kind"] == "event":
        return "%s_q%g_H%d" % (fam, p["q"], p["H"])
    return "%s_L%d_H%d" % (fam, p["L"], p["H"])


def all_configs(fams=None):
    out = []
    for f, s in FAMILIES.items():
        if fams and f not in fams:
            continue
        for p in s["grid"]:
            out.append(dict(family=f, id=cfg_id(f, p), **p))
    return out


def primary_configs(fams=None):
    return [dict(family=f, id=cfg_id(f, s["primary"]), **s["primary"]) for f, s in FAMILIES.items() if not fams or f in fams]


def local_id(cid):
    return cid + "@local"


def control_id(fam, p):
    return cfg_id("E2p", dict(L=p["L"], H=p["H"]))


def _days_since(days, first_any):
    T, N = len(days), len(first_any)
    out = np.full((T, N), np.inf)
    for j, s in enumerate(first_any):
        if s:
            d0 = np.datetime64(str(s)[:10], "D")
            out[:, j] = (days - d0).astype("timedelta64[D]").astype(float)
    return out


def rolling_z(x, win=Z_WIN, min_periods=Z_MIN):
    X = pd.DataFrame(x)
    m = X.rolling(int(win), min_periods=int(min_periods)).mean()
    s = X.rolling(int(win), min_periods=int(min_periods)).std()
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (X - m) / s
    return np.where(np.isfinite(z.values) & (s.values > 0), z.values, np.nan)


def rolling_mean_L(z, L):
    if int(L) <= 1:
        return z.copy()
    return pd.DataFrame(z).rolling(int(L), min_periods=1).mean().values


def prepare(panel, seasoned=True, trade_only=False, delay=DELAY):
    close = panel["close"].astype(float)
    T, N = close.shape
    days = panel["days"]
    has = np.isfinite(close)
    ret = np.full(close.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret[1:] = np.where(has[1:] & has[:-1], close[1:] / close[:-1] - 1.0, np.nan)
    mc = panel["mkt_close"].astype(float)
    mkt = np.full(T, np.nan)
    mkt[1:] = mc[1:] / mc[:-1] - 1.0
    alive = has.copy()
    if seasoned:
        alive &= _days_since(days, list(panel["first_bar_any"])) >= SEASON_DAYS
    if trade_only:
        alive &= panel["trade"].astype(bool)[None, :]
    abn = ret - mkt[:, None]
    ev_j0, ev_d00 = panel["ev_j"].astype(int), panel["ev_d0"].astype(int)
    abn_sig = abn.copy()
    ok0 = (ev_d00 >= 0) & (ev_d00 < T)
    abn_sig[ev_d00[ok0], ev_j0[ok0]] = np.nan
    sig60 = pd.DataFrame(abn_sig).rolling(VOL_WIN, min_periods=VOL_MIN).std().values
    sigma_prev = np.full(abn.shape, np.nan)
    sigma_prev[2:] = sig60[:-2]
    cnt = alive.sum(axis=1)
    ew = np.where(cnt > 0, np.where(alive, np.nan_to_num(ret, nan=0.0), 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan)
    ev_j, ev_d0 = panel["ev_j"].astype(int), panel["ev_d0"].astype(int)
    ev_t = np.array([str(s) for s in panel["ev_timing"]], dtype=object)
    ok = (ev_d0 >= 0) & (ev_d0 < T - 1)
    sear = np.full(len(ev_j), np.nan)
    for i in np.where(ok)[0]:
        j, d = ev_j[i], ev_d0[i]
        if alive[d, j] and np.isfinite(abn[d, j]) and np.isfinite(sigma_prev[d, j]) and sigma_prev[d, j] > 0:
            sear[i] = abn[d, j] / sigma_prev[d, j]
    valid = np.isfinite(sear)
    nxt_all = np.full(len(ev_j), T, dtype=np.int64)
    for j in np.unique(ev_j):
        I = np.where(ev_j == j)[0]
        I = I[np.argsort(ev_d0[I], kind="stable")]
        nxt_all[I[:-1]] = ev_d0[I[1:]]
    hi_lo = np.where(np.isfinite(panel["high"]) & np.isfinite(panel["low"]) & has, (panel["high"] - panel["low"]) / close, np.nan)
    b_ew = rolling_beta(ew[:, None], mkt, BETA_WIN, BETA_MIN)[:, 0]
    ew_resid = np.full(T, np.nan)
    ew_resid[1:] = ew[1:] - b_ew[:-1] * mkt[1:]
    return dict(days=days, symbols=np.array([str(s) for s in panel["symbols"]], dtype=object), close=close, ret=ret, mkt=mkt, alive=alive,
                abn=abn, sigma_prev=sigma_prev, ew=ew, ew_resid=ew_resid, rbeta=rolling_beta(ret, mkt, BETA_WIN, BETA_MIN), range_=hi_lo,
                ev_j=ev_j[valid], ev_d0=ev_d0[valid], ev_timing=ev_t[valid], sear=sear[valid], ev_next=nxt_all[valid], n_events_raw=int(len(ev_j)),
                tone_fn=panel["tone_fn"].astype(float), tone_gd=panel["tone_gd"].astype(float), n_fn=panel["n_fn"].astype(float),
                trade=panel["trade"].astype(bool), seasoned=bool(seasoned), trade_only=bool(trade_only), delay=int(delay),
                cik=panel.get("cik"))


def event_target_weights(ev_j, ev_d0, sear, q, H, T, N, n_min=N_MIN_EVENTS, ev_next=None, delay=DELAY):
    S = np.zeros((T, N))
    cnt = np.zeros(T)
    nxt = [None] * len(ev_j) if ev_next is None else ev_next
    for j, d, s, nx in zip(ev_j, ev_d0, sear, nxt):
        if not np.isfinite(s) or abs(s) < q:
            continue
        a, b = int(d), min(int(d) + int(H), T)
        if nx is not None:
            b = min(b, int(nx) - 1 - int(delay))
        if b <= a:
            continue
        S[a:b, j] += np.sign(s)
        cnt[a:b] += 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        W = np.where(cnt[:, None] > 0, S / np.maximum(cnt, float(n_min))[:, None], 0.0)
    return W


def cap_weights(w, cap=CAP):
    out = w.copy()
    for sign in (1, -1):
        side = (np.sign(out) == sign)
        k = side.sum(axis=1)
        tot = np.where(k > 0, np.minimum(0.5, cap * k), 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            per = np.where(k > 0, tot / np.maximum(k, 1), 0.0)
        out = np.where(side, sign * per[:, None], out)
    return out


def news_signal(prep, src, L):
    tone = prep[src]
    z = rolling_z(tone)
    return rolling_mean_L(z, L)


def price_signal(prep, L):
    c = prep["close"]
    L = int(L)
    r = np.full(c.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[L:] = c[L:] / c[:-L] - 1.0
    return rolling_z(np.where(np.isfinite(r), r, np.nan))


def family_signal(prep, fam, L):
    if FAMILIES[fam]["kind"] == "news":
        return news_signal(prep, FAMILIES[fam]["src"], L)
    return price_signal(prep, L)


def news_target_weights(sig, alive):
    return cap_weights(target_weights(sig, alive, q=Q, min_names=MIN_NAMES))


def exec_weights(W_target, alive, delay):
    W = np.zeros_like(W_target)
    if delay <= 0:
        W[:] = W_target
    else:
        W[delay:] = W_target[:-delay]
    return np.where(alive, W, 0.0)


def build_weights(prep, fam, p, delay=None, sig=None, sear=None):
    delay = prep["delay"] if delay is None else int(delay)
    T, N = prep["ret"].shape
    if FAMILIES[fam]["kind"] == "event":
        s = prep["sear"] if sear is None else sear
        tw = event_target_weights(prep["ev_j"], prep["ev_d0"], s, p["q"], p["H"], T, N, ev_next=prep.get("ev_next"), delay=delay)
    else:
        if sig is None:
            sig = family_signal(prep, fam, p["L"])
        tw = overlap(news_target_weights(sig, prep["alive"]), p["H"])
    return exec_weights(tw, prep["alive"], delay)


def active_slice(W):
    g = np.abs(W[:-1]).sum(axis=1) > 0
    if not g.any():
        return None
    return slice(int(np.argmax(g)), None)


def hedge_series(W, prep):
    bp = np.einsum("ij,ij->i", W[:-1], prep["rbeta"][:-1])
    h = bp * np.nan_to_num(prep["mkt"][1:], nan=0.0)
    if prep.get("ew_resid") is not None:
        net = W[:-1].sum(axis=1)
        h = h + net * np.nan_to_num(prep["ew_resid"][1:], nan=0.0)
    return h, bp


def resid_t2(y, x1, x2, lag=NW_LAG):
    y, x1, x2 = np.asarray(y, dtype=float), np.asarray(x1, dtype=float), np.asarray(x2, dtype=float)
    m = np.isfinite(y) & np.isfinite(x1) & np.isfinite(x2)
    if m.sum() < 30:
        return resid_t(y, x1)
    Y, X = y[m], np.column_stack([np.ones(m.sum()), x1[m], x2[m]])
    try:
        b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    except Exception:
        return resid_t(y, x1)
    return nw_t(Y - X[:, 1:] @ b[1:], lag)


def stat_t(series, hedge, mkt, ew=None):
    if ew is None:
        return resid_t(series - hedge, mkt)
    return resid_t2(series - hedge, mkt, ew)


def perf(x):
    return _perf_x(x, ann=ANN)


def alpha_beta(y, x):
    return _alpha_beta_x(y, x, ann=ANN)


def range_cost(W, prep, frac):
    r = np.nan_to_num(prep["ret"], nan=0.0)
    drift = np.zeros_like(W)
    drift[1:] = W[:-1] * (1.0 + r[1:])
    dW = np.abs(W - drift)[:-1]
    rg = np.nan_to_num(prep["range_"][:-1], nan=0.0002 / max(frac, 1e-9))
    return np.einsum("ij,ij->i", dW, rg * frac)


def _year_table(days, x):
    df = pd.DataFrame(dict(y=pd.to_datetime(days).year, x=x))
    g = df.groupby("y")["x"]
    return {int(y): dict(ann=float(v.mean() * ANN), n=int(len(v)), t=float(nw_t(v.values))) for y, v in g}


def evaluate(prep, fam, p, cost=COST, delay=None, sig=None, sear=None, with_contrib=False):
    W = build_weights(prep, fam, p, delay=delay, sig=sig, sear=sear)
    sl = active_slice(W)
    out = dict(family=fam, id=cfg_id(fam, p), active=sl is not None, **{k: p[k] for k in ("q", "H", "L") if k in p})
    if sl is None:
        return out
    zeros = np.zeros_like(prep["ret"])
    sim = simulate(W, prep["ret"], zeros, cost=cost)
    hedge, bp = hedge_series(W, prep)
    mkt = prep["mkt"][1:]
    ew = prep["ew"][1:]
    days = prep["days"][1:]
    net, gross, c = sim["net"][sl], sim["gross"][sl], sim["cost"][sl]
    h, m, e, d = hedge[sl], mkt[sl], ew[sl], days[sl]
    pf = perf(net)
    n = len(net)
    half = n // 2
    a_m, b_m, _ = alpha_beta(net, m)
    a_e, b_e, _ = alpha_beta(net, e)
    out.update(t_stat=stat_t(net, h, m, e), t_plain=nw_t(net), t_gross=stat_t(gross, h, m, e), t_stat_spy_only=stat_t(net, h, m), ann_ret=pf["ann_ret"], ann_vol=pf["ann_vol"], sharpe=pf["sharpe"], maxdd=pf["maxdd"],
               n_days=n, first_day=str(d[0]) if len(d) else None, last_day=str(d[-1]) if len(d) else None,
               half1_ann=float(net[:half].mean() * ANN) if half > 0 else 0.0, half2_ann=float(net[half:].mean() * ANN) if half > 0 else 0.0,
               half_split_day=str(d[half]) if half < n else None,
               alpha_mkt=a_m, beta_mkt=b_m, alpha_ew=a_e, beta_ew=b_e,
               ann_gross=float(gross.mean() * ANN), ann_cost=float(c.mean() * ANN),
               ann_ret_cost2x=float((gross - 2.0 * c).mean() * ANN), ann_ret_cost3x=float((gross - 3.0 * c).mean() * ANN),
               t_cost2x=stat_t(gross - 2.0 * c, h, m, e),
               ann_hedged=float((net - h).mean() * ANN), beta_exante=float(np.mean(bp[sl])),
               turnover_ann=float(sim["turn"][sl].mean() * ANN), gross_exposure=float(sim["gross_exposure"][sl].mean()),
               net_exposure=float((sim["long_gross"][sl] - sim["short_gross"][sl]).mean()),
               long_ann=float(sim["long_price"][sl].mean() * ANN), short_ann=float(sim["short_price"][sl].mean() * ANN),
               days_in_market=float((sim["gross_exposure"][sl] > 0).mean()),
               by_year=_year_table(d, net))
    for frac in (0.005, 0.01):
        rc = range_cost(W, prep, frac)[sl]
        out["ann_ret_range%.1f" % (frac * 100)] = float((gross - c - rc).mean() * ANN)
    if with_contrib:
        r = np.nan_to_num(prep["ret"], nan=0.0)
        contrib = (W[:-1] * r[1:])[sl].sum(axis=0)
        out["contrib_by_symbol"] = {str(s): float(v) for s, v in zip(prep["symbols"], contrib)}
        out["net_series"] = net
        out["days_series"] = d
        out["W"] = W
    return out


def ex_top_k(prep, fam, p, k=5, cost=COST):
    base = evaluate(prep, fam, p, cost=cost, with_contrib=True)
    if not base.get("active"):
        return dict(active=False)
    cb = base["contrib_by_symbol"]
    top = sorted(cb, key=lambda s: cb[s], reverse=True)[:k]
    idx = [list(prep["symbols"]).index(s) for s in top]
    if FAMILIES[fam]["kind"] == "event":
        sear = prep["sear"].copy()
        sear[np.isin(prep["ev_j"], idx)] = np.nan
        r = evaluate(prep, fam, p, cost=cost, sear=sear)
    else:
        sig = family_signal(prep, fam, p["L"])
        sig[:, idx] = np.nan
        r = evaluate(prep, fam, p, cost=cost, sig=sig)
    return dict(active=r.get("active", False), removed=top, ann_ret=r.get("ann_ret"), t_stat=r.get("t_stat"), sharpe=r.get("sharpe"))


def permute_events(prep, rng, block=None):
    s = prep["sear"].copy()
    d0 = prep["ev_d0"]
    for j in np.unique(prep["ev_j"]):
        I = np.where(prep["ev_j"] == j)[0]
        if len(I) < 2:
            continue
        I = I[np.argsort(d0[I], kind="stable")]
        groups = [I] if not block else [I[b0:b0 + int(block)] for b0 in range(0, len(I), int(block))]
        for G in groups:
            if len(G) > 1:
                s[G] = prep["sear"][G][rng.permutation(len(G))]
    return s


def null_stat(W, prep, s0, cost=COST):
    r = np.nan_to_num(prep["ret"], nan=0.0)
    gross = np.einsum("ij,ij->i", W[:-1], r[1:])
    drift = np.zeros_like(W)
    drift[1:] = W[:-1] * (1.0 + r[1:])
    net = gross - cost * np.abs(W - drift).sum(axis=1)[:-1]
    hedge, _ = hedge_series(W, prep)
    m, e = prep["mkt"][1:][s0:], prep["ew"][1:][s0:]
    return stat_t(net[s0:], hedge[s0:], m, e), stat_t(gross[s0:], hedge[s0:], m, e)


def gross_id(cid):
    return cid + "#gross"


def run_null(prep, configs, n_runs, seed, start_index, log=None):
    rng = np.random.default_rng(int(seed))
    sigs, idxs = {}, {}
    for c in configs:
        if FAMILIES[c["family"]]["kind"] != "event":
            k = (c["family"], c["L"])
            if k not in sigs:
                sigs[k] = family_signal(prep, c["family"], c["L"])
                idxs[k] = rotation_index(sigs[k])
    out = {}
    keys = []
    for c in configs:
        keys.append(c["id"])
        if FAMILIES[c["family"]]["kind"] == "event":
            keys.append(local_id(c["id"]))
    for k in keys:
        out[k] = []
        out[gross_id(k)] = []

    def _put(k, pair):
        out[k].append(pair[0])
        out[gross_id(k)].append(pair[1])
    t0 = time.time()
    for run in range(int(n_runs)):
        u = rng.random()
        sear_g = permute_events(prep, rng)
        sear_l = permute_events(prep, rng, block=BLOCK_EVENTS)
        rot = {k: rotate_signal(s, idxs[k], u, min_gap=MIN_GAP) for k, s in sigs.items()}
        for c in configs:
            s0 = start_index[c["id"]]
            if FAMILIES[c["family"]]["kind"] == "event":
                _put(c["id"], null_stat(build_weights(prep, c["family"], c, sear=sear_g), prep, s0))
                _put(local_id(c["id"]), null_stat(build_weights(prep, c["family"], c, sear=sear_l), prep, s0))
            else:
                _put(c["id"], null_stat(build_weights(prep, c["family"], c, sig=rot[(c["family"], c["L"])]), prep, s0))
        if log and ((run + 1) % 25 == 0 or run + 1 == n_runs):
            log("  null %d / %d(%.0f 秒)" % (run + 1, n_runs, time.time() - t0))
    return out


def null_center(stats, cid):
    st = stats[cid]
    g = stats.get(gross_id(cid))
    if g is None:
        return max(st["mean"], 0.0)
    return max(g["mean"], 0.0) + (st["mean"] - g["mean"])


def z_of(t, st, center=None):
    sd = max(st.get("sd", 0.0), 1.0)
    c = max(st["mean"], 0.0) if center is None else float(center)
    return float((t - c) / sd)


def max_z_threshold(null, ids, stats, pct=95.0):
    z = []
    for i in ids:
        sd = max(stats[i]["sd"], 1.0)
        z.append((np.asarray(null[i], dtype=float) - null_center(stats, i)) / sd)
    zmax = np.max(np.vstack(z), axis=0)
    return float(np.percentile(zmax, pct)), zmax


def judge(real_by_id, null, fams):
    gated = [f for f in fams if FAMILIES[f]["gated"]]
    prim = {f: cfg_id(f, FAMILIES[f]["primary"]) for f in fams}
    ids = [prim[f] for f in gated]
    stats = null_stats(null, list(null.keys()))
    thr, zmax = max_z_threshold(null, ids, stats)
    out = {}
    for f in fams:
        spec = FAMILIES[f]
        r = real_by_id[prim[f]]
        grid_ids = [cfg_id(f, g) for g in spec["grid"]]
        grid_pos = sum(1 for g in grid_ids if real_by_id.get(g, {}).get("active") and real_by_id[g]["ann_ret"] > 0)
        if not r.get("active"):
            out[f] = dict(primary=prim[f], active=False, pass_prereg=False, grid_pos=grid_pos, grid_n=len(grid_ids), gated=spec["gated"])
            continue
        st = stats[prim[f]]
        z = z_of(r["t_stat"], st, null_center(stats, prim[f]))
        c1 = z > thr
        c2 = r["half1_ann"] > 0 and r["half2_ann"] > 0
        c3 = grid_pos >= spec["min_grid_pos"]
        c4 = r["alpha_mkt"] > 0 and r["alpha_ew"] > 0
        c5 = r["ann_ret_cost2x"] > 0
        d = dict(primary=prim[f], active=True, gated=spec["gated"], z=z, threshold=thr, c1_gate=bool(c1), c2_halves=bool(c2), c3_grid=bool(c3),
                 c4_alpha=bool(c4), c5_cost2x=bool(c5), grid_pos=int(grid_pos), grid_n=len(grid_ids), min_grid_pos=spec["min_grid_pos"],
                 null_mean=st["mean"], null_sd=st["sd"], null_sd_used=max(st["sd"], 1.0), null_center=null_center(stats, prim[f]),
                 null_mean_gross=(stats.get(gross_id(prim[f])) or {}).get("mean"))
        extra = True
        if spec["kind"] == "event":
            lid = local_id(prim[f])
            if lid in stats:
                zl = z_of(r["t_stat"], stats[lid], null_center(stats, lid))
                d.update(z_local=zl, c1_local=bool(zl > thr), null_mean_local=stats[lid]["mean"], null_sd_local=stats[lid]["sd"])
                extra = bool(zl > thr)
            else:
                d.update(z_local=None, c1_local=None)
        elif spec["kind"] == "news":
            cid = control_id("E2p", spec["primary"])
            rc = real_by_id.get(cid)
            if rc and rc.get("active") and cid in stats:
                zc = z_of(rc["t_stat"], stats[cid], null_center(stats, cid))
                d.update(z_control=zc, c6_vs_price=bool(z > zc))
                extra = bool(z > zc)
            else:
                d.update(z_control=None, c6_vs_price=None)
        d["pass_prereg"] = bool(spec["gated"] and c1 and c2 and c3 and c4 and c5 and extra)
        out[f] = d
    return out, thr, zmax, stats


def event_regression(prep, H=60, cluster="quarter", demean="firm"):
    abn = prep["abn"]
    T = abn.shape[0]
    nxt = prep.get("ev_next")
    rows = []
    for i, (j, d, s) in enumerate(zip(prep["ev_j"], prep["ev_d0"], prep["sear"])):
        a = int(d) + 2
        b = min(int(d) + 2 + int(H), T)
        if nxt is not None:
            b = min(b, int(nxt[i]))
        if b - a < int(0.5 * H):
            continue
        seg = abn[a:b, j]
        if np.isfinite(seg).sum() < int(0.8 * (b - a)):
            continue
        rows.append((int(j), int(d), float(s), float(np.nansum(seg))))
    if len(rows) < 50:
        return dict(n=len(rows))
    df = pd.DataFrame(rows, columns=["j", "d0", "sear", "car"])
    df["sear_c"] = np.clip(df["sear"], -10, 10)
    dt = pd.to_datetime(prep["days"][df["d0"].values])
    df["year"] = dt.year
    df["q"] = pd.PeriodIndex(dt, freq="Q").astype(str)
    g = df.groupby(["j"] if demean == "firm" else ["j", "year"])
    x = (df["sear_c"] - g["sear_c"].transform("mean")).values
    y = (df["car"] - g["car"].transform("mean")).values
    sxx = float(x @ x)
    beta = float(x @ y) / sxx if sxx > 0 else 0.0
    e = y - beta * x
    ckey = df["d0"].values if cluster == "d0" else df["q"].values
    cl = pd.DataFrame(dict(c=ckey, s=x * e)).groupby("c")["s"].sum().values
    var = float((cl ** 2).sum()) / (sxx ** 2) if sxx > 0 else 0.0
    se = math.sqrt(var) if var > 0 else float("nan")
    dec = df.copy()
    dec["dec"] = pd.qcut(dec["sear"].rank(method="first"), 10, labels=False)
    dtab = dec.groupby("dec").agg(sear=("sear", "mean"), car=("car", "mean"), n=("car", "size")).reset_index()
    return dict(n=int(len(df)), beta_per_sigma=beta, se=se, t=(beta / se) if se and se > 0 else 0.0, n_clusters=int(len(cl)),
                cluster=cluster, demean=demean,
                deciles=[dict(dec=int(r.dec), sear=float(r.sear), car=float(r.car), n=int(r.n)) for r in dtab.itertuples()],
                top_minus_bottom=float(dtab["car"].iloc[-1] - dtab["car"].iloc[0]))


def event_regression_variants(prep, H=60):
    return {"firm,d0": event_regression(prep, H, cluster="d0", demean="firm"),
            "firm,quarter": event_regression(prep, H, cluster="quarter", demean="firm"),
            "firm×year,quarter": event_regression(prep, H, cluster="quarter", demean="firm_year")}


def lag_profile_event(prep, p, ks=(0, 1, 2, 5, 10, 20), cost=COST):
    out = {}
    for k in ks:
        r = evaluate(prep, "E1", p, cost=cost, delay=k)
        out[int(k)] = dict(t=r.get("t_gross"), ann=r.get("ann_ret")) if r.get("active") else None
    return out


def lag_profile_news(prep, fam, p, ks=(-1, 0, 1, 2, 3, 5, 10, 20), cost=COST):
    out = {}
    sig = family_signal(prep, fam, p["L"])
    for k in ks:
        delay = prep["delay"] + int(k) - 1
        if delay < 0:
            s2 = np.full(sig.shape, np.nan)
            s2[:-1] = sig[1:]
            r = evaluate(prep, fam, p, cost=cost, delay=0, sig=s2)
        else:
            r = evaluate(prep, fam, p, cost=cost, delay=delay)
        out[int(k)] = dict(t=r.get("t_gross"), ann=r.get("ann_ret")) if r.get("active") else None
    return out


def timestamp_check(prep, src="tone_fn", offs=(-3, -2, -1, 0, 1, 2, 3)):
    tone = prep[src]
    T = tone.shape[0]
    groups = {"all": np.ones(len(prep["sear"]), dtype=bool)}
    for tname in ("pre", "post", "intraday"):
        groups[tname] = (prep["ev_timing"] == tname)
    out = {}
    for gname, m in groups.items():
        out[gname] = {}
        for off in offs:
            xs, ys = [], []
            for j, d, s in zip(prep["ev_j"][m], prep["ev_d0"][m], prep["sear"][m]):
                t = int(d) + off
                if 0 <= t < T and np.isfinite(tone[t, j]):
                    xs.append(tone[t, j]); ys.append(s)
            n = len(xs)
            if n > 30:
                c = float(np.corrcoef(xs, ys)[0, 1])
                out[gname][int(off)] = dict(n=n, corr=c, t=float(c * math.sqrt((n - 2) / max(1e-12, 1 - c * c))))
            else:
                out[gname][int(off)] = dict(n=n, corr=None, t=None)
    return out


def timestamp_leak(ts, t_crit=3.0):
    return any(((ts.get("all", {}).get(k) or {}).get("t") or 0.0) > t_crit for k in (-2, -3))


def source_agreement(prep):
    a, b = prep["tone_fn"], prep["tone_gd"]
    m = np.isfinite(a) & np.isfinite(b)
    n = int(m.sum())
    if n < 100:
        return dict(n=n, corr=None)
    return dict(n=n, corr=float(np.corrcoef(a[m], b[m])[0, 1]))


def power_note():
    return "檢定力由 fpr_audit 的合成世界量測(§5.6);本檔不重算。"


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_hash():
    import xs_lab
    return "".join(_sha_file(os.path.abspath(m.__file__))[:32] for m in (sys.modules[__name__], equity_panel, xs_lab))


def fingerprint(panel_sha, n_runs, seed, delay, seasoned, fams):
    blob = json.dumps(dict(method=METHOD_VERSION, source=source_hash(), panel=panel_sha, n_runs=int(n_runs), seed=int(seed),
                           delay=int(delay), seasoned=bool(seasoned), fams=list(fams)), sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def is_prereg(panel_sha, n_runs, seed, delay, seasoned):
    return bool(PREREG["panel_sha256"] and panel_sha == PREREG["panel_sha256"] and int(n_runs) == PREREG["n_runs"]
                and int(seed) == PREREG["seed"] and int(delay) == PREREG["delay"] and bool(seasoned) == PREREG["seasoned"])


def render(ctx):
    fam, real, thr, iv = ctx["fam"], ctx["real"], ctx["threshold"], ctx["threshold_interval"]
    L = []
    L.append("# 美股永續慢資訊:財報日反應後漂移 / 新聞語調(G2)")
    L.append("")
    L.append("產生 %s;方法 %s;面板 sha256 `%s`;null %d 次(種子 %d);成交 delay %d;上市滿一年 %s;%s" % (
        ctx["generated_utc"], METHOD_VERSION, ctx["panel_sha"][:16] + "…", ctx["n_runs"], ctx["seed"], ctx["delay"],
        "是" if ctx["seasoned"] else "否", "**預先登記的正式設定**" if ctx["is_prereg"] else "**不是預先登記的正式設定(不算通過或未通過)**"))
    L.append("")
    L.append("面板:%d 個交易日(%s ~ %s)、%d 家;事件 %d 個(可用 %d);FNSPID 有語調的公司日 %d;GDELT %d(抓齊 %d 家);家族:%s" % (
        ctx["n_days"], ctx["first_day"], ctx["last_day"], ctx["n_symbols"], ctx["n_events_raw"], ctx["n_events"], ctx["fn_days"], ctx["gd_days"],
        ctx["gd_complete"], ", ".join(ctx["fams"])))
    if ctx.get("skipped"):
        L.append("")
        L.append("未執行的家族:" + "; ".join("%s(%s)" % (k, v) for k, v in ctx["skipped"].items()))
    L.append("")
    L.append("## 1. 主閘(主參數;門檻 z %.2f,抽樣區間 %.2f ~ %.2f;門檻由 %s 的主參數決定)" % (thr, iv[0], iv[1], ", ".join(ctx.get("gated", []))))
    L.append("")
    L.append("| 家族 | 主參數 | 年化淨 | Sharpe | 扣市場後 t | 一般 t | null 淨平均(z 扣的中心)/ sd(用) | z | 第二個 null / 對照 | 兩半 | 格點為正 | alpha SPY / 等權 | 成本 ×2 | 判定 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f in ctx["fams"]:
        j = fam[f]
        r = real[j["primary"]]
        if not j.get("active"):
            L.append("| `%s` | %s | — | — | — | — | — | — | — | — | %d / %d | — | — | 無部位 |" % (f, j["primary"], j["grid_pos"], j["grid_n"]))
            continue
        if FAMILIES[f]["kind"] == "event":
            second = ("區塊內 null:z %.2f(null %.2f / %.2f)%s" % (j["z_local"], j["null_mean_local"], max(j["null_sd_local"], 1.0), _yn(j["c1_local"]))) if j.get("z_local") is not None else "—"
        elif FAMILIES[f]["kind"] == "news":
            second = ("價格對照 z %.2f %s" % (j["z_control"], _yn(j["c6_vs_price"]))) if j.get("z_control") is not None else "無對照"
        else:
            second = "(對照,不判定)"
        verdict = ("**通過**" if j["pass_prereg"] else "未通過") if j.get("gated") else "只報告"
        L.append("| `%s` | %s | %s | %s | %s | %s | %.2f(扣 %.2f)/ %.2f | **%.2f** | %s | %s / %s | %d / %d | %s / %s | %s | %s |" % (
            f, j["primary"], _pct(r["ann_ret"]), _num(r["sharpe"]), _num(r["t_stat"]), _num(r["t_plain"]), j["null_mean"], j["null_center"], j["null_sd_used"], j["z"],
            second, _pct(r["half1_ann"]), _pct(r["half2_ann"]), j["grid_pos"], j["grid_n"], _pct(r["alpha_mkt"]), _pct(r["alpha_ew"]),
            _pct(r["ann_ret_cost2x"]), verdict))
    L.append("")
    L.append("條件:1 z > 門檻(E1 另需區塊內 null 的 z 也 > 門檻);2 兩半皆正;3 格點 ≥ 75% 為正;4 對 SPY 與對 universe 等權的 alpha 皆正;5 成本加倍仍正;"
             "6(E2)z 高於同建構的價格對照。z 的 null 標準差低於 1 以 1 計;null 與真實策略同樣扣成本(z 扣的中心 = max(毛 null 平均, 0) + 成本拖累);統計量對 SPY 與 universe 等權兩因子殘差化。")
    L.append("")
    L.append("## 2. 格點")
    L.append("")
    L.append("| 設定 | 年化淨 | 年化毛 | Sharpe | 扣市場後 t | 最大回撤 | 年換手 | 曝險 | 在場比例 | 多方 / 空方年化 | 事前 beta | 成本 ×3 | 振幅 0.5% / 1% |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in ctx["configs"]:
        r = real[c["id"]]
        if not r.get("active"):
            L.append("| `%s` | 無部位 |" % c["id"])
            continue
        L.append("| `%s` | %s | %s | %s | %s | %s | %.1f | %.2f | %.0f%% | %s / %s | %.2f | %s | %s / %s |" % (
            c["id"], _pct(r["ann_ret"]), _pct(r["ann_gross"]), _num(r["sharpe"]), _num(r["t_stat"]), _pct(r["maxdd"], sign=False), r["turnover_ann"],
            r["gross_exposure"], 100 * r["days_in_market"], _pct(r["long_ann"]), _pct(r["short_ann"]), r["beta_exante"], _pct(r["ann_ret_cost3x"]),
            _pct(r["ann_ret_range0.5"]), _pct(r["ann_ret_range1.0"])))
    L.append("")
    L.append("## 3. 只報告、不進閘")
    L.append("")
    L.append("| 家族 | U_trade(%d 家) | 不滿一年也算 | delay 0 | 拿掉貢獻最大 5 家 |" % ctx["n_trade"])
    L.append("|---|---|---|---|---|")
    for f in ctx["fams"]:
        d = ctx["side"][f]
        def _s(x):
            return "—" if not x or not x.get("active") else "%s(t %s)" % (_pct(x["ann_ret"]), _num(x["t_stat"]))
        L.append("| `%s` | %s | %s | %s%s | %s(%s) |" % (f, _s(d.get("trade")), _s(d.get("unseasoned")), _s(d.get("delay0")),
                                                   "(E2 含收盤後新聞,污染)" if FAMILIES[f]["kind"] == "news" else "", _s(d.get("extop")),
                                                   ", ".join(d.get("extop", {}).get("removed", []) or [])))
    L.append("")
    L.append("### 逐年(主參數,年化淨)")
    L.append("")
    years = sorted({y for f in ctx["fams"] for y in (real[fam[f]["primary"]].get("by_year") or {})})
    L.append("| 年 | " + " | ".join("`%s`" % f for f in ctx["fams"]) + " |")
    L.append("|---|" + "---|" * len(ctx["fams"]))
    for y in years:
        cells = []
        for f in ctx["fams"]:
            by = real[fam[f]["primary"]].get("by_year") or {}
            cells.append(("%s(t %.1f)" % (_pct(by[y]["ann"]), by[y]["t"])) if y in by else "—")
        L.append("| %d | %s |" % (y, " | ".join(cells)))
    L.append("")
    L.append("## 4. 事先登記的診斷")
    L.append("")
    erv = ctx.get("event_reg") or {}
    er = erv.get("firm,quarter") or {}
    if er.get("n", 0) >= 50:
        L.append("- **E1 事件層迴歸**(CAR[d0+2, min(d0+61, 下一次 d0−1)] 對 sEAR;n %d):每 1σ 反應之後的 CAR,三種設定:%s。十分位最高 − 最低 %+.2f%%。" % (
            er["n"], "; ".join("%s → %+.2f%%(se %.2f%%,t %.2f,叢數 %d)" % (k, 100 * v["beta_per_sigma"], 100 * v["se"], v["t"], v["n_clusters"])
                                for k, v in erv.items() if v.get("n", 0) >= 50), 100 * er["top_minus_bottom"]))
        L.append("")
        L.append("| sEAR 十分位 | 平均 sEAR | 之後平均 CAR | n |")
        L.append("|---|---|---|---|")
        for d in er["deciles"]:
            L.append("| %d | %.2f | %s | %d |" % (d["dec"] + 1, d["sear"], _pct(d["car"]), d["n"]))
    else:
        L.append("- E1 事件層迴歸:事件不足(n %s)。" % er.get("n"))
    L.append("")
    lp = ctx.get("lag") or {}
    for f in ctx["fams"]:
        if f in lp:
            L.append("- **%s 訊號變舊**(扣成本前的 t / 淨年化;k = 進場延後天數;E2 的 k = −1 是用明天的訊號,只做尺度對照):%s" % (
                f, "; ".join("k %d → t %s / %s" % (k, _num(v["t"]) if v else "—", _pct(v["ann"]) if v else "—") for k, v in lp[f].items())))
    ts = ctx.get("ts_check") or {}
    if ts:
        L.append("- **FNSPID 時間戳檢查**(事件層 tone 與 sEAR 的相關;post = 收盤後送件,新聞稿在 d0−1 收盤後發 → d0−1 為正是正常;未來函數看 d0−2 / d0−3,規則 t > 3 → E2a 不評估;本次 %s):" % (
            "疑似往前錯" if timestamp_leak(ts) else "乾淨"))
        L.append("")
        L.append("| 時機 | " + " | ".join("d0%+d" % k for k in (-3, -2, -1, 0, 1, 2, 3)) + " |")
        L.append("|---|" + "---|" * 7)
        for g in ("all", "pre", "post", "intraday"):
            row = ts.get(g) or {}
            cells = []
            for k in (-3, -2, -1, 0, 1, 2, 3):
                v = row.get(k) or {}
                cells.append(("%s(t %s,n %d)" % (_num(v.get("corr")), _num(v.get("t")), v.get("n", 0))) if v.get("corr") is not None else ("—(n %d)" % v.get("n", 0)))
            L.append("| %s | %s |" % (g, " | ".join(cells)))
        L.append("")
    sa = ctx.get("source_agreement") or {}
    L.append("- 兩個新聞來源同公司同日語調的相關:%s(n %s)。" % (_num(sa.get("corr")) if sa.get("corr") is not None else "—", sa.get("n")))
    L.append("- E1 的 `intraday` 事件比例:%s。" % ctx.get("intraday_share"))
    L.append("")
    L.append("## 5. 說明")
    L.append("")
    L.append("- null 與真實策略同樣扣成本(AR-35 F4)。E1 null = 逐檔事件內重排(整家)+ 相鄰 %d 個事件區塊內重排(第二個 null,AR-35 F1);E2 / E2p null = 逐檔時間旋轉(至少離原位 60 天)。" % BLOCK_EVENTS)
    L.append("- E1 持有到 min(d0+H, 下一次財報前一天);σ 視窗排除財報日本身(AR-35 F3 / F9 / F12)。E2 的 c6:z 高於「最近 L 日報酬的逐檔 z」的同建構對照(AR-35 F15)。")
    L.append("- 門檻 = 每次 run 取各家族主參數 z 的最大值的 p95;抽樣區間用 2,000 次 bootstrap。")
    L.append("- 回測跑在股票正規盤日線;幣安永續的盤後流動性、資金費、軋空不在裡面(預先登記 §6)。")
    return "\n".join(L) + "\n"


def _skip_reason(panel, meta):
    skipped = {}
    if not np.isfinite(panel["tone_fn"]).any():
        skipped["E2a"] = "FNSPID 無語調資料"
    gs = meta.get("gdelt_status") or {}
    syms = [str(s) for s in panel["symbols"]]
    n_complete = sum(1 for s in syms if gs.get(s, {}).get("complete"))
    cov = n_complete / max(1, len(syms))
    if cov < GDELT_MIN_COVERAGE:
        skipped["E2b"] = "GDELT 抓齊 %d / %d 家(%.0f%% < %.0f%%)" % (n_complete, len(syms), 100 * cov, 100 * GDELT_MIN_COVERAGE)
    return skipped


def run(out_dir, n_runs, seed, delay=DELAY, seasoned=True, report_only=False, cache=None, log=print, panel=None, meta=None):
    cache = cache or equity_panel.CACHE
    if panel is None:
        panel = equity_panel.load_panel(cache)
        meta = equity_panel.load_meta(cache)
    panel_sha = meta["sha256"]
    skipped = _skip_reason(panel, meta)
    prep = prepare(panel, seasoned=seasoned, delay=delay)
    ts = timestamp_check(prep, "tone_fn") if "E2a" not in skipped else {}
    if ts and timestamp_leak(ts):
        skipped["E2a"] = "FNSPID 時間戳檢查:d0−2 / d0−3 的語調與反應顯著同向(t > 3)→ 疑似往前錯"
    fams = [f for f in FAMILIES if f not in skipped]
    if not any(f in fams for f in ("E2a", "E2b")):
        fams = [f for f in fams if f != "E2p"]
    log("家族:%s;跳過:%s" % (fams, skipped))
    configs = all_configs(fams)
    prims = primary_configs(fams)
    real = {}
    t0 = time.time()
    for c in configs:
        real[c["id"]] = evaluate(prep, c["family"], c)
    log("真實策略 %d 組(%.0f 秒)" % (len(configs), time.time() - t0))
    start_index = {c["id"]: (active_slice(build_weights(prep, c["family"], c)) or slice(0, None)).start for c in prims}
    fp = fingerprint(panel_sha, n_runs, seed, delay, seasoned, fams)
    null_path = os.path.join(out_dir, "null.json")
    null = None
    if report_only and os.path.exists(null_path):
        with open(null_path, encoding="utf-8") as f:
            nj = json.load(f)
        if nj.get("fingerprint") == fp:
            null = nj["t"]
            log("沿用既有 null(%d 次)" % n_runs)
        else:
            log("既有 null 指紋不符,重算")
    if null is None:
        null = run_null(prep, prims, n_runs, seed, start_index, log=log)
        _atomic_write_json(null_path, dict(fingerprint=fp, method=METHOD_VERSION, n_runs=int(n_runs), seed=int(seed), t=null,
                                           start_index={k: int(v) for k, v in start_index.items()}))
    fam, thr, zmax, stats = judge(real, null, fams)
    iv = threshold_interval(zmax)
    side = {}
    prep_tr = prepare(panel, seasoned=seasoned, trade_only=True, delay=delay)
    prep_un = prepare(panel, seasoned=False, delay=delay)
    for f in fams:
        p = FAMILIES[f]["primary"]
        side[f] = dict(trade=evaluate(prep_tr, f, p), unseasoned=evaluate(prep_un, f, p), delay0=evaluate(prep, f, p, delay=0),
                       extop=ex_top_k(prep, f, p))
    lag = {}
    if "E1" in fams:
        lag["E1"] = lag_profile_event(prep, FAMILIES["E1"]["primary"])
    for f in ("E2a", "E2b", "E2p"):
        if f in fams:
            lag[f] = lag_profile_news(prep, f, FAMILIES[f]["primary"])
    ev_reg = event_regression_variants(prep) if "E1" in fams else {}
    sa = source_agreement(prep)
    intraday = float(np.mean(prep["ev_timing"] == "intraday")) if len(prep["ev_timing"]) else None
    ctx = dict(generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), panel_sha=panel_sha, n_runs=int(n_runs), seed=int(seed),
               delay=int(delay), seasoned=bool(seasoned), is_prereg=is_prereg(panel_sha, n_runs, seed, delay, seasoned),
               n_days=int(len(panel["days"])), first_day=str(panel["days"][0]), last_day=str(panel["days"][-1]), n_symbols=int(len(panel["symbols"])),
               n_events_raw=int(prep["n_events_raw"]), n_events=int(len(prep["sear"])), fn_days=int(np.isfinite(panel["tone_fn"]).sum()),
               gd_days=int(np.isfinite(panel["tone_gd"]).sum()),
               gd_complete=sum(1 for s in panel["symbols"] if (meta.get("gdelt_status") or {}).get(str(s), {}).get("complete")),
               fams=fams, skipped=skipped, fam=fam, real=real, threshold=thr, threshold_interval=iv, configs=configs, side=side,
               n_trade=int(prep["trade"].sum()), lag=lag, event_reg=ev_reg, ts_check=ts, source_agreement=sa, gated=[f for f in fams if FAMILIES[f]["gated"]],
               intraday_share=("%.0f%%" % (100 * intraday)) if intraday is not None else "—", fingerprint=fp)
    text = render(ctx)
    os.makedirs(out_dir, exist_ok=True)
    _atomic_write_text(os.path.join(out_dir, "report.md"), text)
    res = dict(ctx)
    res["real"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("net_series", "days_series", "W", "contrib_by_symbol")} for k, v in real.items()}
    res["side"] = {f: {k: ({kk: vv for kk, vv in v.items() if kk not in ("net_series", "days_series", "W", "contrib_by_symbol")} if isinstance(v, dict) else v)
                       for k, v in d.items()} for f, d in side.items()}
    res["null_stats"] = stats
    res["zmax_p95"] = thr
    _atomic_write_json(os.path.join(out_dir, "results.json"), _jsonable(res))
    frames = []
    for f in fams:
        p = FAMILIES[f]["primary"]
        r = evaluate(prep, f, p, with_contrib=True)
        if r.get("active"):
            frames.append(pd.DataFrame({"day": [str(x) for x in r["days_series"]], f: r["net_series"]}).set_index("day"))
    if frames:
        _atomic_write_df(os.path.join(out_dir, "daily_primary.csv"), pd.concat(frames, axis=1).reset_index())
    log(text.split("\n## 2.")[0])
    return ctx


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, slice):
        return [o.start, o.stop]
    return o


def syn_panel(T=2600, N=60, seed=1, pead_edge=0.0, tone_edge=0.0, tone_react=0.5, drift_sd=0.0, beta_sd=0.3, ev_jump_sd=3.0,
              fn_density=0.3, gd_density=0.9, season=True):
    rng = np.random.default_rng(seed)
    days = (np.datetime64("2010-01-04", "D") + np.arange(int(T * 1.45)))
    days = days[(days.astype("datetime64[W]").astype(int) * 0 == 0)]
    wd = (days.astype("datetime64[D]").astype(int) + 3) % 7
    days = days[wd < 5][:T]
    T = len(days)
    mkt = rng.normal(0.0003, 0.011, T)
    beta = 1.0 + rng.normal(0, beta_sd, N)
    drift = rng.normal(0, drift_sd, N) / ANN
    sig = 0.018 + 0.012 * rng.random(N)
    eps = rng.normal(0, 1, (T, N)) * sig
    logp = np.zeros((T, N))
    ev_j, ev_d0, ev_s, ev_t = [], [], [], []
    tone_fn = np.full((T, N), np.nan)
    tone_gd = np.full((T, N), np.nan)
    pead = np.zeros((T, N))
    tone_latent = np.zeros((T, N))
    phi = 0.85
    e_l = rng.normal(0, 1, (T, N))
    tone_latent[0] = e_l[0]
    for t in range(1, T):
        tone_latent[t] = phi * tone_latent[t - 1] + math.sqrt(1 - phi * phi) * e_l[t]
    for j in range(N):
        start = int(rng.integers(0, 63))
        for d in range(start, T, 63):
            if d < 70:
                continue
            s = rng.normal(0, ev_jump_sd)
            eps[d, j] += s * sig[j]
            ev_j.append(j); ev_d0.append(d); ev_s.append(s); ev_t.append("post")
            if pead_edge:
                a, b = d + 2, min(d + 62, T)
                pead[a:b, j] += pead_edge * s / 60.0
    r = mkt[:, None] * beta[None, :] + drift[None, :] + eps + pead + tone_edge * np.vstack([np.zeros((1, N)), tone_latent[:-1]]) * 0.01
    logp = np.cumsum(np.log1p(np.clip(r, -0.6, 1.0)), axis=0) + np.log(50.0)
    close = np.exp(logp)
    tone = tone_react * (r / sig[None, :]) + tone_latent + rng.normal(0, 1, (T, N))
    mfn = rng.random((T, N)) < fn_density
    mgd = rng.random((T, N)) < gd_density
    tone_fn[mfn] = tone[mfn]
    tone_gd[mgd] = tone[mgd] * 0.8
    high = close * (1 + np.abs(rng.normal(0, 0.01, (T, N))))
    low = close * (1 - np.abs(rng.normal(0, 0.01, (T, N))))
    first_any = [str(days[0] - np.timedelta64(0 if season else 400, "D"))] * N
    mkt_close = np.exp(np.cumsum(np.log1p(mkt)) + np.log(100))
    panel = dict(days=days, symbols=np.array(["S%02d" % j for j in range(N)], dtype=object), close=close, high=high, low=low,
                 volume=np.ones((T, N)), mkt_close=mkt_close, first_bar=np.zeros(N, dtype=np.int64),
                 ev_j=np.array(ev_j, dtype=np.int64), ev_d0=np.array(ev_d0, dtype=np.int64), ev_timing=np.array(ev_t, dtype=object),
                 ev_acc=np.array([""] * len(ev_j), dtype=object), tone_fn=tone_fn, n_fn=mfn.astype(float), tone_gd=tone_gd,
                 trade=np.ones(N, dtype=bool), cik=np.arange(N), first_bar_any=np.array(first_any, dtype=object))
    meta = dict(sha256=equity_panel.panel_hash(panel), gdelt_status={s: dict(complete=True) for s in panel["symbols"]})
    return panel, meta


def selftest():
    fails = []
    n_total = [0]

    def check(name, cond):
        n_total[0] += 1
        print(("  ok   " if cond else "  FAIL ") + name)
        if not cond:
            fails.append(name)

    T, N = 10, 3
    W = event_target_weights(np.array([0, 1]), np.array([2, 3]), np.array([2.0, -1.5]), q=1.0, H=3, T=T, N=N, n_min=10)
    check("事件權重:列 d0..d0+H−1、1/max(n,10)", abs(W[2, 0] - 0.1) < 1e-12 and abs(W[4, 0] - 0.1) < 1e-12 and W[5, 0] == 0
          and abs(W[3, 1] + 0.1) < 1e-12 and W[2, 1] == 0)
    Wn = event_target_weights(np.array([0, 0]), np.array([2, 6]), np.array([2.0, 2.0]), q=1.0, H=10, T=T, N=N, ev_next=np.array([6, T]), delay=1)
    check("持有到下一次財報前一天(delay 1):決策列只到下一次 d0−3", Wn[3, 0] > 0 and Wn[4, 0] == 0 and Wn[5, 0] == 0 and Wn[6, 0] > 0)
    Wn0 = event_target_weights(np.array([0, 0]), np.array([2, 6]), np.array([2.0, 2.0]), q=1.0, H=10, T=T, N=N, ev_next=np.array([6, T]), delay=0)
    check("持有到下一次財報前一天(delay 0):決策列到下一次 d0−2", Wn0[4, 0] > 0 and Wn0[5, 0] == 0)
    W2 = event_target_weights(np.array([0, 1]), np.array([2, 2]), np.array([0.8, -1.5]), q=1.0, H=3, T=T, N=N)
    check("|sEAR| < q 不進場", W2[2, 0] == 0 and abs(W2[2, 1] + 0.1) < 1e-12)
    ev_j = np.arange(12); ev_d0 = np.full(12, 2); s = np.full(12, 2.0)
    W3 = event_target_weights(ev_j, ev_d0, s, q=1.0, H=2, T=6, N=12)
    check("12 個事件 → 每個 1/12", abs(W3[2].sum() - 1.0) < 1e-12 and abs(W3[2, 0] - 1 / 12) < 1e-12)
    w = np.zeros((2, 6)); w[0, :2] = 0.25; w[0, 2:4] = -0.25; w[1, :5] = 0.1; w[1, 5] = -0.5
    wc = cap_weights(w, 0.1)
    check("單檔上限:2 檔一邊 → 各 0.1;5 檔 → 各 0.1;1 檔 → 0.1", abs(wc[0, 0] - 0.1) < 1e-12 and abs(wc[0, 2] + 0.1) < 1e-12
          and abs(wc[1, 0] - 0.1) < 1e-12 and abs(wc[1, 5] + 0.1) < 1e-12)
    Wt = np.zeros((5, 2)); Wt[1, 0] = 0.3
    al = np.ones((5, 2), dtype=bool); al[3, 0] = False
    We = exec_weights(Wt, al, 1)
    check("delay 1:決策列 1 → 成交列 2;不存活日清零", We[2, 0] == 0.3 and We[1, 0] == 0 and exec_weights(Wt, al, 2)[3, 0] == 0)
    x = np.full((400, 1), np.nan); x[::2, 0] = np.sin(np.arange(200))
    z = rolling_z(x)
    check("滾動 z:有值日不足 Z_MIN → NaN;之後有限", np.isnan(z[:2 * Z_MIN - 2, 0]).all() and np.isfinite(z[300, 0]))
    m5 = rolling_mean_L(np.array([[np.nan], [1.0], [np.nan], [np.nan], [3.0], [np.nan]]), 5)
    check("L 平均:窗內有值的平均", abs(m5[4, 0] - 2.0) < 1e-12 and abs(m5[5, 0] - 2.0) < 1e-12 and np.isnan(m5[0, 0]))
    panel, meta = syn_panel(T=1500, N=40, seed=3)
    prep = prepare(panel, seasoned=True)
    check("prepare:報酬 / 事件 / sEAR 形狀", prep["ret"].shape == panel["close"].shape and len(prep["sear"]) > 500 and np.isfinite(prep["sear"]).all())
    check("sEAR 量級(跳動 3σ → |sEAR| 中位數約 2)", 1.0 < np.median(np.abs(prep["sear"])) < 4.0)
    check("上市滿一年:第一年不存活", (~prep["alive"][:200]).all() and prep["alive"][400:].all())
    r1 = evaluate(prep, "E1", dict(q=1.0, H=60))
    check("E1 evaluate 有部位、欄位齊", r1["active"] and all(k in r1 for k in ("t_stat", "ann_ret", "half1_ann", "alpha_mkt", "alpha_ew", "ann_ret_cost2x", "by_year")))
    r2 = evaluate(prep, "E2a", dict(L=5, H=5))
    r3 = evaluate(prep, "E2b", dict(L=5, H=5))
    check("E2 evaluate 有部位", r2["active"] and r3["active"] and r3["gross_exposure"] > 0.5)
    ra = evaluate(prep, "E1", dict(q=1.0, H=60), delay=0, with_contrib=True)
    rb = evaluate(prep, "E1", dict(q=1.0, H=60), delay=1, with_contrib=True)
    check("delay 1 比 delay 0 晚一天開始", str(rb["days_series"][0]) > str(ra["days_series"][0]))
    rng = np.random.default_rng(0)
    sp = permute_events(prep, rng)
    okp = all(sorted(sp[prep["ev_j"] == j]) == sorted(prep["sear"][prep["ev_j"] == j]) for j in np.unique(prep["ev_j"]))
    check("事件內重排:每家多重集合不變、整體順序變", okp and not np.allclose(sp, prep["sear"]))
    spl = permute_events(prep, rng, block=BLOCK_EVENTS)
    okb = True
    for j in np.unique(prep["ev_j"]):
        I = np.where(prep["ev_j"] == j)[0]
        I = I[np.argsort(prep["ev_d0"][I], kind="stable")]
        for b0 in range(0, len(I), BLOCK_EVENTS):
            G = I[b0:b0 + BLOCK_EVENTS]
            okb &= sorted(spl[G]) == sorted(prep["sear"][G])
    check("區塊內重排:每家每 8 個相鄰事件的多重集合不變", okb and not np.allclose(spl, prep["sear"]))
    check("ev_next:每個事件的下一次 d0 大於自己、最後一個為 T", (prep["ev_next"] > prep["ev_d0"]).all() and (prep["ev_next"] == prep["ret"].shape[0]).sum() >= 1)
    rp = evaluate(prep, "E2p", dict(L=5, H=5))
    check("價格對照 E2p 有部位", rp["active"] and "t_stat_spy_only" in rp)
    yy = np.random.default_rng(1).normal(0, 1, 500); x1 = np.random.default_rng(2).normal(0, 1, 500); x2 = np.random.default_rng(3).normal(0, 1, 500)
    check("resid_t2:加入兩因子後 t 有限、純噪音 |t| < 3", abs(resid_t2(yy + 0.5 * x1 + 0.5 * x2, x1, x2)) < 3.0)
    Wtest = build_weights(prep, "E1", dict(q=1.0, H=60))
    h_full, _ = hedge_series(Wtest, prep)
    prep_no = dict(prep); prep_no["ew_resid"] = None
    h_spy, _ = hedge_series(Wtest, prep_no)
    check("板塊對沖:ew_resid 事前殘差存在、E1 淨曝險非零時對沖序列不同", np.isfinite(prep["ew_resid"][300:]).all() and not np.allclose(h_full, h_spy))
    fake = {"all": {-3: dict(t=0.5), -2: dict(t=3.5), -1: dict(t=6.0)}}
    check("timestamp_leak:d0−2 的 t > 3 → 疑似往前錯;d0−1 不算", timestamp_leak(fake) and not timestamp_leak({"all": {-2: dict(t=1.0), -3: dict(t=None), -1: dict(t=9.0)}}))
    prims = primary_configs()
    start = {c["id"]: (active_slice(build_weights(prep, c["family"], c)) or slice(0, None)).start for c in prims}
    null = run_null(prep, prims, 12, 5, start)
    e1id = cfg_id("E1", FAMILIES["E1"]["primary"])
    check("null 回傳 4 家族 × 12 + E1 區塊內 + 毛 t", all(len(null[c["id"]]) == 12 for c in prims) and len(null[local_id(e1id)]) == 12
          and len(null[gross_id(e1id)]) == 12 and np.mean(null[gross_id(e1id)]) > np.mean(null[e1id]))
    st_ = null_stats(null, list(null.keys()))
    check("null 中心 = max(毛平均, 0) + 成本拖累", abs(null_center(st_, e1id) - (max(st_[gross_id(e1id)]["mean"], 0.0) + st_[e1id]["mean"] - st_[gross_id(e1id)]["mean"])) < 1e-12
          and null_center({"x": dict(mean=-0.5, sd=1.0)}, "x") == 0.0)
    real = {c["id"]: evaluate(prep, c["family"], c) for c in all_configs()}
    fam, thr, zmax, stats = judge(real, null, list(FAMILIES))
    check("judge 回傳四家族、門檻有限、E2p 只報告", set(fam) == set(FAMILIES) and np.isfinite(thr) and fam["E2p"]["gated"] is False and fam["E2p"]["pass_prereg"] is False)
    check("E1 有 z_local / c1_local;E2 有 z_control / c6", fam["E1"].get("z_local") is not None and fam["E2a"].get("z_control") is not None and fam["E2b"].get("c6_vs_price") is not None)
    check("z 用 sd 下限 1", all(fam[f]["null_sd_used"] >= 1.0 for f in fam if fam[f].get("active")))
    pe, me = syn_panel(T=2000, N=50, seed=7, pead_edge=0.05)
    pp = prepare(pe)
    re_ = evaluate(pp, "E1", dict(q=1.0, H=60))
    er = event_regression(pp)
    check("PEAD 世界:E1 t > 3、事件迴歸 beta ≈ 0.05/σ(年-季叢聚)", re_["t_stat"] > 3.0 and 0.02 < er["beta_per_sigma"] < 0.09 and er["t"] > 3)
    erv = event_regression_variants(pp)
    check("事件迴歸三種設定都有 n 與 t", all(v.get("n", 0) > 50 and np.isfinite(v["t"]) for v in erv.values()))
    re0 = evaluate(prep, "E1", dict(q=1.0, H=60))
    er0 = event_regression(prep)
    check("無優勢世界:E1 |t| < 2.5、事件迴歸 |t| < 2.5", abs(re0["t_stat"]) < 2.5 and abs(er0["t"]) < 2.5)
    pt, mt = syn_panel(T=2000, N=50, seed=11, tone_edge=0.6)
    ptp = prepare(pt)
    r2a = evaluate(ptp, "E2a", dict(L=5, H=5)); r2b = evaluate(ptp, "E2b", dict(L=5, H=5))
    check("語調世界:E2a / E2b t > 3", r2a["t_stat"] > 3.0 and r2b["t_stat"] > 3.0)
    lp = lag_profile_news(prep, "E2b", dict(L=1, H=1))
    check("反應型語調:用明天訊號毛 t > 5、正常 delay 毛 |t| < 3", lp[-1]["t"] > 5.0 and abs(lp[1]["t"]) < 3.0)
    tsk = timestamp_check(prep, "tone_fn")
    check("時間戳檢查:d0 當天相關為正、d0−2 不為正、依時機分組", tsk["all"][0]["corr"] > 0.2 and (tsk["all"][-2]["corr"] is None or tsk["all"][-2]["corr"] < 0.1)
          and "post" in tsk and not timestamp_leak(tsk))
    xt = ex_top_k(prep, "E1", dict(q=1.0, H=60))
    check("ex_top_k 回傳 5 家", xt["active"] and len(xt["removed"]) == 5)
    Wx = build_weights(prep, "E1", dict(q=1.0, H=60))
    check("振幅比例滑價 ≥ 0", (range_cost(Wx, prep, 0.01) >= 0).all())
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ctx = run(td, n_runs=6, seed=1, panel=panel, meta=meta, log=lambda *a, **k: None)
        ok_files = all(os.path.exists(os.path.join(td, f)) for f in ("report.md", "results.json", "null.json", "daily_primary.csv"))
        check("run:四個輸出檔、三家族 + 價格對照", ok_files and set(ctx["fams"]) == set(FAMILIES) and set(ctx["gated"]) == set(GATED))
        ctx2 = run(td, n_runs=6, seed=1, panel=panel, meta=meta, report_only=True, log=lambda *a, **k: None)
        check("report_only 沿用 null(指紋相同)", ctx2["fingerprint"] == ctx["fingerprint"])
        with open(os.path.join(td, "results.json"), encoding="utf-8") as f:
            js = json.load(f)
        check("results.json 可讀、含 fam", "fam" in js and "E1" in js["fam"])
    meta2 = dict(meta); meta2["gdelt_status"] = {s: dict(complete=(i < 10)) for i, s in enumerate(panel["symbols"])}
    sk = _skip_reason(panel, meta2)
    check("GDELT 覆蓋 < 90% → E2b 未執行", "E2b" in sk and "E2a" not in sk)
    check("is_prereg:PREREG 未填 → False", not is_prereg(meta["sha256"], 300, 777, 1, True))
    print("selftest: %d 項失敗" % len(fails))
    print("event_lab: %d/%d 通過" % (n_total[0] - len(fails), n_total[0]))
    return len(fails) == 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--n-runs", type=int, default=PREREG["n_runs"])
    ap.add_argument("--seed", type=int, default=PREREG["seed"])
    ap.add_argument("--delay", type=int, default=DELAY)
    ap.add_argument("--unseasoned", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--out", type=str, default=os.path.join(HERE, "research_out", "event_lab"))
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if selftest() else 1
    if a.run:
        run(a.out, a.n_runs, a.seed, delay=a.delay, seasoned=not a.unseasoned, report_only=a.report_only, log=equity_panel.log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
