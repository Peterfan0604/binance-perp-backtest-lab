#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import hashlib
import json
import math
import os
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import crypto_panel

ANN = 365
COST = 0.0007
Q = 0.2
MIN_NAMES = 10
NW_LAG = 10
BLOCK = 30
MIN_GAP = 60
VOL_LOOKBACK = 60
BETA_WIN = 90
BETA_MIN = 30
TOP_N = 50
MIN_HIST = 60
VOL_WIN = 30
METHOD_VERSION = "xs_lab-3"
PREREG = dict(top_n=50, n_runs=300, seed=777,
              panel_sha256="9b0d84141bcf3a80af2fce90614a3b85d979947b29299426e23e9ac33d2fc232")

FAMILIES = {
    "xs_carry": dict(
        grid=[dict(L=3, H=1), dict(L=3, H=7), dict(L=7, H=1), dict(L=7, H=7)], primary=dict(L=7, H=7),
        label="資金費 carry",
        hypothesis="資金費高 = 多方擁擠、付錢的一方多為槓桿散戶;資金費有持續性。做空高資金費、做多低資金費,收資金費差。"),
    "xs_mom": dict(
        grid=[dict(L=7, H=1), dict(L=7, H=7), dict(L=30, H=1), dict(L=30, H=7)], primary=dict(L=30, H=7),
        label="橫截面動能",
        hypothesis="幣圈 1~4 週橫截面動能(Liu, Tsyvinski & Wu 2022):資訊擴散慢、注意力追漲。"),
    "xs_rev": dict(
        grid=[dict(L=1, H=1), dict(L=1, H=3), dict(L=3, H=1), dict(L=3, H=3)], primary=dict(L=1, H=1),
        label="短期反轉",
        hypothesis="短期過度反應後回歸;換手極高,預期被成本吃掉(對照)。"),
}


def cfg_id(family, L, H):
    return "%s_L%d_H%d" % (family, L, H)


def all_configs():
    out = []
    for fam, spec in FAMILIES.items():
        for g in spec["grid"]:
            out.append(dict(family=fam, L=g["L"], H=g["H"], id=cfg_id(fam, g["L"], g["H"]),
                            primary=(g == spec["primary"])))
    return out


def primary_configs():
    return [c for c in all_configs() if c["primary"]]


def signal_carry(fund, L):
    m = pd.DataFrame(fund).rolling(int(L), min_periods=(int(L) + 1) // 2).mean().values
    return -m


def signal_mom(close, L, skip=1):
    T = close.shape[0]
    out = np.full(close.shape, np.nan)
    L, skip = int(L), int(skip)
    if T > L + skip:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[L + skip:] = close[L: T - skip] / close[0: T - skip - L] - 1.0
    return out


def signal_rev(close, L):
    out = np.full(close.shape, np.nan)
    L = int(L)
    if close.shape[0] > L:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[L:] = -(close[L:] / close[:-L] - 1.0)
    return out


def make_signal(family, L, prep):
    if family == "xs_carry":
        return signal_carry(prep["fund"], L)
    if family == "xs_mom":
        return signal_mom(prep["close"], L, skip=1)
    if family == "xs_rev":
        return signal_rev(prep["close"], L)
    raise ValueError("未知家族 %r" % (family,))


def target_weights(sig, univ, q=Q, min_names=MIN_NAMES):
    T, N = sig.shape
    valid = univ & np.isfinite(sig)
    n = valid.sum(axis=1)
    key = np.where(valid, sig, np.inf)
    order = np.argsort(key, axis=1, kind="stable")
    srt = np.take_along_axis(key, order, axis=1)
    rows = np.arange(T)
    lo, hi = np.clip((n - 1) // 2, 0, N - 1), np.clip(n // 2, 0, N - 1)
    with np.errstate(invalid="ignore"):
        med = np.where(n > 0, (srt[rows, lo] + srt[rows, hi]) / 2.0, np.nan)
    k = np.where(n >= int(min_names), np.maximum(1, np.floor(q * n)).astype(int), 0)
    rank = np.empty((T, N), dtype=np.int64)
    rank[rows[:, None], order] = np.arange(N)[None, :]
    s = np.where(valid, sig, np.nan)
    with np.errstate(invalid="ignore"):
        short = valid & (rank < k[:, None]) & (s < med[:, None])
        long_ = valid & (rank >= (n - k)[:, None]) & (s > med[:, None])
    nl, ns = long_.sum(axis=1), short.sum(axis=1)
    ok = (nl > 0) & (ns > 0)
    w = np.zeros((T, N))
    w += np.where(long_ & ok[:, None], 0.5 / np.maximum(nl, 1)[:, None], 0.0)
    w -= np.where(short & ok[:, None], 0.5 / np.maximum(ns, 1)[:, None], 0.0)
    return w


def overlap(tw, H):
    H = int(H)
    if H <= 1:
        return tw.copy()
    c = np.cumsum(tw, axis=0)
    out = c.copy()
    out[H:] = c[H:] - c[:-H]
    return out / H


def simulate(W, ret, fund, cost=COST):
    r = np.nan_to_num(ret, nan=0.0)
    f = np.nan_to_num(fund, nan=0.0)
    Wl, Ws = np.maximum(W[:-1], 0.0), np.minimum(W[:-1], 0.0)
    long_price = np.einsum("ij,ij->i", Wl, r[1:])
    short_price = np.einsum("ij,ij->i", Ws, r[1:])
    long_fund = -np.einsum("ij,ij->i", Wl, f[1:])
    short_fund = -np.einsum("ij,ij->i", Ws, f[1:])
    price, fpnl = long_price + short_price, long_fund + short_fund
    drift = np.zeros_like(W)
    drift[1:] = W[:-1] * (1.0 + r[1:])
    turn = np.abs(W - drift).sum(axis=1)[:-1]
    c = cost * turn
    gross = price + fpnl
    return dict(price=price, fund=fpnl, cost=c, turn=turn, gross=gross, net=gross - c,
                long_price=long_price, short_price=short_price, long_fund=long_fund, short_fund=short_fund,
                long_gross=Wl.sum(axis=1), short_gross=-Ws.sum(axis=1), gross_exposure=np.abs(W[:-1]).sum(axis=1))


def build_weights(sig, prep, H):
    tw = target_weights(sig, prep["univ"])
    return np.where(prep["alive"], overlap(tw, H), 0.0)


def active_slice(W):
    g = np.abs(W[:-1]).sum(axis=1) > 0
    if not g.any():
        return None
    return slice(int(np.argmax(g)), None)


def nw_t(x, lag=NW_LAG):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return 0.0
    e = x - x.mean()
    v = float(e @ e) / n
    for l in range(1, min(int(lag), n - 1) + 1):
        v += 2.0 * (1.0 - l / (lag + 1.0)) * float(e[l:] @ e[:-l]) / n
    if not (v > 0):
        return 0.0
    return float(x.mean() / math.sqrt(v / n))


def max_drawdown(x):
    eq = np.cumprod(1.0 + np.asarray(x, dtype=float))
    peak = np.maximum.accumulate(eq)
    return float(np.max(1.0 - eq / peak)) if len(eq) else 0.0


def perf(x, ann=ANN):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        return dict(n=n, ann_ret=0.0, ann_vol=0.0, sharpe=0.0, t=0.0, maxdd=0.0)
    mu, sd = float(x.mean()), float(x.std(ddof=1))
    return dict(n=n, ann_ret=mu * ann, ann_vol=sd * math.sqrt(ann), sharpe=(mu / sd * math.sqrt(ann)) if sd > 0 else 0.0,
                t=nw_t(x), maxdd=max_drawdown(x))


def alpha_beta(y, x, ann=ANN):
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    m = np.isfinite(y) & np.isfinite(x)
    y, x = y[m], x[m]
    if len(y) < 10 or not (x.var() > 0):
        return 0.0, 0.0, 0.0
    b = float(np.cov(y, x, ddof=0)[0, 1] / x.var())
    resid = y - b * x
    return float(resid.mean() * ann), b, nw_t(resid)


def resid_t(y, x):
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    m = np.isfinite(y) & np.isfinite(x)
    y2, x2 = y[m], x[m]
    if len(y2) < 30 or not (x2.var() > 0):
        return nw_t(y)
    b = float(np.cov(y2, x2, ddof=0)[0, 1] / x2.var())
    return nw_t(y2 - b * x2)


def rolling_beta(ret, mkt, win=BETA_WIN, min_periods=BETA_MIN):
    R = pd.DataFrame(ret)
    x = pd.Series(mkt)
    cov = R.rolling(int(win), min_periods=int(min_periods)).cov(x)
    X = pd.DataFrame(np.where(np.isfinite(ret), np.asarray(mkt)[:, None], np.nan))
    var = X.rolling(int(win), min_periods=int(min_periods)).var()
    with np.errstate(divide="ignore", invalid="ignore"):
        b = cov.values / var.values
    return np.where(np.isfinite(b) & (var.values > 0), b, 1.0)


def hedge_series(W, prep):
    bp = np.einsum("ij,ij->i", W[:-1], prep["rbeta"][:-1])
    return bp * np.nan_to_num(prep["mkt"][1:], nan=0.0), bp


def stat_t(series, hedge, mkt):
    return resid_t(series - hedge, mkt)


def prepare(panel, top_n=TOP_N, min_hist=MIN_HIST, vol_win=VOL_WIN):
    univ_full = crypto_panel.universe_mask(panel, top_n=top_n, min_hist=min_hist, vol_win=vol_win)
    keep = univ_full.any(axis=0)
    close, alive = panel["close"][:, keep], panel["alive"][:, keep]
    T, N = close.shape
    ret = np.full(close.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret[1:] = np.where(alive[1:] & alive[:-1], close[1:] / close[:-1] - 1.0, np.nan)
    univ = univ_full[:, keep]
    mkt = np.full(T, np.nan)
    cnt = univ[:-1].sum(axis=1)
    mkt[1:] = np.where(cnt > 0, np.where(univ[:-1], np.nan_to_num(ret[1:], nan=0.0), 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan)
    syms = [str(s) for s in panel["symbols"]]
    btc = np.full(T, np.nan)
    if "BTCUSDT" in syms:
        j = syms.index("BTCUSDT")
        c, a = panel["close"][:, j], panel["alive"][:, j]
        with np.errstate(divide="ignore", invalid="ignore"):
            btc[1:] = np.where(a[1:] & a[:-1], c[1:] / c[:-1] - 1.0, np.nan)
    vol = pd.DataFrame(ret).rolling(VOL_LOOKBACK, min_periods=20).std().values
    volrank = pd.DataFrame(np.where(univ, vol, np.nan)).rank(axis=1, pct=True).values
    return dict(days=panel["days"], symbols=np.array(syms, dtype=object)[keep], close=close, alive=alive,
                fund=panel["fund"][:, keep], univ=univ, ret=ret, mkt=mkt, btc=btc, volrank=volrank, rbeta=rolling_beta(ret, mkt),
                top_n=int(top_n), min_hist=int(min_hist), vol_win=int(vol_win))


def funding_coverage(prep):
    u = prep["univ"]
    tot = int(u.sum())
    return (float((u & np.isfinite(prep["fund"])).sum()) / tot) if tot else 0.0


def funding_missing_by_symbol(prep):
    miss = (prep["univ"] & ~np.isfinite(prep["fund"])).sum(axis=0)
    return {str(s): int(n) for s, n in zip(prep["symbols"], miss) if n > 0}


def check_inputs(prep, pmeta, max_missing_per_symbol=3, min_coverage=0.999):
    cov = funding_coverage(prep)
    miss = funding_missing_by_symbol(prep)
    worst = {s: n for s, n in miss.items() if n > max_missing_per_symbol}
    if cov < min_coverage or worst:
        raise RuntimeError("universe 成員的資金費有缺口(覆蓋率 %.2f%%;缺超過 %d 天的符號 %s):先跑 crypto_panel.py --fetch 補齊" % (
            100 * cov, max_missing_per_symbol, dict(list(worst.items())[:8])))
    members = set(str(s) for s in prep["symbols"])
    qa = (pmeta or {}).get("qa") or {}
    halt = sorted(members & set(qa.get("interior_zero_volume") or {}))
    if halt:
        raise RuntimeError("universe 裡有中途停牌(零成交量)的符號 %s:停牌後的跳空本檔不處理,不能靜默略過" % halt[:8])
    if (pmeta or {}).get("kline_fetch_errors"):
        raise RuntimeError("面板建立時有 K 線抓取失敗 %s:面板不完整" % (pmeta["kline_fetch_errors"][:5],))
    return cov


def _wavg(Wx, X):
    m = np.isfinite(X)
    den = float((Wx * m).sum())
    return float((Wx * np.where(m, X, 0.0)).sum() / den) if den > 0 else None


def evaluate(prep, cfg, cost=COST, sig=None):
    sig = make_signal(cfg["family"], cfg["L"], prep) if sig is None else sig
    W = build_weights(sig, prep, cfg["H"])
    sl = active_slice(W)
    if sl is None:
        return dict(id=cfg["id"], family=cfg["family"], L=cfg["L"], H=cfg["H"], primary=cfg["primary"], active=False)
    sim = simulate(W, prep["ret"], prep["fund"], cost=cost)
    net, gross = sim["net"][sl], sim["gross"][sl]
    n = len(net)
    days = prep["days"][1:][sl]
    mkt, btc = prep["mkt"][1:][sl], prep["btc"][1:][sl]
    hedge_full, bp_full = hedge_series(W, prep)
    hedge, bp = hedge_full[sl], bp_full[sl]
    h = n // 2
    p = perf(net)
    a_btc, b_btc, t_btc = alpha_beta(net, btc)
    a_mkt, b_mkt, t_mkt = alpha_beta(net, mkt)
    net2 = gross - 2.0 * sim["cost"][sl]
    years = {}
    yr = np.array([datetime.fromtimestamp(int(d) * 86400, tz=timezone.utc).year for d in days])
    for y in sorted(set(yr.tolist())):
        m = yr == y
        years[str(y)] = dict(n=int(m.sum()), ret=float(net[m].sum()), sharpe=perf(net[m])["sharpe"] if m.sum() > 20 else None)
    Wl, Ws = np.maximum(W[:-1], 0.0)[sl], np.maximum(-W[:-1], 0.0)[sl]
    vr, rb = prep["volrank"][:-1][sl], prep["rbeta"][:-1][sl]
    lg, sg = sim["long_gross"][sl], sim["short_gross"][sl]
    okl, oks = (lg > 0) & np.isfinite(mkt), (sg > 0) & np.isfinite(mkt)
    out = dict(
        id=cfg["id"], family=cfg["family"], L=cfg["L"], H=cfg["H"], primary=cfg["primary"], active=True,
        first_day=crypto_panel._day_str(days[0]), last_day=crypto_panel._day_str(days[-1]), n_days=n,
        ann_ret=p["ann_ret"], ann_vol=p["ann_vol"], sharpe=p["sharpe"], t_net=p["t"], maxdd=p["maxdd"],
        t_stat=stat_t(net, hedge, mkt), t_gross=nw_t(gross),
        ann_price=float(sim["price"][sl].mean() * ANN), ann_fund=float(sim["fund"][sl].mean() * ANN),
        ann_cost=float(sim["cost"][sl].mean() * ANN), turnover_per_day=float(sim["turn"][sl].mean()),
        gross_exposure=float(sim["gross_exposure"][sl].mean()),
        ann_long_price=float(sim["long_price"][sl].mean() * ANN), ann_short_price=float(sim["short_price"][sl].mean() * ANN),
        ann_long_fund=float(sim["long_fund"][sl].mean() * ANN), ann_short_fund=float(sim["short_fund"][sl].mean() * ANN),
        ann_long_excess=float((sim["long_price"][sl][okl] / lg[okl] - mkt[okl]).mean() * ANN) if okl.any() else None,
        ann_short_excess=float((mkt[oks] + sim["short_price"][sl][oks] / sg[oks]).mean() * ANN) if oks.any() else None,
        long_volrank=_wavg(Wl, vr), short_volrank=_wavg(Ws, vr), long_beta=_wavg(Wl, rb), short_beta=_wavg(Ws, rb),
        beta_exante_mean=float(bp.mean()), beta_exante_sd=float(bp.std()), ann_market_exposure=float(hedge.mean() * ANN),
        half1_ann=float(net[:h].mean() * ANN), half2_ann=float(net[h:].mean() * ANN),
        half1_sharpe=perf(net[:h])["sharpe"], half2_sharpe=perf(net[h:])["sharpe"],
        alpha_btc=a_btc, beta_btc=b_btc, t_alpha_btc=t_btc, alpha_mkt=a_mkt, beta_mkt=b_mkt, t_alpha_mkt=t_mkt,
        ann_ret_cost2x=float(net2.mean() * ANN), t_cost2x=nw_t(net2),
        ann_mkt=float(np.nanmean(mkt) * ANN), ann_btc=float(np.nanmean(btc) * ANN),
        years=years, start_index=int(sl.start))
    out["_net"], out["_days"] = net, days
    return out


def rotation_index(sig):
    fin = np.isfinite(sig)
    return [np.where(fin[:, j])[0] for j in range(sig.shape[1])]


def rotate_signal(sig, idx, u, min_gap=MIN_GAP):
    out = np.full(sig.shape, np.nan)
    for j, I in enumerate(idx):
        L = len(I)
        if L == 0:
            continue
        if L < 8:
            out[I, j] = sig[I, j]
            continue
        m = min(int(min_gap), L // 4)
        s = m + int(math.floor(float(u) * (L - 2 * m + 1)))
        out[I, j] = np.roll(sig[I, j], s)
    return out


def block_keys(rng, T, N, block=BLOCK):
    return rng.random((int(math.ceil(T / float(block))), N))


def block_permute(sig, univ, keys, block=BLOCK):
    T, N = sig.shape
    out = np.full(sig.shape, np.nan)
    fin_all = np.isfinite(sig)
    for b, b0 in enumerate(range(0, T, block)):
        b1 = min(T, b0 + block)
        cand = np.where(fin_all[b0:b1].all(axis=0) & univ[b0:b1].any(axis=0))[0]
        if len(cand) < 2:
            continue
        src = cand[np.argsort(keys[b, cand], kind="stable")]
        out[b0:b1, cand] = sig[b0:b1][:, src]
    return out


def run_null(prep, configs, n_runs, seed, start_index, kind="rotate", log=None):
    rng = np.random.default_rng(int(seed))
    T, N = prep["ret"].shape
    sigs, idxs = {}, {}
    for c in configs:
        k = (c["family"], c["L"])
        if k not in sigs:
            sigs[k] = make_signal(c["family"], c["L"], prep)
            idxs[k] = rotation_index(sigs[k])
    out = {c["id"]: [] for c in configs}
    r = np.nan_to_num(prep["ret"], nan=0.0)
    f = np.nan_to_num(prep["fund"], nan=0.0)
    mkt = prep["mkt"][1:]
    t0 = time.time()
    for run in range(int(n_runs)):
        if kind == "rotate":
            u = rng.random()
            perm = {k: rotate_signal(s, idxs[k], u) for k, s in sigs.items()}
        elif kind == "relabel":
            keys = block_keys(rng, T, N)
            perm = {k: block_permute(s, prep["univ"], keys) for k, s in sigs.items()}
        else:
            raise ValueError("未知 null 種類 %r" % (kind,))
        for c in configs:
            W = build_weights(perm[(c["family"], c["L"])], prep, c["H"])
            gross = np.einsum("ij,ij->i", W[:-1], r[1:]) - np.einsum("ij,ij->i", W[:-1], f[1:])
            hedge, _ = hedge_series(W, prep)
            s0 = start_index[c["id"]]
            out[c["id"]].append(stat_t(gross[s0:], hedge[s0:], mkt[s0:]))
        if log and ((run + 1) % 25 == 0 or run + 1 == n_runs):
            log("  null(%s)%d / %d(%.0f 秒)" % (kind, run + 1, n_runs, time.time() - t0))
    return out


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_hash():
    return _sha_file(os.path.abspath(__file__))[:32] + _sha_file(os.path.abspath(crypto_panel.__file__))[:32]


def fingerprint(prep_meta, n_runs, seed):
    blob = json.dumps(dict(method=METHOD_VERSION, source=source_hash(), panel=prep_meta, n_runs=int(n_runs), seed=int(seed)),
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def is_prereg(panel_sha, top_n, n_runs, seed):
    return bool(int(top_n) == PREREG["top_n"] and int(n_runs) == PREREG["n_runs"] and int(seed) == PREREG["seed"]
                and panel_sha == PREREG["panel_sha256"])


def null_stats(null, ids):
    out = {}
    for i in ids:
        a = np.asarray(null[i], dtype=float)
        out[i] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)) if len(a) > 1 else 0.0, n=int(len(a)),
                      p95=float(np.percentile(a, 95)) if len(a) else 0.0)
    return out


def max_z_threshold(null, ids, stats, pct=95.0):
    z = []
    for i in ids:
        sd = stats[i]["sd"]
        z.append((np.asarray(null[i], dtype=float) - stats[i]["mean"]) / sd if sd > 0 else np.zeros(len(null[i])))
    zmax = np.max(np.vstack(z), axis=0)
    return float(np.percentile(zmax, pct)), zmax


def threshold_interval(zmax, n_boot=2000, seed=1, pct=95.0):
    rng = np.random.default_rng(seed)
    zmax = np.asarray(zmax, dtype=float)
    b = [np.percentile(zmax[rng.integers(0, len(zmax), len(zmax))], pct) for _ in range(int(n_boot))]
    return float(np.percentile(b, 5)), float(np.percentile(b, 95))


def z_of(t, st):
    return float((t - max(st["mean"], 0.0)) / st["sd"]) if st.get("sd", 0) > 0 else 0.0


def judge(real_by_id, null, families=FAMILIES):
    prim = {f: cfg_id(f, s["primary"]["L"], s["primary"]["H"]) for f, s in families.items()}
    ids = [prim[f] for f in families]
    stats = null_stats(null, list(null.keys()))
    thr, zmax = max_z_threshold(null, ids, stats)
    fam = {}
    for f, spec in families.items():
        r = real_by_id[prim[f]]
        grid_ids = [cfg_id(f, g["L"], g["H"]) for g in spec["grid"]]
        grid_pos = sum(1 for g in grid_ids if real_by_id[g].get("active") and real_by_id[g]["ann_ret"] > 0)
        if not r.get("active"):
            fam[f] = dict(primary=prim[f], active=False, pass_prereg=False, grid_pos=grid_pos, grid_n=len(grid_ids))
            continue
        st = stats[prim[f]]
        z = z_of(r["t_stat"], st)
        c1 = z > thr
        c2 = r["half1_ann"] > 0 and r["half2_ann"] > 0
        c3 = grid_pos >= 3
        c4 = r["alpha_btc"] > 0 and r["alpha_mkt"] > 0
        c5 = r["ann_ret_cost2x"] > 0
        fam[f] = dict(primary=prim[f], active=True, z=float(z), threshold=thr, c1_gate=bool(c1), c2_halves=bool(c2),
                      c3_grid=bool(c3), c4_alpha=bool(c4), c5_cost2x=bool(c5), grid_pos=int(grid_pos), grid_n=len(grid_ids),
                      pass_prereg=bool(c1 and c2 and c3 and c4 and c5), null_mean=st["mean"], null_sd=st["sd"])
    return fam, thr, zmax, stats


def funding_benchmark(panel, prep):
    syms = [str(s) for s in panel["symbols"]]
    days = panel["days"]
    yr = np.array([datetime.fromtimestamp(int(d) * 86400, tz=timezone.utc).year for d in days])
    rows = {}
    series = {}
    for name in ("BTCUSDT", "ETHUSDT"):
        if name in syms:
            series[name] = panel["fund"][:, syms.index(name)]
    fin = prep["univ"] & np.isfinite(prep["fund"])
    cnt = fin.sum(axis=1)
    series["universe 等權"] = np.where(cnt > 0, np.where(fin, prep["fund"], 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan)
    for name, s in series.items():
        by = {}
        for y in sorted(set(yr.tolist())):
            m = (yr == y) & np.isfinite(s)
            if m.sum() >= 30:
                by[str(y)] = float(s[m].mean() * ANN)
        m = np.isfinite(s)
        rows[name] = dict(by_year=by, all=float(s[m].mean() * ANN) if m.any() else None,
                          neg_share=float((s[m] < 0).mean()) if m.any() else None, n=int(m.sum()))
    return rows


def _atomic_write_text(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex)
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _atomic_write_json(path, obj):
    _atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1))


def _atomic_write_df(path, df, index=False):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex)
    try:
        df.to_csv(tmp, index=index, lineterminator="\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _pct(x, d=1, sign=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return ("%+.*f%%" if sign else "%.*f%%") % (d, 100.0 * x)


def _num(x, fmt="%.2f"):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt % x


def _yn(b):
    return "✅" if b else "❌"


def render(ctx):
    fam, real, thr, thr_iv = ctx["fam"], ctx["real"], ctx["threshold"], ctx["threshold_interval"]
    rel = ctx.get("relabel_stats") or {}
    L = []
    L.append("# 幣圈永續橫截面:資金費 carry / 動能 / 反轉(A 軌)")
    L.append("")
    L.append("產生時間 %s;預先登記:`docs/G1提案_幣圈橫截面與TradFi基本面_預先登記_2026-09-30.md`(§A、§9)。" % ctx["generated_utc"])
    L.append("")
    if not ctx["prereg_run"]:
        L.append("> ⚠ **本次不是預先登記的正式設定**(universe 檔數 / 次數 / 種子 / 面板雜湊至少一項不同)。以下數字只供探索,不算通過或未通過。")
        L.append("")
    n_pass = sum(1 for f in fam.values() if f.get("pass_prereg"))
    L.append("## 結論")
    L.append("")
    L.append("- **通過預先登記條件的家族:%d / %d。**" % (n_pass, len(fam)))
    for f, j in fam.items():
        r = real[j["primary"]]
        if not j.get("active"):
            L.append("- `%s`:沒有任何持倉日,無法評估。" % f)
            continue
        L.append("- `%s`(%s,主參數 L%d H%d):年化淨報酬 %s、Sharpe %.2f、扣掉市場曝險後的 t %.2f、z %.2f(門檻 %.2f)→ %s" % (
            f, FAMILIES[f]["label"], r["L"], r["H"], _pct(r["ann_ret"]), r["sharpe"], r["t_stat"], j["z"], thr,
            "**通過**" if j["pass_prereg"] else "未通過"))
    L.append("")
    L.append("## 資料與設定")
    L.append("")
    pm = ctx["panel_meta"]
    L.append("- 面板:%s ~ %s,%d 檔加密永續(含已下市 %d 檔),sha256 `%s`。" % (
        pm["first_day"], pm["last_day"], pm["n_symbols"], ctx["n_dead"], pm["sha256"][:12]))
    L.append("- universe:每日成交額前 %d 名、存活 ≥ %d 天;曾入選 %d 檔,其中已下市 %d 檔;每日檔數中位 %d。資金費覆蓋率 %.2f%%。" % (
        ctx["top_n"], MIN_HIST, ctx["n_ever"], ctx["n_ever_dead"], ctx["univ_median"], 100 * ctx["fund_cov"]))
    L.append("- 成本 %.2f%% / 邊;多空各 0.5(總曝險 1 倍);null %d 次、種子 %d(逐檔時間旋轉,至少離原位 %d 天)。" % (
        100 * COST, ctx["n_runs"], ctx["seed"], MIN_GAP))
    r0 = real[fam[next(iter(fam))]["primary"]]
    L.append("- 主閘門檻 z = %.2f(抽樣區間 %.2f ~ %.2f)。同期市場:universe 等權年化 %s、BTC 年化 %s。" % (
        thr, thr_iv[0], thr_iv[1], _pct(r0.get("ann_mkt")), _pct(r0.get("ann_btc"))))
    L.append("")
    L.append("## 家族判定(主參數)")
    L.append("")
    L.append("| 家族 | 主參數 | 期間 | 年化淨 | 波動 | Sharpe | 淨 t | 扣市場後 t | null 平均 / 標準差 | z | 主閘 | 兩半 | 格點為正 | alpha | 成本 ×2 | 通過 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f, j in fam.items():
        r = real[j["primary"]]
        if not j.get("active"):
            L.append("| `%s` | — | — | — | — | — | — | — | — | — | — | — | — | — | — | ❌ |" % f)
            continue
        L.append("| `%s` | L%d H%d | %s ~ %s | %s | %s | %.2f | %.2f | %.2f | %.2f / %.2f | %.2f | %s | %s(%s / %s) | %s(%d / %d) | %s(BTC %s、市場 %s) | %s(%s) | %s |" % (
            f, r["L"], r["H"], r["first_day"], r["last_day"], _pct(r["ann_ret"]), _pct(r["ann_vol"], sign=False), r["sharpe"], r["t_net"], r["t_stat"],
            j["null_mean"], j["null_sd"], j["z"], _yn(j["c1_gate"]), _yn(j["c2_halves"]), _pct(r["half1_ann"]), _pct(r["half2_ann"]),
            _yn(j["c3_grid"]), j["grid_pos"], j["grid_n"], _yn(j["c4_alpha"]), _pct(r["alpha_btc"]), _pct(r["alpha_mkt"]),
            _yn(j["c5_cost2x"]), _pct(r["ann_ret_cost2x"]), _yn(j["pass_prereg"])))
    L.append("")
    L.append("讀法:「扣市場後 t」把組合對市場的曝險(含隨時間變動的部分)賺賠拿掉。null 是「每一檔幣把自己的訊號搬到別的時間」:"
             "null 平均為正,代表就算訊號出現的時間是亂的,光靠「固定偏向哪些幣」就有正報酬,這部分要扣掉;為負時不給加分。")
    L.append("")
    L.append("## 賺的是訊號的時機,還是固定那幾檔幣(主參數;只報告)")
    L.append("")
    L.append("| 家族 | 扣市場後 t(淨) | 時間旋轉 null:平均 → z(主閘) | 換標籤 null:平均 → z(對照) | 動態市場曝險的貢獻(年化) | 事前 beta 平均 ± 標準差 |")
    L.append("|---|---|---|---|---|---|")
    for f, j in fam.items():
        if not j.get("active"):
            continue
        r = real[j["primary"]]
        rs = rel.get(j["primary"])
        L.append("| `%s` | %.2f | %.2f → %.2f | %s | %s | %.2f ± %.2f |" % (
            f, r["t_stat"], j["null_mean"], j["z"], ("%.2f → %.2f" % (rs["mean"], z_of(r["t_stat"], rs))) if rs else "—",
            _pct(r["ann_market_exposure"]), r["beta_exante_mean"], r["beta_exante_sd"]))
    L.append("")
    L.append("讀法:「換標籤」把訊號隨機換給別的幣,連「固定偏向哪些幣」也一起打散,所以它的 z 同時包含時機與固定成員兩種來源。"
             "換標籤的 z 高、時間旋轉的 z 低 → 賺的主要是固定成員的長期差異(等於在賭那幾檔幣),不是訊號的時機。")
    L.append("")
    L.append("## 損益拆解(年化,佔本金)")
    L.append("")
    L.append("| 參數組 | 主 | 價格 | 資金費 | 成本 | 淨 | 多方價格 | 空方價格 | 多方資金費 | 空方資金費 | 每日換手 | 最大回撤 | 扣市場後 t | z |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    st = ctx["null_stats"]
    for c in ctx["configs"]:
        r = real[c["id"]]
        if not r.get("active"):
            L.append("| `%s` | %s | — | — | — | — | — | — | — | — | — | — | — | — |" % (c["id"], "★" if c["primary"] else ""))
            continue
        s = st.get(c["id"])
        L.append("| `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s | %.0f%% | %s | %.2f | %s |" % (
            c["id"], "★" if c["primary"] else "", _pct(r["ann_price"]), _pct(r["ann_fund"]), _pct(-r["ann_cost"]), _pct(r["ann_ret"]),
            _pct(r["ann_long_price"]), _pct(r["ann_short_price"]), _pct(r["ann_long_fund"]), _pct(r["ann_short_fund"]),
            100 * r["turnover_per_day"], _pct(-r["maxdd"]), r["t_stat"], _num(z_of(r["t_stat"], s)) if s else "—"))
    L.append("")
    L.append("讀法:「空方價格」為負代表被做空的那組幣在漲;「空方資金費」為正代表空方收到資金費。換手 100% = 每天把整個組合換一輪。")
    L.append("")
    L.append("## 多空兩邊的特徵(主參數;只報告)")
    L.append("")
    L.append("| 家族 | 多方相對市場的超額(年化) | 空方相對市場的超額(年化) | 多方波動度百分位 | 空方波動度百分位 | 多方 beta | 空方 beta |")
    L.append("|---|---|---|---|---|---|---|")
    for f, j in fam.items():
        if not j.get("active"):
            continue
        r = real[j["primary"]]
        L.append("| `%s` | %s | %s | %s | %s | %s | %s |" % (
            f, _pct(r.get("ann_long_excess")), _pct(r.get("ann_short_excess")), _num(r.get("long_volrank")), _num(r.get("short_volrank")),
            _num(r.get("long_beta")), _num(r.get("short_beta"))))
    L.append("")
    L.append("讀法:「多方超額」= 做多那組幣的平均報酬 − 市場;「空方超額」= 市場 − 被做空那組幣的平均報酬(正 = 做空那組確實比市場差)。"
             "波動度百分位 0.5 = 跟 universe 中位數一樣;兩邊差很多代表這個策略同時在賭波動度。")
    L.append("")
    L.append("## 逐年淨報酬(主參數;當年損益加總,佔本金)")
    L.append("")
    ys = sorted({y for j in fam.values() if j.get("active") for y in real[j["primary"]]["years"]})
    L.append("| 家族 | " + " | ".join(ys) + " |")
    L.append("|---|" + "---|" * len(ys))
    for f, j in fam.items():
        if not j.get("active"):
            continue
        r = real[j["primary"]]
        L.append("| `%s` | " % f + " | ".join(_pct(r["years"][y]["ret"]) if y in r["years"] else "—" for y in ys) + " |")
    L.append("")
    if ctx.get("robust"):
        L.append("## universe 大小的穩健性(只報告,不進閘;主參數)")
        L.append("")
        L.append("| 家族 | 前 30 名:年化淨 / Sharpe / 扣市場後 t | 前 50 名(主) | 前 100 名 |")
        L.append("|---|---|---|---|")
        for f, j in fam.items():
            cells = []
            for top in (30, 50, 100):
                r = (real[j["primary"]] if j.get("active") else None) if top == ctx["top_n"] else ctx["robust"].get(str(top), {}).get(f)
                cells.append("%s / %.2f / %.2f" % (_pct(r["ann_ret"]), r["sharpe"], r["t_stat"]) if r and r.get("active") else "—")
            L.append("| `%s` | %s | %s | %s |" % (f, cells[0], cells[1], cells[2]))
        L.append("")
    fb = ctx.get("funding_benchmark") or {}
    if fb:
        L.append("## 資金費本身有多少(不帶訊號的基準:現貨多 + 永續空,只收資金費)")
        L.append("")
        yrs = sorted({y for v in fb.values() for y in v["by_year"]})
        L.append("| 標的 | " + " | ".join(yrs) + " | 全期 | 資金費為負的天數比例 |")
        L.append("|---|" + "---|" * (len(yrs) + 2))
        for name, v in fb.items():
            L.append("| %s | " % name + " | ".join(_pct(v["by_year"].get(y)) for y in yrs) + " | %s | %s |" % (
                _pct(v["all"]), "—" if v["neg_share"] is None else "%.0f%%" % (100 * v["neg_share"])))
        L.append("")
        L.append("這是「永續空方每年收到的資金費」,未扣進出成本,也沒算現貨那一邊佔用的本金(實際對本金的報酬約為表列的六到八成)。"
                 "本 bot 只做永續,做不了現貨對沖;列出來是為了說明資金費這筆錢的量級。")
        L.append("")
    L.append("## 方法與已知限制")
    L.append("")
    L.append("- 主閘的 null 是「逐檔時間旋轉」:每檔幣自己的訊號分布、持續性、長期水準都不變,只有出現的時間被打散。"
             "審查(AR-31)實測:原設計(把訊號換給別的幣)在「資金費高低跟幣的波動度有關、但每一檔都沒有超額報酬」的合成世界會誤報 44%;"
             "改成時間旋轉後的量測見預先登記 §9。")
    L.append("- 代價:如果某個策略賺的是「固定那幾檔幣長期如此」(例如某些幣的資金費永遠偏高而價格並不補償),這個閘不會放行。"
             "那種報酬的有效樣本數是「幾檔幣」而不是「幾天」,六年資料分不出是真的還是運氣;對照欄的換標籤 z 會顯示它有多大。")
    L.append("- 執行假設:每天 00:00 UTC 後以日收盤價成交、滑價 0.02%。排名 30 名以後的幣實際滑價可能更大(條件 5 用成本加倍檢查)。")
    L.append("- 未納入:最小下單金額、槓桿上限、保證金佔用、下市公告到下市之間的流動性惡化、中途停牌後的跳空(面板裡沒有這種情況;若有會直接報錯)。")
    L.append("- 主參數沒過但格點裡別組較好,**不算通過**。檢定力:Sharpe 低於約 0.9 的真實優勢,這個檢定大概率分不出來。")
    L.append("- 即使通過也不會自動上線:現有 bot 做不了多空籃子,需要新的組合層模組與使用者決定(預先登記 §7)。")
    L.append("")
    return "\n".join(L)


def run(out_dir, n_runs, seed, top_n=TOP_N, report_only=False, cache=None, log=print):
    cache = cache or crypto_panel.CACHE
    panel = crypto_panel.load_panel(cache)
    pmeta = crypto_panel.load_meta(cache)
    if crypto_panel.panel_hash(panel) != pmeta["sha256"]:
        raise RuntimeError("面板雜湊與 panel_meta.json 不符(檔案被動過?)— fail-loud")
    prep = prepare(panel, top_n=top_n)
    cov = check_inputs(prep, pmeta)
    configs = all_configs()
    log("[1/3] 真實策略:%d 組(universe 前 %d 名;%d 日 × %d 檔)" % (len(configs), top_n, prep["ret"].shape[0], prep["ret"].shape[1]))
    real = {c["id"]: evaluate(prep, c) for c in configs}
    prep_meta = dict(sha256=pmeta["sha256"], top_n=int(top_n), min_hist=MIN_HIST, vol_win=VOL_WIN)
    fp = fingerprint(prep_meta, n_runs, seed)
    null_path = os.path.join(out_dir, "null.json")
    if report_only:
        if not os.path.exists(null_path):
            raise RuntimeError("--report-only 但找不到 %s" % null_path)
        with open(null_path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("fingerprint") != fp:
            raise RuntimeError("null 指紋不符(面板 / 程式 / 次數 / 種子變了):不能沿用,請重跑 null")
        null, relabel = saved["t"], saved.get("t_relabel") or {}
    else:
        start_index = {c["id"]: (real[c["id"]]["start_index"] if real[c["id"]].get("active") else 0) for c in configs}
        log("[2/3] null %d 次(種子 %d):逐檔時間旋轉(主閘,12 組)+ 區塊換標籤(對照,主參數 3 組)" % (n_runs, seed))
        null = run_null(prep, configs, n_runs, seed, start_index, kind="rotate", log=log)
        relabel = run_null(prep, primary_configs(), n_runs, seed, start_index, kind="relabel", log=log)
        _atomic_write_json(null_path, dict(fingerprint=fp, n_runs=int(n_runs), seed=int(seed), t=null, t_relabel=relabel))
    fam, thr, zmax, stats = judge(real, null)
    relabel_stats = null_stats(relabel, list(relabel.keys())) if relabel else {}
    log("[3/3] 穩健性與報告")
    robust = {}
    for top in (30, 100):
        if top == top_n:
            continue
        pr = prepare(panel, top_n=top)
        robust[str(top)] = {}
        for f, spec in FAMILIES.items():
            c = dict(family=f, L=spec["primary"]["L"], H=spec["primary"]["H"], id=cfg_id(f, spec["primary"]["L"], spec["primary"]["H"]), primary=True)
            r = evaluate(pr, c)
            robust[str(top)][f] = {k: v for k, v in r.items() if not k.startswith("_")}
    last_alive = np.array([np.where(panel["alive"][:, j])[0][-1] for j in range(panel["alive"].shape[1])])
    dead_full = last_alive < panel["alive"].shape[0] - 8
    univ_full = crypto_panel.universe_mask(panel, top_n=top_n)
    ever = univ_full.any(axis=0)
    cnt = prep["univ"].sum(axis=1)
    ctx = dict(generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), fam=fam, real=real, threshold=thr,
               threshold_interval=threshold_interval(zmax), panel_meta=pmeta, n_dead=int(dead_full.sum()), top_n=int(top_n),
               n_ever=int(ever.sum()), n_ever_dead=int((ever & dead_full).sum()),
               univ_median=int(np.median(cnt[cnt > 0])) if (cnt > 0).any() else 0, fund_cov=cov,
               n_runs=len(next(iter(null.values()))), seed=int(seed), null_stats=stats, relabel_stats=relabel_stats, configs=configs, robust=robust,
               funding_benchmark=funding_benchmark(panel, prep), prereg_run=is_prereg(pmeta["sha256"], top_n, n_runs, seed))
    _atomic_write_text(os.path.join(out_dir, "report.md"), render(ctx))
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in real.items()}
    _atomic_write_json(os.path.join(out_dir, "results.json"), dict(
        generated_utc=ctx["generated_utc"], fingerprint=fp, prereg_run=ctx["prereg_run"], threshold=thr, threshold_interval=ctx["threshold_interval"],
        families=fam, configs=clean, null_stats=stats, relabel_stats=relabel_stats, robust=robust, funding_benchmark=ctx["funding_benchmark"],
        panel=dict(sha256=pmeta["sha256"], first_day=pmeta["first_day"], last_day=pmeta["last_day"], n_symbols=pmeta["n_symbols"]),
        universe=dict(top_n=int(top_n), n_ever=ctx["n_ever"], n_ever_dead=ctx["n_ever_dead"], fund_coverage=cov,
                      fund_missing=funding_missing_by_symbol(prep))))
    rows = []
    for f, j in fam.items():
        r = real[j["primary"]]
        if r.get("active"):
            rows.append(pd.DataFrame({"day": [crypto_panel._day_str(d) for d in r["_days"]], "family": f, "net": r["_net"]}))
    if rows:
        _atomic_write_df(os.path.join(out_dir, "daily_primary.csv"), pd.concat(rows, ignore_index=True))
    for f, j in fam.items():
        if j.get("active"):
            log("  %-9s z %.2f(門檻 %.2f)扣市場後 t %.2f 年化 %s → %s" % (f, j["z"], thr, real[j["primary"]]["t_stat"], _pct(real[j["primary"]]["ann_ret"]),
                                                            "通過" if j["pass_prereg"] else "未通過"))
    if not ctx["prereg_run"]:
        log("  ⚠ 本次不是預先登記的正式設定,結果只供探索")
    return ctx


def _syn_panel(T=700, N=40, seed=1, mom_edge=0.0, dead=(), fund_missing=(), vol_tilt=0.0, carry_edge=False):
    rng = np.random.default_rng(seed)
    days = np.arange(19000, 19000 + T, dtype="int64")
    sig_j = np.full(N, 0.04) if not vol_tilt else 0.02 * np.exp(np.linspace(0.0, 1.6, N))
    f = np.zeros((T, N))
    base = 0.0 if not vol_tilt else -0.0006 * (np.log(sig_j) - np.log(sig_j).mean())
    x = rng.normal(0, 0.0004, N)
    dyn = np.zeros((T, N))
    for t in range(T):
        x = 0.97 * x + rng.normal(0, 0.0001, N)
        dyn[t] = x
        f[t] = 0.0003 + x + base
    drift = np.zeros((T, N))
    if mom_edge:
        a = rng.normal(0, 1, N)
        for t in range(T):
            if t % 60 == 0:
                a = rng.normal(0, 1, N)
            drift[t] = mom_edge * a
    mkt = rng.normal(0.0005, 0.03, T)
    r = mkt[:, None] + rng.normal(0, 1.0, (T, N)) * sig_j[None, :] + drift
    if vol_tilt:
        r = r + vol_tilt * 0.5 * (sig_j[None, :] ** 2)
    if carry_edge:
        r = r - 8.0 * dyn
    close = 100.0 * np.cumprod(1.0 + r, axis=0)
    alive = np.ones((T, N), dtype=bool)
    for j, t_dead in dead:
        alive[t_dead:, j] = False
        close[t_dead:, j] = np.nan
    fund = f.copy()
    for j in fund_missing:
        fund[:, j] = np.nan
    fund[~alive] = np.nan
    qvol = np.tile(1e6 * (1.0 + np.arange(N))[None, :], (T, 1)).astype(float)
    qvol[~alive] = np.nan
    syms = np.array(["BTCUSDT"] + ["C%02dUSDT" % i for i in range(1, N)], dtype=object)
    return dict(days=days, symbols=syms, close=close, qvol=qvol, alive=alive, fund=fund)


def selftest():
    import tempfile
    res = []

    def check(name, ok, detail=""):
        res.append(bool(ok))
        print("  %s %s%s" % ("✅" if ok else "❌", name, (" — %s" % (detail,)) if (detail != "" and not ok) else ""))

    close = np.array([[10.0, 5.0], [11.0, 5.0], [12.1, 4.0], [12.1, 8.0], [6.05, 8.0]])
    m = signal_mom(close, 2, skip=1)
    check("signal_mom:close[d−1]/close[d−1−L] − 1(L2 skip1)", np.isnan(m[:3]).all() and abs(m[3, 0] - (12.1 / 10 - 1)) < 1e-12
          and abs(m[4, 0] - (12.1 / 11 - 1)) < 1e-12 and abs(m[4, 1] - (8.0 / 5.0 - 1)) < 1e-12, m.tolist())
    rv = signal_rev(close, 1)
    check("signal_rev:−(close[d]/close[d−L] − 1)", np.isnan(rv[0]).all() and abs(rv[4, 0] - 0.5) < 1e-12 and abs(rv[3, 1] + 1.0) < 1e-12)
    fund = np.array([[0.001, np.nan], [0.003, np.nan], [np.nan, 0.002], [0.002, 0.004]])
    sc = signal_carry(fund, 3)
    check("signal_carry:−平均、有限值 < ⌈L/2⌉ → NaN", np.isnan(sc[0, 0]) and abs(sc[1, 0] + 0.002) < 1e-12 and abs(sc[2, 0] + 0.002) < 1e-12
          and np.isnan(sc[2, 1]) and abs(sc[3, 1] + 0.003) < 1e-12, sc.tolist())
    pan = _syn_panel(T=300, N=30, seed=3)
    pr = prepare(pan, top_n=20)
    ok_causal = True
    for famname, Lval in (("xs_carry", 7), ("xs_mom", 30), ("xs_rev", 1)):
        full = make_signal(famname, Lval, pr)
        cut = 200
        pr_c = dict(pr, close=pr["close"][:cut], fund=pr["fund"][:cut])
        part = make_signal(famname, Lval, pr_c)
        ok_causal &= np.allclose(full[:cut], part, equal_nan=True)
    check("訊號無未來函數(截斷後 = 全段的前綴)", ok_causal)
    pan_c = dict(pan, close=pan["close"][:200], qvol=pan["qvol"][:200], alive=pan["alive"][:200], fund=pan["fund"][:200], days=pan["days"][:200])
    pr_cut = prepare(pan_c, top_n=20)
    check("prepare:波動度百分位與滾動 beta 無未來函數(截斷一致)", np.allclose(pr["volrank"][:200], pr_cut["volrank"], equal_nan=True)
          and np.allclose(pr["rbeta"][:200], pr_cut["rbeta"]))

    sig = np.array([np.arange(20, dtype=float)])
    univ = np.ones((1, 20), dtype=bool)
    w = target_weights(sig, univ)
    check("target_weights:多方 +0.5、空方 −0.5、各 ⌊0.2n⌋ 檔、最高訊號做多", abs(w[w > 0].sum() - 0.5) < 1e-12 and abs(w[w < 0].sum() + 0.5) < 1e-12
          and (w > 0).sum() == 4 and (w < 0).sum() == 4 and (w[0, 16:] > 0).all() and (w[0, :4] < 0).all())
    sig_t = np.array([[0.0003] * 15 + [0.0010, 0.0012] + [-0.0005, -0.0002, -0.0001]])
    w = target_weights(-sig_t, np.ones((1, 20), dtype=bool))
    check("target_weights:並列在中位數者不進任何一邊(資金費預設值)", (w[0, :15] == 0).all() and (w[0, 15:17] < 0).all() and (w[0, 17:] > 0).all()
          and abs(w[0, 15] + 0.25) < 1e-12 and abs(w[0, 17] - 0.5 / 3) < 1e-12, w.tolist())
    check("target_weights:有效檔數 < 10 → 不持倉", not target_weights(np.array([np.arange(9, dtype=float)]), np.ones((1, 9), dtype=bool)).any())
    sig_one = np.array([[1.0] * 12 + [2.0] * 3])
    check("target_weights:任一邊空 → 不持倉", not target_weights(sig_one, np.ones((1, 15), dtype=bool)).any())
    u2 = np.ones((1, 20), dtype=bool)
    u2[0, 19] = False
    w = target_weights(sig, u2)
    check("target_weights:不在 universe 的幣不持倉", w[0, 19] == 0 and (w[0, 16:19] > 0).all() and (w > 0).sum() == 3)
    rng = np.random.default_rng(0)
    same = True
    for _ in range(30):
        T_, N_ = 40, int(rng.integers(8, 60))
        sg = np.round(rng.normal(0, 1, (T_, N_)), int(rng.integers(0, 3)))
        sg[rng.random((T_, N_)) < 0.15] = np.nan
        uv = rng.random((T_, N_)) < rng.uniform(0.3, 1.0)
        a = target_weights(sg, uv)
        for t in range(T_):
            v = uv[t] & np.isfinite(sg[t])
            n_ = int(v.sum())
            exp = np.zeros(N_)
            if n_ >= MIN_NAMES:
                k_ = max(1, int(math.floor(Q * n_)))
                idx_v = np.where(v)[0]
                med_ = np.median(sg[t, idx_v])
                srt_ = idx_v[np.argsort(sg[t, idx_v], kind="stable")]
                lo_ = [j for j in srt_[:k_] if sg[t, j] < med_]
                hi_ = [j for j in srt_[n_ - k_:] if sg[t, j] > med_]
                if lo_ and hi_:
                    exp[hi_] = 0.5 / len(hi_)
                    exp[lo_] = -0.5 / len(lo_)
            same &= np.allclose(a[t], exp)
    check("target_weights:與逐列直觀寫法一致(30 組隨機輸入,含並列 / NaN)", same)

    tw = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    ov = overlap(tw, 3)
    check("overlap:H1 原樣、H3 = 最近 3 天平均", np.array_equal(overlap(tw, 1), tw) and np.allclose(ov[2], [2 / 3, 1 / 3]) and np.allclose(ov[3], [1 / 3, 2 / 3])
          and np.allclose(ov[0], [1 / 3, 0]))

    W = np.array([[0.5, -0.5], [0.5, -0.5], [0.0, 0.0]])
    ret = np.array([[np.nan, np.nan], [0.10, 0.00], [0.00, -0.20]])
    fnd = np.array([[0.0, 0.0], [0.001, 0.003], [0.002, -0.001]])
    sim = simulate(W, ret, fnd, cost=0.001)
    check("simulate:價格損益(第 1 日 +5%、第 2 日 +10%)", np.allclose(sim["price"], [0.05, 0.10]))
    check("simulate:資金費(做多付、做空收)", np.allclose(sim["fund"], [-0.5 * 0.001 + 0.5 * 0.003, -0.5 * 0.002 + 0.5 * (-0.001)]), sim["fund"].tolist())
    check("simulate:成本 = 換手 × 費率(含權重漂移)", np.allclose(sim["turn"], [1.0, 0.05]) and np.allclose(sim["cost"], [0.001, 0.00005]), sim["turn"].tolist())
    check("simulate:淨 = 價格 + 資金費 − 成本;多空拆解加總一致;兩邊曝險各 0.5", np.allclose(sim["net"], sim["price"] + sim["fund"] - sim["cost"])
          and np.allclose(sim["long_price"] + sim["short_price"], sim["price"]) and np.allclose(sim["long_fund"] + sim["short_fund"], sim["fund"])
          and np.allclose(sim["long_gross"], 0.5) and np.allclose(sim["short_gross"], 0.5))
    pan_d = _syn_panel(T=200, N=30, seed=5, dead=((3, 150),))
    pr_d = prepare(pan_d, top_n=30)
    jd = list(pr_d["symbols"]).index("C03USDT")
    Wd = build_weights(make_signal("xs_rev", 1, pr_d), pr_d, 3)
    check("下市的幣:最後存活日之後權重 = 0(重疊組合也不會繼續持有)", not Wd[150:, jd].any() and np.abs(Wd[:150, jd]).sum() > 0)

    pan0 = _syn_panel(T=500, N=30, seed=7)
    pr0 = prepare(pan0, top_n=30)
    peek = np.full(pr0["ret"].shape, np.nan)
    peek[:-1] = pr0["ret"][1:]
    Wp = build_weights(peek, pr0, 1)
    tp = nw_t(simulate(Wp, pr0["ret"], pr0["fund"], cost=0.0)["gross"][active_slice(Wp)])
    Wn = build_weights(pr0["ret"], pr0, 1)
    tn = nw_t(simulate(Wn, pr0["ret"], pr0["fund"], cost=0.0)["gross"][active_slice(Wn)])
    check("時間對齊:訊號 = 明天報酬(偷看)→ t 極大;訊號 = 今天報酬 → 無優勢", tp > 20 and abs(tn) < 3.5, (tp, tn))

    x = rng.normal(0.001, 0.01, 2000)
    t_simple = x.mean() / (x.std(ddof=0) / math.sqrt(len(x)))
    check("nw_t:lag 0 等於一般 t", abs(nw_t(x, lag=0) - t_simple) < 1e-9)
    ar = np.zeros(4000)
    e = rng.normal(0, 0.01, 4000)
    for i in range(1, 4000):
        ar[i] = 0.6 * ar[i - 1] + e[i]
    ar += 0.001
    check("nw_t:正自相關序列的 |t| 比一般 t 小", abs(nw_t(ar, lag=10)) < abs(ar.mean() / (ar.std() / math.sqrt(len(ar)))))
    y = 0.5 * x + rng.normal(0.0002, 0.002, 2000)
    a, b, ta = alpha_beta(y, x)
    check("alpha_beta:beta ≈ 0.5、alpha ≈ 0.0002 × 365", abs(b - 0.5) < 0.03 and abs(a - 0.0002 * 365) < 0.04, (a, b))
    mk = rng.normal(0.004, 0.03, 3000)
    yb = 0.4 * mk + rng.normal(0.0, 0.005, 3000)
    check("resid_t:只有市場曝險的組合,原始 t 很大、扣市場後 t 不顯著", nw_t(yb) > 4 and abs(resid_t(yb, mk)) < 2.5 and abs(resid_t(yb, mk) - alpha_beta(yb, mk)[2]) < 1e-9,
          (nw_t(yb), resid_t(yb, mk)))
    check("max_drawdown:+10%、−50%、+10% → 50%", abs(max_drawdown([0.1, -0.5, 0.1]) - 0.5) < 1e-12)
    Tb = 400
    mkb = rng.normal(0, 0.03, Tb)
    true_b = np.array([0.5, 1.0, 2.0])
    rb_in = mkb[:, None] * true_b[None, :] + rng.normal(0, 0.002, (Tb, 3))
    rb_in[:50, 2] = np.nan
    rbt = rolling_beta(rb_in, mkb)
    check("rolling_beta:估計值 ≈ 真值;資料不足 → 1.0;無未來函數", np.allclose(rbt[200], true_b, atol=0.08) and rbt[10, 0] == 1.0 and rbt[60, 2] == 1.0
          and np.allclose(rolling_beta(rb_in[:250], mkb[:250]), rbt[:250]), rbt[200].tolist())
    Td = 3000
    regime = np.sign(np.sin(np.arange(Td) / 120.0))
    mkd = rng.normal(0.0, 0.03, Td) + 0.004 * regime
    retd = np.column_stack([1.5 * mkd + rng.normal(0, 0.003, Td), 0.5 * mkd + rng.normal(0, 0.003, Td)])
    Wdyn = np.column_stack([0.5 * regime, -0.5 * regime])
    prd = dict(rbeta=rolling_beta(retd, mkd), mkt=mkd)
    gd = np.einsum("ij,ij->i", Wdyn[:-1], retd[1:])
    hd, bpd = hedge_series(Wdyn, prd)
    check("動態市場曝險:平均 beta ≈ 0 的組合,固定 beta 迴歸扣不掉(t 很大);扣事前曝險後不顯著",
          abs(bpd[200:].mean()) < 0.1 and resid_t(gd[200:], mkd[1:][200:]) > 4 and abs(stat_t(gd[200:], hd[200:], mkd[1:][200:])) < 2.5,
          (bpd[200:].mean(), resid_t(gd[200:], mkd[1:][200:]), stat_t(gd[200:], hd[200:], mkd[1:][200:])))

    sigA = make_signal("xs_carry", 7, pr0)
    idxA = rotation_index(sigA)
    rot = rotate_signal(sigA, idxA, 0.37)
    fin_same = np.array_equal(np.isfinite(rot), np.isfinite(sigA))
    col_multiset = all(np.allclose(np.sort(rot[idxA[j], j]), np.sort(sigA[idxA[j], j])) for j in range(sigA.shape[1]))
    Lj = len(idxA[0])
    s_exp = MIN_GAP + int(math.floor(0.37 * (Lj - 2 * MIN_GAP + 1)))
    check("rotate_signal:每檔幣有限值的位置不變、自己的訊號值多重集不變、移動量 = m + ⌊u × (L − 2m + 1)⌋",
          fin_same and col_multiset and np.allclose(rot[idxA[0], 0], np.roll(sigA[idxA[0], 0], s_exp)) and s_exp >= MIN_GAP and Lj - s_exp >= MIN_GAP - 1)
    rots = [rotate_signal(sigA, idxA, u) for u in (0.0, 0.999999)]
    gaps_ok = True
    for rr_ in rots:
        for j in (0, 5, 11):
            I = idxA[j]
            v0, v1 = sigA[I, j], rr_[I, j]
            sft = [s for s in range(len(I)) if np.allclose(np.roll(v0, s), v1)]
            gaps_ok &= bool(sft) and min(min(sft), len(I) - max(sft)) >= min(MIN_GAP, len(I) // 4) - 1
    check("rotate_signal:u 取兩端時仍至少離原位 min(60, L/4) 天", gaps_ok)
    Wr = build_weights(rot, pr0, 7)
    Wreal = build_weights(sigA, pr0, 7)
    check("旋轉後每天的有效名單與持倉檔數跟真實策略相同(只有成員不同)", np.array_equal((np.abs(Wr) > 0).sum(axis=1) > 0, (np.abs(Wreal) > 0).sum(axis=1) > 0)
          and active_slice(Wr).start == active_slice(Wreal).start and not np.allclose(Wr, Wreal))
    short_sig = np.full((100, 2), np.nan)
    short_sig[10:16, 0] = np.arange(6.0)
    short_sig[:, 1] = np.arange(100.0)
    rs_ = rotate_signal(short_sig, rotation_index(short_sig), 0.5)
    check("rotate_signal:有限值少於 8 筆的幣不動;長度 100 的幣 m = 25", np.allclose(rs_[10:16, 0], np.arange(6.0)) and rs_[0, 1] != 0.0
          and abs(int(np.where(rs_[:, 1] == 0.0)[0][0]) - (25 + int(0.5 * (100 - 50 + 1)))) == 0)
    keys = block_keys(np.random.default_rng(1), *sigA.shape)
    pa = block_permute(sigA, pr0["univ"], keys)
    b0, b1 = 90, 120
    cand = np.where(np.isfinite(sigA[b0:b1]).all(axis=0) & pr0["univ"][b0:b1].any(axis=0))[0]
    src = cand[np.argsort(keys[3, cand], kind="stable")]
    check("block_permute(對照 null):每天候選訊號的多重集不變、欄位整段搬移", all(np.allclose(np.sort(pa[t, cand]), np.sort(sigA[t, cand])) for t in range(b0, b1))
          and np.allclose(pa[b0:b1][:, cand], sigA[b0:b1][:, src]) and not np.allclose(pa[b0:b1][:, cand], sigA[b0:b1][:, cand]))

    pan_t = _syn_panel(T=1500, N=40, seed=31, vol_tilt=1.0)
    pr_t = prepare(pan_t, top_n=40)
    cfg_c = dict(family="xs_carry", L=7, H=7, id="xs_carry_L7_H7", primary=True)
    r_t = evaluate(pr_t, cfg_c, cost=0.0)
    si_t = {cfg_c["id"]: r_t["start_index"]}
    n_rot = np.array(run_null(pr_t, [cfg_c], 60, 9, si_t, kind="rotate")[cfg_c["id"]])
    n_rel = np.array(run_null(pr_t, [cfg_c], 60, 9, si_t, kind="relabel")[cfg_c["id"]])
    z_rot = z_of(r_t["t_stat"], dict(mean=float(n_rot.mean()), sd=float(n_rot.std(ddof=1))))
    z_rel = z_of(r_t["t_stat"], dict(mean=float(n_rel.mean()), sd=float(n_rel.std(ddof=1))))
    check("波動度傾向的世界:carry 多方波動度百分位明顯高於空方;換標籤 z 很高(誤判),時間旋轉把固定成員的報酬留在 null 裡 → z 不顯著",
          r_t["long_volrank"] > r_t["short_volrank"] + 0.2 and z_rel > 3.0 and n_rot.mean() > n_rel.mean() + 1.5 and z_rot < 2.0,
          (r_t["long_volrank"], r_t["short_volrank"], n_rel.mean(), n_rot.mean(), z_rel, z_rot))
    pan_k = _syn_panel(T=1500, N=40, seed=33, carry_edge=True)
    pr_k = prepare(pan_k, top_n=40)
    r_k = evaluate(pr_k, cfg_c)
    n_k = np.array(run_null(pr_k, [cfg_c], 60, 9, {cfg_c["id"]: r_k["start_index"]}, kind="rotate")[cfg_c["id"]])
    z_k = z_of(r_k["t_stat"], dict(mean=float(n_k.mean()), sd=float(n_k.std(ddof=1))))
    check("資金費的變動部分真的收得到:時間旋轉 null 的 z 顯著(有檢定力);null 以 0 附近為中心", z_k > 3.0 and abs(n_k.mean()) < 0.8, (z_k, n_k.mean(), n_k.std()))

    pan_m = _syn_panel(T=300, N=30, seed=9, fund_missing=(4,))
    pr_m = prepare(pan_m, top_n=30)
    check("funding_coverage:缺一檔資金費 → < 99.9%;逐符號缺日數有列出", funding_coverage(pr_m) < 0.999 and funding_coverage(pr0) == 1.0
          and funding_missing_by_symbol(pr_m).get("C04USDT", 0) > 3)
    qa0 = dict(interior_zero_volume={}, empty=[], fund_gap_days={}, big_moves=[])
    for label, prx, metax in (
            ("資金費缺口", pr_m, dict(qa=qa0)),
            ("中途停牌", pr0, dict(qa=dict(qa0, interior_zero_volume={"C05USDT": 2}))),
            ("K 線抓取失敗", pr0, dict(qa=qa0, kline_fetch_errors=[["XUSDT", "HTTP500"]]))):
        try:
            check_inputs(prx, metax)
            check("check_inputs:%s → fail-loud" % label, False)
        except RuntimeError:
            check("check_inputs:%s → fail-loud" % label, True)
    pan_g = _syn_panel(T=300, N=30, seed=9)
    pan_g["fund"][100:160, 6] = np.nan
    pr_g = prepare(pan_g, top_n=30)
    try:
        check_inputs(pr_g, dict(qa=qa0))
        check("check_inputs:單一符號 60 天資金費缺口(整體覆蓋率仍 > 99%)→ fail-loud", False)
    except RuntimeError:
        check("check_inputs:單一符號 60 天資金費缺口(整體覆蓋率仍 > 99%)→ fail-loud", funding_coverage(pr_g) > 0.99)
    check("check_inputs:乾淨面板 → 回覆蓋率 1.0", check_inputs(pr0, dict(qa=qa0)) == 1.0)

    pan_e = _syn_panel(T=900, N=40, seed=11, mom_edge=0.004)
    pr_e = prepare(pan_e, top_n=40)
    cfgs = all_configs()
    real_e = {c["id"]: evaluate(pr_e, c) for c in cfgs}
    si = {c["id"]: real_e[c["id"]]["start_index"] for c in cfgs}
    null_e = run_null(pr_e, cfgs, 40, 5, si)
    fam_e, thr_e, zmax_e, st_e = judge(real_e, null_e)
    check("植入動能:xs_mom 主參數過主閘;null 以 0 附近為中心", fam_e["xs_mom"]["c1_gate"] and abs(st_e["xs_mom_L30_H7"]["mean"]) < 0.8
          and 0.5 < st_e["xs_mom_L30_H7"]["sd"] < 1.7, (fam_e["xs_mom"], st_e["xs_mom_L30_H7"]))
    check("植入動能:xs_rev 不通過", not fam_e["xs_rev"]["pass_prereg"])
    real_0 = {c["id"]: evaluate(pr0, c) for c in cfgs}
    null_0 = run_null(pr0, cfgs, 40, 5, {c["id"]: real_0[c["id"]]["start_index"] for c in cfgs})
    fam_0, thr_0, _, _ = judge(real_0, null_0)
    check("沒有植入效應:三家族都不通過", not any(v["pass_prereg"] for v in fam_0.values()), {k: v.get("z") for k, v in fam_0.items()})
    check("門檻 ≥ 單一家族的 p95(取最大值後更嚴)", thr_0 >= 1.2, thr_0)
    a1 = run_null(pr0, primary_configs(), 5, 5, {c["id"]: real_0[c["id"]]["start_index"] for c in cfgs})
    a2 = run_null(pr0, primary_configs(), 5, 5, {c["id"]: real_0[c["id"]]["start_index"] for c in cfgs})
    check("run_null:同種子可重現;兩種 null 的結果不同", a1 == a2 and a1 != run_null(pr0, primary_configs(), 5, 5, {c["id"]: real_0[c["id"]]["start_index"] for c in cfgs}, kind="relabel"))
    try:
        run_null(pr0, primary_configs(), 2, 5, {c["id"]: 0 for c in cfgs}, kind="bogus")
        check("run_null:未知種類 → fail-loud", False)
    except ValueError:
        check("run_null:未知種類 → fail-loud", True)

    r_c = real_0["xs_carry_L7_H7"]
    check("carry:資金費損益為正(做空高資金費收錢、做多低資金費少付)", r_c["ann_fund"] > 0 and r_c["ann_short_fund"] > 0, (r_c["ann_fund"], r_c["ann_short_fund"]))
    check("evaluate:拆解加總 = 淨;成本加倍的淨 = 淨 − 成本", abs(r_c["ann_price"] + r_c["ann_fund"] - r_c["ann_cost"] - r_c["ann_ret"]) < 1e-9
          and abs(r_c["ann_ret_cost2x"] - (r_c["ann_ret"] - r_c["ann_cost"])) < 1e-9)
    check("evaluate:各邊特徵有值(波動度百分位 0~1、beta ≈ 1、事前 beta 平均 ≈ 0)", 0 < r_c["long_volrank"] < 1 and 0 < r_c["short_volrank"] < 1
          and abs(r_c["long_beta"] - 1) < 0.3 and abs(r_c["beta_exante_mean"]) < 0.2 and r_c["ann_long_excess"] is not None and r_c["ann_short_excess"] is not None)

    base = dict(active=True, t_stat=3.0, t_net=3.0, half1_ann=0.1, half2_ann=0.1, ann_ret=0.2, alpha_btc=0.1, alpha_mkt=0.1, ann_ret_cost2x=0.05)
    rng_n = np.random.default_rng(3)
    nullT = {c["id"]: list(rng_n.normal(0, 1, 200)) for c in cfgs}

    def fam_with(**over):
        rb = {c["id"]: dict(base) for c in cfgs}
        rb["xs_carry_L7_H7"].update(over)
        return judge(rb, nullT)[0]["xs_carry"]
    check("judge:全部條件成立 → 通過", fam_with()["pass_prereg"])
    check("judge:z 不過門檻 → 不通過", not fam_with(t_stat=1.0)["pass_prereg"])
    check("judge:任一半為負 → 不通過", not fam_with(half2_ann=-0.01)["pass_prereg"])
    check("judge:alpha(BTC 或市場)≤ 0 → 不通過", not fam_with(alpha_mkt=-0.01)["pass_prereg"] and not fam_with(alpha_btc=0.0)["pass_prereg"])
    check("judge:成本加倍後 ≤ 0 → 不通過", not fam_with(ann_ret_cost2x=-0.001)["pass_prereg"])
    rb = {c["id"]: dict(base) for c in cfgs}
    for g in ("xs_carry_L3_H1", "xs_carry_L3_H7"):
        rb[g]["ann_ret"] = -0.1
    check("judge:家族 4 組只有 2 組為正 → 不通過", not judge(rb, nullT)[0]["xs_carry"]["pass_prereg"] and judge(rb, nullT)[0]["xs_carry"]["grid_pos"] == 2)
    rb = {c["id"]: dict(base) for c in cfgs}
    rb["xs_mom_L7_H1"]["t_stat"] = 99.0
    rb["xs_mom_L30_H7"]["t_stat"] = 0.5
    check("judge:主參數沒過、格點裡別組很好 → 不算通過", not judge(rb, nullT)[0]["xs_mom"]["pass_prereg"])
    null_pos = {k: list(np.asarray(v) + 2.0) for k, v in nullT.items()}
    null_neg = {k: list(np.asarray(v) - 2.0) for k, v in nullT.items()}
    rbz = {c["id"]: dict(base) for c in cfgs}
    z_pos = judge(rbz, null_pos)[0]["xs_carry"]["z"]
    z_neg = judge(rbz, null_neg)[0]["xs_carry"]["z"]
    z_mid = judge(rbz, nullT)[0]["xs_carry"]["z"]
    check("judge:null 平均為正 → 從 t 扣掉;為負 → 不加分(以 0 計)", abs(z_pos - (z_mid - 2.0)) < 0.35 and abs(z_neg - z_mid) < 0.25 and z_neg < 3.0 / 0.8,
          (z_pos, z_mid, z_neg))
    zt, zm = max_z_threshold(nullT, ["xs_carry_L7_H7", "xs_mom_L30_H7", "xs_rev_L1_H1"], null_stats(nullT, list(nullT)))
    check("max_z_threshold:三家族取最大後的 p95 高於單一常態 p95(1.645)", 1.8 < zt < 2.8 and len(zm) == 200, zt)

    check("fingerprint:面板 / 次數 / 種子任一改變就不同;含程式雜湊", len({fingerprint(dict(sha256="a", top_n=50), 300, 777), fingerprint(dict(sha256="b", top_n=50), 300, 777),
                                                        fingerprint(dict(sha256="a", top_n=50), 301, 777), fingerprint(dict(sha256="a", top_n=50), 300, 778),
                                                        fingerprint(dict(sha256="a", top_n=30), 300, 777)}) == 5 and len(source_hash()) == 64)
    ps = PREREG["panel_sha256"]
    check("is_prereg:universe 檔數 / 次數 / 種子 / 面板雜湊任一不同 → 否", is_prereg(ps, 50, 300, 777) and not is_prereg(ps, 30, 300, 777)
          and not is_prereg(ps, 50, 299, 777) and not is_prereg(ps, 50, 300, 1) and not is_prereg("x", 50, 300, 777))
    with tempfile.TemporaryDirectory() as td:
        cache = os.path.join(td, "cache")
        crypto_panel.save_panel(pan_e, qa0, cache=cache)
        out = os.path.join(td, "out")
        ctx = run(out, 12, 5, top_n=30, cache=cache, log=lambda *a: None)
        rep = open(os.path.join(out, "report.md"), encoding="utf-8").read()
        check("端到端:報告 / results.json / null.json / daily_primary.csv 都寫出;非正式設定有標示;有時機 / 固定成員拆解表", all(os.path.exists(os.path.join(out, n)) for n in
              ("report.md", "results.json", "null.json", "daily_primary.csv")) and "家族判定" in rep and "xs_carry" in rep and "資金費本身有多少" in rep
              and "多空兩邊的特徵" in rep and "不是預先登記的正式設定" in rep and "賺的是訊號的時機" in rep and not ctx["prereg_run"]
              and set(ctx["relabel_stats"]) == {c["id"] for c in primary_configs()})
        ctx2 = run(out, 12, 5, top_n=30, report_only=True, cache=cache, log=lambda *a: None)
        check("--report-only:沿用 null、判定一致", {k: v.get("z") for k, v in ctx2["fam"].items()} == {k: v.get("z") for k, v in ctx["fam"].items()}
              and ctx2["relabel_stats"] == ctx["relabel_stats"])
        try:
            run(out, 13, 5, top_n=30, report_only=True, cache=cache, log=lambda *a: None)
            check("--report-only:指紋不符 → 拒絕", False)
        except RuntimeError:
            check("--report-only:指紋不符 → 拒絕", True)
        crypto_panel.save_panel(pan_m, qa0, cache=cache)
        try:
            run(out, 5, 5, top_n=30, cache=cache, log=lambda *a: None)
            check("資金費覆蓋不足 → 主流程 fail-loud", False)
        except RuntimeError:
            check("資金費覆蓋不足 → 主流程 fail-loud", True)
        with np.load(os.path.join(cache, "panel.npz")) as z:
            bad = {k: z[k].copy() for k in z.files}
        bad["close"][5, 5] += 1.0
        np.savez_compressed(os.path.join(cache, "panel.npz"), **bad)
        try:
            run(out, 5, 5, top_n=30, cache=cache, log=lambda *a: None)
            check("面板被動過(雜湊不符)→ fail-loud", False)
        except RuntimeError:
            check("面板被動過(雜湊不符)→ fail-loud", True)
    fbm = funding_benchmark(pan0, pr0)
    check("funding_benchmark:BTC 與 universe 平均的年化資金費 ≈ 0.0003 × 365", abs(fbm["BTCUSDT"]["all"] - 0.0003 * 365) < 0.08
          and abs(fbm["universe 等權"]["all"] - 0.0003 * 365) < 0.03, (fbm["BTCUSDT"]["all"], fbm["universe 等權"]["all"]))

    ok = all(res)
    print("xs_lab: %d/%d 通過" % (sum(res), len(res)))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="幣圈永續橫截面實驗室(A 軌)")
    ap.add_argument("--null-runs", type=int, default=PREREG["n_runs"])
    ap.add_argument("--seed", type=int, default=PREREG["seed"])
    ap.add_argument("--top-n", type=int, default=PREREG["top_n"])
    ap.add_argument("--out-dir", default=os.path.join(HERE, "research_out", "xs_lab"))
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if selftest() else 1
    run(a.out_dir, a.null_runs, a.seed, top_n=a.top_n, report_only=a.report_only)
    print("報告:%s" % os.path.join(a.out_dir, "report.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
