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
TOP_N = 50
MIN_HIST = 60
VOL_WIN = 30
METHOD_VERSION = "xs_lab-1"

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
    s = np.where(valid, sig, np.nan)
    med = np.full(T, np.nan)
    has = n > 0
    if has.any():
        med[has] = np.nanmedian(s[has], axis=1)
    k = np.where(n >= int(min_names), np.maximum(1, np.floor(q * n)).astype(int), 0)
    key = np.where(valid, s, np.inf)
    order = np.argsort(key, axis=1, kind="stable")
    rank = np.empty((T, N), dtype=np.int64)
    rank[np.arange(T)[:, None], order] = np.arange(N)[None, :]
    with np.errstate(invalid="ignore"):
        short = valid & (rank < k[:, None]) & (s < med[:, None])
        long_ = valid & (rank >= (n - k)[:, None]) & (s > med[:, None])
    nl, ns = long_.sum(axis=1), short.sum(axis=1)
    ok = (nl > 0) & (ns > 0)
    w = np.zeros((T, N))
    with np.errstate(divide="ignore", invalid="ignore"):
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
    price = np.einsum("ij,ij->i", W[:-1], r[1:])
    fpnl = -np.einsum("ij,ij->i", W[:-1], f[1:])
    drift = np.zeros_like(W)
    drift[1:] = W[:-1] * (1.0 + r[1:])
    turn = np.abs(W - drift).sum(axis=1)[:-1]
    c = cost * turn
    long_price = np.einsum("ij,ij->i", np.maximum(W[:-1], 0.0), r[1:])
    short_price = np.einsum("ij,ij->i", np.minimum(W[:-1], 0.0), r[1:])
    long_fund = -np.einsum("ij,ij->i", np.maximum(W[:-1], 0.0), f[1:])
    short_fund = -np.einsum("ij,ij->i", np.minimum(W[:-1], 0.0), f[1:])
    gross = price + fpnl
    return dict(price=price, fund=fpnl, cost=c, turn=turn, gross=gross, net=gross - c,
                long_price=long_price, short_price=short_price, long_fund=long_fund, short_fund=short_fund,
                gross_exposure=np.abs(W[:-1]).sum(axis=1))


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


def prepare(panel, top_n=TOP_N, min_hist=MIN_HIST, vol_win=VOL_WIN):
    univ_full = crypto_panel.universe_mask(panel, top_n=top_n, min_hist=min_hist, vol_win=vol_win)
    keep = univ_full.any(axis=0)
    close, alive = panel["close"][:, keep], panel["alive"][:, keep]
    ret = np.full(close.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret[1:] = np.where(alive[1:] & alive[:-1], close[1:] / close[:-1] - 1.0, np.nan)
    univ = univ_full[:, keep]
    mkt = np.full(close.shape[0], np.nan)
    cnt = univ[:-1].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mkt[1:] = np.where(cnt > 0, np.nansum(np.where(univ[:-1], np.nan_to_num(ret[1:], nan=0.0), 0.0), axis=1) / np.maximum(cnt, 1), np.nan)
    syms = [str(s) for s in panel["symbols"]]
    btc = np.full(close.shape[0], np.nan)
    if "BTCUSDT" in syms:
        j = syms.index("BTCUSDT")
        c, a = panel["close"][:, j], panel["alive"][:, j]
        with np.errstate(divide="ignore", invalid="ignore"):
            btc[1:] = np.where(a[1:] & a[:-1], c[1:] / c[:-1] - 1.0, np.nan)
    return dict(days=panel["days"], symbols=np.array(syms, dtype=object)[keep], close=close, alive=alive,
                fund=panel["fund"][:, keep], univ=univ, ret=ret, mkt=mkt, btc=btc,
                top_n=int(top_n), min_hist=int(min_hist), vol_win=int(vol_win))


def funding_coverage(prep):
    u = prep["univ"]
    tot = int(u.sum())
    return (float((u & np.isfinite(prep["fund"])).sum()) / tot) if tot else 0.0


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
    h = n // 2
    p = perf(net)
    a_btc, b_btc, t_btc = alpha_beta(net, prep["btc"][1:][sl])
    a_mkt, b_mkt, t_mkt = alpha_beta(net, prep["mkt"][1:][sl])
    net2 = gross - 2.0 * sim["cost"][sl]
    years = {}
    yr = np.array([datetime.fromtimestamp(int(d) * 86400, tz=timezone.utc).year for d in days])
    for y in sorted(set(yr.tolist())):
        m = yr == y
        years[str(y)] = dict(n=int(m.sum()), ret=float(net[m].sum()), sharpe=perf(net[m])["sharpe"] if m.sum() > 20 else None)
    out = dict(
        id=cfg["id"], family=cfg["family"], L=cfg["L"], H=cfg["H"], primary=cfg["primary"], active=True,
        first_day=crypto_panel._day_str(days[0]), last_day=crypto_panel._day_str(days[-1]), n_days=n,
        ann_ret=p["ann_ret"], ann_vol=p["ann_vol"], sharpe=p["sharpe"], t_net=p["t"], maxdd=p["maxdd"],
        t_gross=nw_t(gross),
        ann_price=float(sim["price"][sl].mean() * ANN), ann_fund=float(sim["fund"][sl].mean() * ANN),
        ann_cost=float(sim["cost"][sl].mean() * ANN), turnover_per_day=float(sim["turn"][sl].mean()),
        gross_exposure=float(sim["gross_exposure"][sl].mean()),
        ann_long_price=float(sim["long_price"][sl].mean() * ANN), ann_short_price=float(sim["short_price"][sl].mean() * ANN),
        ann_long_fund=float(sim["long_fund"][sl].mean() * ANN), ann_short_fund=float(sim["short_fund"][sl].mean() * ANN),
        half1_ann=float(net[:h].mean() * ANN), half2_ann=float(net[h:].mean() * ANN),
        half1_sharpe=perf(net[:h])["sharpe"], half2_sharpe=perf(net[h:])["sharpe"],
        alpha_btc=a_btc, beta_btc=b_btc, t_alpha_btc=t_btc, alpha_mkt=a_mkt, beta_mkt=b_mkt, t_alpha_mkt=t_mkt,
        ann_ret_cost2x=float(net2.mean() * ANN), t_cost2x=nw_t(net2),
        ann_mkt=float(np.nanmean(prep["mkt"][1:][sl]) * ANN), ann_btc=float(np.nanmean(prep["btc"][1:][sl]) * ANN),
        years=years, start_index=int(sl.start))
    out["_net"], out["_days"] = net, days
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


def run_null(prep, configs, n_runs, seed, start_index, log=None):
    rng = np.random.default_rng(int(seed))
    T, N = prep["ret"].shape
    sigs = {}
    for c in configs:
        k = (c["family"], c["L"])
        if k not in sigs:
            sigs[k] = make_signal(c["family"], c["L"], prep)
    out = {c["id"]: [] for c in configs}
    t0 = time.time()
    for run in range(int(n_runs)):
        keys = block_keys(rng, T, N)
        perm = {k: block_permute(s, prep["univ"], keys) for k, s in sigs.items()}
        for c in configs:
            W = build_weights(perm[(c["family"], c["L"])], prep, c["H"])
            sim = simulate(W, prep["ret"], prep["fund"], cost=0.0)
            out[c["id"]].append(nw_t(sim["gross"][start_index[c["id"]]:]))
        if log and ((run + 1) % 25 == 0 or run + 1 == n_runs):
            log("  null %d / %d(%.0f 秒)" % (run + 1, n_runs, time.time() - t0))
    return out


def fingerprint(prep_meta, n_runs, seed):
    blob = json.dumps(dict(method=METHOD_VERSION, panel=prep_meta, n_runs=int(n_runs), seed=int(seed), cost=COST, q=Q,
                           min_names=MIN_NAMES, nw_lag=NW_LAG, block=BLOCK,
                           grid={f: s["grid"] for f, s in FAMILIES.items()}), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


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
        z = (r["t_net"] - st["mean"]) / st["sd"] if st["sd"] > 0 else 0.0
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


def _pct(x, d=1):
    return "—" if x is None else ("%+.*f%%" % (d, 100.0 * x))


def _yn(b):
    return "✅" if b else "❌"


def render(ctx):
    fam, real, thr, thr_iv = ctx["fam"], ctx["real"], ctx["threshold"], ctx["threshold_interval"]
    L = []
    L.append("# 幣圈永續橫截面:資金費 carry / 動能 / 反轉(A 軌)")
    L.append("")
    L.append("產生時間 %s;預先登記:`docs/G1提案_幣圈橫截面與TradFi基本面_預先登記_2026-09-30.md`。" % ctx["generated_utc"])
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
        L.append("- `%s`(%s,主參數 L%d H%d):年化淨報酬 %s、Sharpe %.2f、淨 t %.2f、z %.2f(門檻 %.2f)→ %s" % (
            f, FAMILIES[f]["label"], r["L"], r["H"], _pct(r["ann_ret"]), r["sharpe"], r["t_net"], j["z"], thr,
            "**通過**" if j["pass_prereg"] else "未通過"))
    L.append("")
    L.append("## 資料與設定")
    L.append("")
    pm = ctx["panel_meta"]
    L.append("- 面板:%s ~ %s,%d 檔加密永續(含已下市 %d 檔),sha256 `%s`。" % (
        pm["first_day"], pm["last_day"], pm["n_symbols"], ctx["n_dead"], pm["sha256"][:12]))
    L.append("- universe:每日成交額前 %d 名、存活 ≥ %d 天;曾入選 %d 檔,其中已下市 %d 檔;每日檔數中位 %d。資金費覆蓋率 %.1f%%。" % (
        ctx["top_n"], MIN_HIST, ctx["n_ever"], ctx["n_ever_dead"], ctx["univ_median"], 100 * ctx["fund_cov"]))
    L.append("- 成本 %.2f%% / 邊;多空各 0.5(總曝險 1 倍);null %d 次、種子 %d、區塊 %d 天。" % (100 * COST, ctx["n_runs"], ctx["seed"], BLOCK))
    L.append("- 主閘門檻 z = %.2f(抽樣區間 %.2f ~ %.2f)。同期市場:universe 等權年化 %s、BTC 年化 %s。" % (
        thr, thr_iv[0], thr_iv[1], _pct(real[fam[next(iter(fam))]["primary"]].get("ann_mkt")), _pct(real[fam[next(iter(fam))]["primary"]].get("ann_btc"))))
    L.append("")
    L.append("## 家族判定(主參數)")
    L.append("")
    L.append("| 家族 | 主參數 | 期間 | 年化淨 | 波動 | Sharpe | 淨 t | null 平均 / 標準差 | z | 主閘 | 兩半 | 格點為正 | alpha | 成本 ×2 | 通過 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f, j in fam.items():
        r = real[j["primary"]]
        if not j.get("active"):
            L.append("| `%s` | — | — | — | — | — | — | — | — | — | — | — | — | — | ❌ |" % f)
            continue
        L.append("| `%s` | L%d H%d | %s ~ %s | %s | %s | %.2f | %.2f | %.2f / %.2f | %.2f | %s | %s(%s / %s) | %s(%d / %d) | %s(BTC %s、市場 %s) | %s(%s) | %s |" % (
            f, r["L"], r["H"], r["first_day"], r["last_day"], _pct(r["ann_ret"]), _pct(r["ann_vol"]), r["sharpe"], r["t_net"],
            j["null_mean"], j["null_sd"], j["z"], _yn(j["c1_gate"]), _yn(j["c2_halves"]), _pct(r["half1_ann"]), _pct(r["half2_ann"]),
            _yn(j["c3_grid"]), j["grid_pos"], j["grid_n"], _yn(j["c4_alpha"]), _pct(r["alpha_btc"]), _pct(r["alpha_mkt"]),
            _yn(j["c5_cost2x"]), _pct(r["ann_ret_cost2x"]), _yn(j["pass_prereg"])))
    L.append("")
    L.append("## 損益拆解(年化,佔本金)")
    L.append("")
    L.append("| 參數組 | 主 | 價格 | 資金費 | 成本 | 淨 | 多方價格 | 空方價格 | 多方資金費 | 空方資金費 | 每日換手 | 最大回撤 | 淨 t | null z |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    st = ctx["null_stats"]
    for c in ctx["configs"]:
        r = real[c["id"]]
        if not r.get("active"):
            L.append("| `%s` | %s | — | — | — | — | — | — | — | — | — | — | — | — |" % (c["id"], "★" if c["primary"] else ""))
            continue
        s = st.get(c["id"], {})
        z = ((r["t_net"] - s["mean"]) / s["sd"]) if s.get("sd") else float("nan")
        L.append("| `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s | %.0f%% | %s | %.2f | %.2f |" % (
            c["id"], "★" if c["primary"] else "", _pct(r["ann_price"]), _pct(r["ann_fund"]), _pct(-r["ann_cost"]), _pct(r["ann_ret"]),
            _pct(r["ann_long_price"]), _pct(r["ann_short_price"]), _pct(r["ann_long_fund"]), _pct(r["ann_short_fund"]),
            100 * r["turnover_per_day"], _pct(-r["maxdd"]), r["t_net"], z))
    L.append("")
    L.append("讀法:「空方價格」為負代表被做空的那組幣在漲;「空方資金費」為正代表空方收到資金費。換手 100% = 每天把整個組合換一輪。")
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
        L.append("| 家族 | 前 30 名:年化淨 / Sharpe / 淨 t | 前 50 名(主) | 前 100 名 |")
        L.append("|---|---|---|---|")
        for f, j in fam.items():
            cells = []
            for top in (30, ctx["top_n"], 100):
                r = ctx["robust"].get(str(top), {}).get(f) if top != ctx["top_n"] else (real[j["primary"]] if j.get("active") else None)
                cells.append("%s / %.2f / %.2f" % (_pct(r["ann_ret"]), r["sharpe"], r["t_net"]) if r and r.get("active") else "—")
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
    L.append("- null:每 %d 天一個區塊,區塊內把訊號欄在候選符號間對調,保留訊號的橫截面分布與持續性,破壞訊號與「自己這一檔」的對應。"
             "null 用扣成本前的 t(以 0 為中心),真實策略用扣成本後的 t 去比。" % BLOCK)
    L.append("- 執行假設:每天 00:00 UTC 後以日收盤價成交、滑價 0.02%。排名 30 名以後的幣實際滑價可能更大(條件 5 用成本加倍檢查)。")
    L.append("- 未納入:最小下單金額、槓桿上限、保證金佔用、下市公告到下市之間的流動性惡化。")
    L.append("- 主參數沒過但格點裡別組較好,**不算通過**。")
    L.append("- 檢定力:Sharpe 低於約 0.9 的真實優勢,這個檢定大概率分不出來。")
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
    cov = funding_coverage(prep)
    if cov < 0.99:
        raise RuntimeError("universe 成員的資金費覆蓋率只有 %.1f%%(< 99%%):先跑 crypto_panel.py --fetch 補資金費" % (100 * cov))
    configs = all_configs()
    log("[1/3] 真實策略:%d 組(universe 前 %d 名;%d 日 × %d 檔)" % (len(configs), top_n, prep["ret"].shape[0], prep["ret"].shape[1]))
    real = {c["id"]: evaluate(prep, c) for c in configs}
    prep_meta = dict(sha256=pmeta["sha256"], top_n=int(top_n), min_hist=MIN_HIST, vol_win=VOL_WIN)
    fp = fingerprint(prep_meta, n_runs, seed)
    null_path = os.path.join(out_dir, "null.json")
    null = None
    if report_only:
        if not os.path.exists(null_path):
            raise RuntimeError("--report-only 但找不到 %s" % null_path)
        with open(null_path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("fingerprint") != fp:
            raise RuntimeError("null 指紋不符(面板 / 格點 / 次數 / 種子變了):不能沿用,請重跑 null")
        null = saved["t_gross"]
    else:
        start_index = {c["id"]: (real[c["id"]]["start_index"] if real[c["id"]].get("active") else 0) for c in configs}
        log("[2/3] null %d 次(種子 %d)" % (n_runs, seed))
        null = run_null(prep, configs, n_runs, seed, start_index, log=log)
        _atomic_write_json(null_path, dict(fingerprint=fp, n_runs=int(n_runs), seed=int(seed), t_gross=null))
    fam, thr, zmax, stats = judge(real, null)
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
               n_runs=len(next(iter(null.values()))), seed=int(seed), null_stats=stats, configs=configs, robust=robust,
               funding_benchmark=funding_benchmark(panel, prep))
    _atomic_write_text(os.path.join(out_dir, "report.md"), render(ctx))
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in real.items()}
    _atomic_write_json(os.path.join(out_dir, "results.json"), dict(
        generated_utc=ctx["generated_utc"], fingerprint=fp, threshold=thr, threshold_interval=ctx["threshold_interval"],
        families=fam, configs=clean, null_stats=stats, robust=robust, funding_benchmark=ctx["funding_benchmark"],
        panel=dict(sha256=pmeta["sha256"], first_day=pmeta["first_day"], last_day=pmeta["last_day"], n_symbols=pmeta["n_symbols"]),
        universe=dict(top_n=int(top_n), n_ever=ctx["n_ever"], n_ever_dead=ctx["n_ever_dead"], fund_coverage=cov)))
    rows = []
    for f, j in fam.items():
        r = real[j["primary"]]
        if r.get("active"):
            rows.append(pd.DataFrame({"day": [crypto_panel._day_str(d) for d in r["_days"]], "family": f, "net": r["_net"]}))
    if rows:
        _atomic_write_df(os.path.join(out_dir, "daily_primary.csv"), pd.concat(rows, ignore_index=True))
    for f, j in fam.items():
        if j.get("active"):
            log("  %-9s z %.2f(門檻 %.2f)淨 t %.2f 年化 %s → %s" % (f, j["z"], thr, real[j["primary"]]["t_net"], _pct(real[j["primary"]]["ann_ret"]),
                                                         "通過" if j["pass_prereg"] else "未通過"))
    return ctx


def _syn_panel(T=700, N=40, seed=1, mom_edge=0.0, dead=(), fund_missing=()):
    rng = np.random.default_rng(seed)
    days = np.arange(19000, 19000 + T, dtype="int64")
    f = np.zeros((T, N))
    x = rng.normal(0, 0.0004, N)
    for t in range(T):
        x = 0.97 * x + rng.normal(0, 0.0001, N)
        f[t] = 0.0003 + x
    drift = np.zeros((T, N))
    if mom_edge:
        a = rng.normal(0, 1, N)
        for t in range(T):
            if t % 60 == 0:
                a = rng.normal(0, 1, N)
            drift[t] = mom_edge * a
    mkt = rng.normal(0.0005, 0.03, T)
    r = mkt[:, None] + rng.normal(0, 0.04, (T, N)) + drift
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
    check("simulate:淨 = 價格 + 資金費 − 成本;多空拆解加總一致", np.allclose(sim["net"], sim["price"] + sim["fund"] - sim["cost"])
          and np.allclose(sim["long_price"] + sim["short_price"], sim["price"]) and np.allclose(sim["long_fund"] + sim["short_fund"], sim["fund"]))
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

    rng = np.random.default_rng(0)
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
    check("max_drawdown:+10%、−50%、+10% → 50%", abs(max_drawdown([0.1, -0.5, 0.1]) - 0.5) < 1e-12)

    sigA = make_signal("xs_carry", 7, pr0)
    keys = block_keys(np.random.default_rng(1), *sigA.shape)
    pa = block_permute(sigA, pr0["univ"], keys)
    b0, b1 = 90, 120
    cand = np.where(np.isfinite(sigA[b0:b1]).all(axis=0) & pr0["univ"][b0:b1].any(axis=0))[0]
    same_multiset = all(np.allclose(np.sort(pa[t, cand]), np.sort(sigA[t, cand])) for t in range(b0, b1))
    moved = not np.allclose(pa[b0:b1][:, cand], sigA[b0:b1][:, cand])
    col_consistent = True
    src = cand[np.argsort(keys[3, cand], kind="stable")]
    col_consistent = np.allclose(pa[b0:b1][:, cand], sigA[b0:b1][:, src])
    check("block_permute:每天候選訊號的多重集不變、欄位整段搬移(區塊內同一對應)", same_multiset and moved and col_consistent)
    sigB = make_signal("xs_mom", 30, pr0)
    pb = block_permute(sigB, pr0["univ"], keys)
    candB = np.where(np.isfinite(sigB[b0:b1]).all(axis=0) & pr0["univ"][b0:b1].any(axis=0))[0]
    check("block_permute:同一次 run 各訊號共用亂數鍵(候選相同 → 對應相同)", np.array_equal(cand, candB)
          and np.allclose(pb[b0:b1][:, candB], sigB[b0:b1][:, src]))
    nc = np.ones(sigA.shape[1], dtype=bool)
    nc[cand] = False
    check("block_permute:非候選 → NaN", np.isnan(pa[b0:b1][:, nc]).all() if nc.any() else True)
    pan_m = _syn_panel(T=300, N=30, seed=9, fund_missing=(4,))
    pr_m = prepare(pan_m, top_n=30)
    check("funding_coverage:缺一檔資金費 → < 99%(主流程會 fail-loud)", funding_coverage(pr_m) < 0.99 and funding_coverage(pr0) == 1.0)

    pan_e = _syn_panel(T=900, N=40, seed=11, mom_edge=0.004)
    pr_e = prepare(pan_e, top_n=40)
    cfgs = all_configs()
    real_e = {c["id"]: evaluate(pr_e, c) for c in cfgs}
    si = {c["id"]: real_e[c["id"]]["start_index"] for c in cfgs}
    null_e = run_null(pr_e, cfgs, 40, 5, si)
    fam_e, thr_e, zmax_e, st_e = judge(real_e, null_e)
    check("植入動能:xs_mom 主參數過主閘;null 的 t 以 0 為中心", fam_e["xs_mom"]["c1_gate"] and abs(st_e["xs_mom_L30_H7"]["mean"]) < 0.6
          and 0.6 < st_e["xs_mom_L30_H7"]["sd"] < 1.6, (fam_e["xs_mom"], st_e["xs_mom_L30_H7"]))
    check("植入動能:xs_rev 不通過", not fam_e["xs_rev"]["pass_prereg"])
    real_0 = {c["id"]: evaluate(pr0, c) for c in cfgs}
    null_0 = run_null(pr0, cfgs, 40, 5, {c["id"]: real_0[c["id"]]["start_index"] for c in cfgs})
    fam_0, thr_0, _, _ = judge(real_0, null_0)
    check("沒有植入效應:三家族都不通過", not any(v["pass_prereg"] for v in fam_0.values()), {k: v.get("z") for k, v in fam_0.items()})
    check("門檻 ≥ 單一家族的 p95(取最大值後更嚴)", thr_0 >= 1.2, thr_0)

    r_c = real_0["xs_carry_L7_H7"]
    check("carry:資金費損益為正(做空高資金費收錢、做多低資金費少付)", r_c["ann_fund"] > 0 and r_c["ann_short_fund"] > 0, (r_c["ann_fund"], r_c["ann_short_fund"]))
    check("evaluate:拆解加總 = 淨;成本加倍的淨 = 淨 − 成本", abs(r_c["ann_price"] + r_c["ann_fund"] - r_c["ann_cost"] - r_c["ann_ret"]) < 1e-9
          and abs(r_c["ann_ret_cost2x"] - (r_c["ann_ret"] - r_c["ann_cost"])) < 1e-9)

    base = dict(active=True, t_net=3.0, half1_ann=0.1, half2_ann=0.1, ann_ret=0.2, alpha_btc=0.1, alpha_mkt=0.1, ann_ret_cost2x=0.05)
    rng_n = np.random.default_rng(3)
    nullT = {c["id"]: list(rng_n.normal(0, 1, 200)) for c in cfgs}

    def fam_with(**over):
        rb = {c["id"]: dict(base) for c in cfgs}
        rb["xs_carry_L7_H7"].update(over)
        return judge(rb, nullT)[0]["xs_carry"]
    check("judge:全部條件成立 → 通過", fam_with()["pass_prereg"])
    check("judge:z 不過門檻 → 不通過", not fam_with(t_net=1.0)["pass_prereg"])
    check("judge:任一半為負 → 不通過", not fam_with(half2_ann=-0.01)["pass_prereg"])
    check("judge:alpha(BTC 或市場)≤ 0 → 不通過", not fam_with(alpha_mkt=-0.01)["pass_prereg"] and not fam_with(alpha_btc=0.0)["pass_prereg"])
    check("judge:成本加倍後 ≤ 0 → 不通過", not fam_with(ann_ret_cost2x=-0.001)["pass_prereg"])
    rb = {c["id"]: dict(base) for c in cfgs}
    for g in ("xs_carry_L3_H1", "xs_carry_L3_H7"):
        rb[g]["ann_ret"] = -0.1
    check("judge:家族 4 組只有 2 組為正 → 不通過", not judge(rb, nullT)[0]["xs_carry"]["pass_prereg"] and judge(rb, nullT)[0]["xs_carry"]["grid_pos"] == 2)
    rb = {c["id"]: dict(base) for c in cfgs}
    rb["xs_mom_L7_H1"]["t_net"] = 99.0
    rb["xs_mom_L30_H7"]["t_net"] = 0.5
    check("judge:主參數沒過、格點裡別組很好 → 不算通過", not judge(rb, nullT)[0]["xs_mom"]["pass_prereg"])
    zt, zm = max_z_threshold(nullT, ["xs_carry_L7_H7", "xs_mom_L30_H7", "xs_rev_L1_H1"], null_stats(nullT, list(nullT)))
    check("max_z_threshold:三家族取最大後的 p95 高於單一常態 p95(1.645)", 1.8 < zt < 2.8 and len(zm) == 200, zt)

    check("fingerprint:面板 / 次數 / 種子任一改變就不同", len({fingerprint(dict(sha256="a", top_n=50), 300, 777), fingerprint(dict(sha256="b", top_n=50), 300, 777),
                                                fingerprint(dict(sha256="a", top_n=50), 301, 777), fingerprint(dict(sha256="a", top_n=50), 300, 778),
                                                fingerprint(dict(sha256="a", top_n=30), 300, 777)}) == 5)
    with tempfile.TemporaryDirectory() as td:
        cache = os.path.join(td, "cache")
        qa = dict(interior_zero_volume={}, empty=[], fund_gap_days={}, big_moves=[])
        crypto_panel.save_panel(pan_e, qa, cache=cache)
        out = os.path.join(td, "out")
        ctx = run(out, 12, 5, top_n=30, cache=cache, log=lambda *a: None)
        rep = open(os.path.join(out, "report.md"), encoding="utf-8").read()
        check("端到端:報告 / results.json / null.json / daily_primary.csv 都寫出", all(os.path.exists(os.path.join(out, n)) for n in
              ("report.md", "results.json", "null.json", "daily_primary.csv")) and "家族判定" in rep and "xs_carry" in rep and "資金費本身有多少" in rep)
        ctx2 = run(out, 12, 5, top_n=30, report_only=True, cache=cache, log=lambda *a: None)
        check("--report-only:沿用 null、判定一致", {k: v.get("z") for k, v in ctx2["fam"].items()} == {k: v.get("z") for k, v in ctx["fam"].items()})
        try:
            run(out, 13, 5, top_n=30, report_only=True, cache=cache, log=lambda *a: None)
            check("--report-only:指紋不符 → 拒絕", False)
        except RuntimeError:
            check("--report-only:指紋不符 → 拒絕", True)
        crypto_panel.save_panel(pan_m, qa, cache=cache)
        try:
            run(out, 5, 5, top_n=30, cache=cache, log=lambda *a: None)
            check("資金費覆蓋不足 → fail-loud", False)
        except RuntimeError:
            check("資金費覆蓋不足 → fail-loud", True)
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
    ap.add_argument("--null-runs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--top-n", type=int, default=TOP_N)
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
