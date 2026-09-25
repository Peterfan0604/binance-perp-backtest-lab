# -*- coding: utf-8 -*-
import numpy as np
from datetime import datetime, timedelta


def bootstrap_ci(returns, n_boot=2000, alpha=0.05, seed=12345):
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = int(r.size)
    if n == 0:
        return dict(n=0, ev=0.0, ev_lo=0.0, ev_hi=0.0, total=0.0, total_lo=0.0, total_hi=0.0,
                    ev_ci_excludes_zero=False, p_ev_le_0=1.0, n_boot=int(n_boot), alpha=float(alpha))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    samp = r[idx]
    means = samp.mean(axis=1)
    sums = samp.sum(axis=1)
    lo_q, hi_q = 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)
    ev_lo, ev_hi = (float(x) for x in np.percentile(means, [lo_q, hi_q]))
    tot_lo, tot_hi = (float(x) for x in np.percentile(sums, [lo_q, hi_q]))
    return dict(
        n=n, ev=float(r.mean()), ev_lo=ev_lo, ev_hi=ev_hi,
        total=float(r.sum()), total_lo=tot_lo, total_hi=tot_hi,
        ev_ci_excludes_zero=bool(ev_lo > 0.0 or ev_hi < 0.0),
        p_ev_le_0=float(np.mean(means <= 0.0)),
        n_boot=int(n_boot), alpha=float(alpha),
    )


def pnl_decomposition(net_with_funding, net_without_funding, cost_per_trade):
    a = np.asarray(net_with_funding, dtype=float)
    b = np.asarray(net_without_funding, dtype=float)
    if a.size != b.size:
        raise ValueError(f"pnl_decomposition: length mismatch {a.size} vs {b.size}")
    n = int(a.size)
    funding = float(a.sum() - b.sum())
    fees = float(-cost_per_trade * n)
    direction = float(b.sum() - fees)
    net = float(a.sum())
    denom = abs(direction) + abs(funding) + abs(fees)
    share = (lambda x: (x / denom) if denom > 0 else 0.0)
    return dict(n=n, direction=direction, funding=funding, fees=fees, net=net,
                direction_share=share(direction), funding_share=share(funding),
                fees_share=share(fees))


def buy_hold_return(close):
    c = np.asarray(close, dtype=float)
    c = c[np.isfinite(c) & (c > 0)]
    if c.size < 2:
        return 0.0
    return float(c[-1] / c[0] - 1.0)


def cost_stress(nets, cost_per_trade, multipliers=(1.0, 1.5, 2.0)):
    r = np.asarray(nets, dtype=float)
    r = r[np.isfinite(r)]
    n = int(r.size)
    c = float(cost_per_trade)
    base_ev = float(r.mean()) if n else 0.0
    out = []
    for k in multipliers:
        ev_k = base_ev + (1.0 - float(k)) * c
        out.append(dict(mult=float(k), ev=ev_k, total=ev_k * n, ev_positive=bool(ev_k > 0)))
    return out


def breakeven_cost_mult(nets, cost_per_trade):
    r = np.asarray(nets, dtype=float)
    r = r[np.isfinite(r)]
    n = int(r.size)
    c = float(cost_per_trade)
    ev = float(r.mean()) if n else 0.0
    if n == 0 or c <= 0:
        return dict(n=n, current_ev=ev, breakeven_mult=None, breakeven_cost=None)
    k = 1.0 + ev / c
    return dict(n=n, current_ev=ev, breakeven_mult=float(k), breakeven_cost=float(k * c))


def _side_stats(r):
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    n = int(r.size)
    if n == 0:
        return dict(n=0, ev=0.0, total=0.0, wr=0.0, pf=0.0, maxdd=0.0)
    wins = r[r > 0]
    losses = r[r <= 0]
    eq = np.concatenate([[0.0], np.cumsum(r)])
    maxdd = float((np.maximum.accumulate(eq) - eq).max())
    lsum = float(losses.sum())
    pf = (float(wins.sum()) / abs(lsum)) if lsum != 0 else (float("inf") if len(wins) else 0.0)
    return dict(n=n, ev=float(r.mean()), total=float(r.sum()),
                wr=float(len(wins)) / n, pf=pf, maxdd=maxdd)


def long_short_split(nets, sides):
    r = np.asarray(nets, dtype=float)
    sd = np.asarray(sides, dtype=float)
    if r.size != sd.size:
        raise ValueError(f"long_short_split: length mismatch {r.size} vs {sd.size}")
    lo = _side_stats(r[sd > 0])
    sh = _side_stats(r[sd < 0])
    denom = abs(lo["total"]) + abs(sh["total"])
    share = (lambda x: (x / denom) if denom > 0 else 0.0)
    return dict(long=lo, short=sh, total_net=float(np.nansum(r)),
                long_share=share(lo["total"]), short_share=share(sh["total"]))


def null_pvalue(actual, null_samples, tail="upper"):
    x = np.asarray(null_samples, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    a = float(actual)
    if n == 0:
        return dict(n_null=0, null_mean=0.0, null_std=0.0, actual=a,
                    p_value=1.0, z=0.0, percentile=None, beats_null_frac=0.0, tail=tail)
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    if tail == "lower":
        cnt = int(np.count_nonzero(x <= a))
        beats = float(np.mean(x > a))
    else:
        cnt = int(np.count_nonzero(x >= a))
        beats = float(np.mean(x < a))
    p = (1.0 + cnt) / (1.0 + n)
    z = ((a - mean) / sd) if sd > 0 else 0.0
    percentile = float(np.mean(x <= a) * 100.0)
    return dict(n_null=n, null_mean=mean, null_std=sd, actual=a,
                p_value=float(p), z=float(z), percentile=percentile,
                beats_null_frac=float(beats), tail=tail)


_SESSIONS = ("RTH", "OUT", "WEEKEND")


def _us_eastern_is_dst(dt):
    y = dt.year
    m1 = datetime(y, 3, 1)
    dst_start = datetime(y, 3, 1 + (6 - m1.weekday()) % 7 + 7, 7)
    n1 = datetime(y, 11, 1)
    dst_end = datetime(y, 11, 1 + (6 - n1.weekday()) % 7, 6)
    return dst_start <= dt < dst_end


def session_of_timestamp(ms):
    dt = datetime.utcfromtimestamp(float(ms) / 1000.0)
    et = dt - timedelta(hours=4 if _us_eastern_is_dst(dt) else 5)
    if et.weekday() >= 5:
        return "WEEKEND"
    mins = et.hour * 60 + et.minute
    return "RTH" if (9 * 60 + 30 <= mins < 16 * 60) else "OUT"


def session_split(nets, entry_times_ms):
    r = np.asarray(nets, dtype=float)
    t = np.asarray(entry_times_ms)
    if r.size != t.size:
        raise ValueError(f"session_split: length mismatch {r.size} vs {t.size}")
    labels = np.array([session_of_timestamp(x) for x in t.tolist()], dtype=object)
    out = {}
    for s in _SESSIONS:
        mask = (labels == s)
        rr = r[mask]
        out[s] = dict(n=int(rr.size), ev=float(rr.mean()) if rr.size else 0.0,
                      total=float(rr.sum()), wr=float((rr > 0).mean()) if rr.size else 0.0)
    rth_tot = out["RTH"]["total"]
    non_rth_tot = out["OUT"]["total"] + out["WEEKEND"]["total"]
    total = float(r.sum()) if r.size else 0.0
    denom = abs(rth_tot) + abs(non_rth_tot)
    share = (lambda x: (x / denom) if denom > 0 else 0.0)
    return dict(RTH=out["RTH"], OUT=out["OUT"], WEEKEND=out["WEEKEND"],
                rth_total=rth_tot, non_rth_total=non_rth_tot, total_net=total, n=int(r.size),
                rth_share=share(rth_tot), non_rth_share=share(non_rth_tot))


def btc_beta(net, btc_signed):
    y = np.asarray(net, dtype=float)
    x = np.asarray(btc_signed, dtype=float)
    if y.size != x.size:
        raise ValueError(f"btc_beta: length mismatch {y.size} vs {x.size}")
    m = np.isfinite(y) & np.isfinite(x)
    y = y[m]; x = x[m]
    n = int(y.size)
    if n == 0:
        return dict(n=0, beta=0.0, alpha=0.0, corr=0.0, r2=0.0, alpha_t=0.0,
                    strat_total=0.0, btc_total=0.0, alpha_total=0.0, beta_total=0.0,
                    beta_share=0.0, alpha_share=0.0)
    strat_total = float(y.sum()); btc_total = float(x.sum())
    ym = float(y.mean()); xm = float(x.mean())
    sxx = float(((x - xm) ** 2).sum())
    syy = float(((y - ym) ** 2).sum())
    sxy = float(((x - xm) * (y - ym)).sum())
    if n < 2 or sxx <= 0.0:
        beta = 0.0; alpha = ym; corr = 0.0; r2 = 0.0; alpha_t = 0.0
    else:
        beta = sxy / sxx
        alpha = ym - beta * xm
        corr = (sxy / float(np.sqrt(sxx * syy))) if syy > 0.0 else 0.0
        r2 = corr * corr
        sse = max(syy - beta * sxy, 0.0)
        if n > 2:
            s2 = sse / (n - 2)
            se_alpha = float(np.sqrt(s2 * (1.0 / n + (xm * xm) / sxx))) if s2 > 0 else 0.0
            alpha_t = (alpha / se_alpha) if se_alpha > 0 else 0.0
        else:
            alpha_t = 0.0
    alpha_total = float(alpha * n)
    beta_total = float(beta * btc_total)
    sh = (lambda v: (v / strat_total) if strat_total != 0 else 0.0)
    return dict(n=n, beta=float(beta), alpha=float(alpha), corr=float(corr), r2=float(r2),
                alpha_t=float(alpha_t), strat_total=strat_total, btc_total=btc_total,
                alpha_total=alpha_total, beta_total=beta_total,
                beta_share=float(sh(beta_total)), alpha_share=float(sh(alpha_total)))


def annualized_performance(nets, exit_times_ms, ann_days=365.0):
    r = np.asarray(nets, dtype=float)
    t = np.asarray(exit_times_ms)
    if r.size != t.size:
        raise ValueError(f"annualized_performance: length mismatch {r.size} vs {t.size}")
    ann = float(ann_days)
    if r.size == 0:
        return dict(n=0, sum_roi=0.0, compound_roi=0.0, span_days=0.0, n_active_days=0,
                    trades_per_year=0.0, mean_daily=0.0, vol_daily=0.0, ann_sharpe=0.0, cagr=None)
    day = np.floor(t.astype("float64") / 86400000.0).astype("int64")
    d0 = int(day.min()); d1 = int(day.max())
    ndays = int(d1 - d0 + 1)
    span_days = float(ndays)
    daily = np.zeros(ndays, dtype=float)
    np.add.at(daily, (day - d0).astype("int64"), r)
    n_active = int(np.count_nonzero(daily != 0.0))
    mean_d = float(daily.mean())
    vol_d = float(daily.std(ddof=1)) if daily.size > 1 else 0.0
    ann_sharpe = (mean_d / vol_d * float(np.sqrt(ann))) if vol_d > 0 else 0.0
    compound = float(np.prod(1.0 + r) - 1.0)
    sum_roi = float(r.sum())
    tpy = (r.size / span_days * ann) if span_days > 0 else 0.0
    cagr = ((1.0 + compound) ** (ann / span_days) - 1.0) if (span_days > 0 and (1.0 + compound) > 0.0) else None
    return dict(n=int(r.size), sum_roi=sum_roi, compound_roi=compound,
                span_days=span_days, n_active_days=n_active, trades_per_year=float(tpy),
                mean_daily=mean_d, vol_daily=vol_d, ann_sharpe=float(ann_sharpe),
                cagr=(float(cagr) if cagr is not None else None))


VALID_EXIT_REASONS = ("stop", "breakeven", "trail", "take_profit", "time_stop", "ma_revert")


def trade_ledger(recs, recs_nofund, o, h, l, c, open_time, close_time,
                 cost_per_trade, fill_model="taker"):
    if len(recs) != len(recs_nofund):
        raise ValueError(f"trade_ledger: length mismatch {len(recs)} vs {len(recs_nofund)}")
    o = np.asarray(o, dtype=float); h = np.asarray(h, dtype=float)
    l = np.asarray(l, dtype=float); c = np.asarray(c, dtype=float)
    ot = np.asarray(open_time).astype("int64"); ct = np.asarray(close_time).astype("int64")
    cost = float(cost_per_trade)
    maker = (str(fill_model) == "maker")
    rows = []
    for rec, rec_g in zip(recs, recs_nofund):
        et = int(rec["entry_time"]); xt = int(rec["exit_time"]); side = int(rec["side"])
        e_idx = int(np.searchsorted(ot, et))
        x_idx = int(np.searchsorted(ct, xt))
        if e_idx >= ot.size or ot[e_idx] != et or x_idx >= ct.size or ct[x_idx] != xt:
            raise ValueError(
                f"trade_ledger: trade times not found in df (entry={et}, exit={xt}) — recs not from this df")
        net = float(rec["net"]); net_g = float(rec_g["net"])
        funding = net - net_g
        gross = net_g + cost
        entry_px = float(c[e_idx - 1]) if (maker and e_idx >= 1) else float(o[e_idx])
        exit_px = entry_px * (1.0 + side * gross)
        seg_hi = float(h[e_idx:x_idx + 1].max()); seg_lo = float(l[e_idx:x_idx + 1].min())
        if side >= 0:
            mfe = (seg_hi - entry_px) / entry_px; mae = (seg_lo - entry_px) / entry_px
        else:
            mfe = (entry_px - seg_lo) / entry_px; mae = (entry_px - seg_hi) / entry_px
        rows.append(dict(
            entry_time=et, exit_time=xt, side=side,
            entry_px=entry_px, exit_px=exit_px,
            gross=float(gross), fee=float(-cost), funding=float(funding), net=net,
            mfe=float(mfe), mae=float(mae), hold_bars=int(x_idx - e_idx),
            reason=str(rec.get("reason", "")),
        ))
    return rows


def ledger_summary(rows):
    n = len(rows)
    reasons = {k: 0 for k in VALID_EXIT_REASONS}
    if n == 0:
        return dict(n=0, reason_counts=reasons, avg_hold_bars=0.0, median_hold_bars=0.0,
                    mean_mfe=0.0, median_mfe=0.0, mean_mae=0.0, median_mae=0.0, mean_gross=0.0,
                    capture=None, edge_ratio=None, giveback=0.0,
                    total_net=0.0, total_gross=0.0, total_funding=0.0, total_fees=0.0)
    gross = np.array([r["gross"] for r in rows], dtype=float)
    fee = np.array([r["fee"] for r in rows], dtype=float)
    funding = np.array([r["funding"] for r in rows], dtype=float)
    net = np.array([r["net"] for r in rows], dtype=float)
    mfe = np.array([r["mfe"] for r in rows], dtype=float)
    mae = np.array([r["mae"] for r in rows], dtype=float)
    hold = np.array([r["hold_bars"] for r in rows], dtype=float)
    for r in rows:
        rs = r.get("reason", "")
        reasons[rs] = reasons.get(rs, 0) + 1
    mean_mfe = float(mfe.mean()); mean_mae = float(mae.mean()); mean_gross = float(gross.mean())
    capture = (mean_gross / mean_mfe) if mean_mfe > 0 else None
    edge_ratio = (mean_mfe / abs(mean_mae)) if mean_mae < 0 else None
    return dict(
        n=n, reason_counts=reasons,
        avg_hold_bars=float(hold.mean()), median_hold_bars=float(np.median(hold)),
        mean_mfe=mean_mfe, median_mfe=float(np.median(mfe)),
        mean_mae=mean_mae, median_mae=float(np.median(mae)), mean_gross=mean_gross,
        capture=(float(capture) if capture is not None else None),
        edge_ratio=(float(edge_ratio) if edge_ratio is not None else None),
        giveback=float(mean_mfe - mean_gross),
        total_net=float(net.sum()), total_gross=float(gross.sum()),
        total_funding=float(funding.sum()), total_fees=float(fee.sum()),
    )


def lcb_mean(returns, z=1.0):
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = int(r.size)
    if n == 0:
        return dict(n=0, ev=0.0, sd=0.0, se=0.0, lcb=0.0, z=float(z))
    ev = float(r.mean())
    sd = float(r.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n)
    return dict(n=n, ev=ev, sd=sd, se=float(se), lcb=float(ev - float(z) * se), z=float(z))


def neighborhood_robustness(combos, scores, chosen=None):
    s = np.asarray(scores, dtype=float)
    nc = len(combos)
    if nc == 0 or s.size != nc:
        return dict(n_combos=int(nc), chosen_index=None, chosen_score=0.0, n_neighbors=0,
                    neighbor_mean=0.0, neighbor_median=0.0, frac_pos_neighbors=0.0,
                    plateau_score=0.0, lone_peak_z=0.0, grid_pos_frac=0.0, chosen_percentile=0.0)
    if chosen is None:
        ci = int(np.argmax(s))
    elif isinstance(chosen, dict):
        ci = next((i for i, c in enumerate(combos) if c == chosen), int(np.argmax(s)))
    else:
        ci = int(chosen)
    ci = max(0, min(ci, nc - 1))
    keys = sorted(combos[ci].keys())
    axes = {k: sorted({c[k] for c in combos}) for k in keys}
    key_tuple = lambda c: tuple((k, c[k]) for k in keys)
    pos = {key_tuple(c): i for i, c in enumerate(combos)}
    chosen_combo = combos[ci]
    neigh = []
    for k in keys:
        vals = axes[k]
        vi = vals.index(chosen_combo[k])
        for step in (-1, 1):
            j = vi + step
            if 0 <= j < len(vals):
                nb = dict(chosen_combo); nb[k] = vals[j]
                p = pos.get(key_tuple(nb))
                if p is not None and p != ci:
                    neigh.append(p)
    neigh = sorted(set(neigh))
    chosen_score = float(s[ci])
    grid_std = float(s.std(ddof=1)) if nc > 1 else 0.0
    grid_pos_frac = float(np.mean(s > 0.0))
    chosen_percentile = float(np.mean(s <= chosen_score) * 100.0)
    if neigh:
        ns = s[neigh]
        neighbor_mean = float(ns.mean())
        neighbor_median = float(np.median(ns))
        frac_pos = float(np.mean(ns > 0.0))
        lone_peak_z = ((chosen_score - neighbor_median) / grid_std) if grid_std > 0 else 0.0
    else:
        neighbor_mean = neighbor_median = frac_pos = lone_peak_z = 0.0
    return dict(n_combos=int(nc), chosen_index=int(ci), chosen_score=chosen_score,
                n_neighbors=int(len(neigh)), neighbor_mean=neighbor_mean,
                neighbor_median=neighbor_median, frac_pos_neighbors=frac_pos,
                plateau_score=float(frac_pos), lone_peak_z=float(lone_peak_z),
                grid_pos_frac=grid_pos_frac, chosen_percentile=chosen_percentile)
