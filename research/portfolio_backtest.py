# -*- coding: utf-8 -*-
import os, sys, json, math, argparse
import numpy as np, pandas as pd
import qr_core as C, qr_strategies as S, qr_data as D
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
try:
    from qr_engine import make_fund_lookup as _mfl
except Exception:
    _mfl = None
try:
    from qr_dataqa import find_kline_cache as _find_kl, find_funding_cache as _find_fd
except Exception:
    import glob as _glob, re as _re
    def _dn(p):
        m = _re.search(r"_(\d+)d\.csv$", p); return int(m.group(1)) if m else 0
    def _find_kl(cd, s, tf):
        c = _glob.glob(os.path.join(cd, f"kl_{s}_{tf}_*d.csv")); return max(c, key=_dn) if c else None
    def _find_fd(cd, s):
        c = _glob.glob(os.path.join(cd, f"fund_{s}_*d.csv")); return max(c, key=_dn) if c else None

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, D.CONFIG.get("cache_dir", "data_cache"))
DEFAULT_CFG = dict(taker_fee=0.0005, slippage=0.0002, use_funding=True, max_hold_bars=48, fill_model="taker")
_DAY_MS = 86_400_000
MARGIN_USE = 0.95
LEV_MODES = ("skip", "scale")
SIZINGS = ("median", "per_trade")


def _mk_fl(t, r):
    if _mfl is not None:
        return _mfl(t, r)
    if t is None or len(t) == 0:
        return None
    ft = np.asarray(t, "int64"); fr = np.asarray(r, float); o = np.argsort(ft); ft, fr = ft[o], fr[o]
    cs = np.concatenate([[0.0], np.cumsum(fr)])
    return lambda a, b: float(cs[np.searchsorted(ft, b, "right")] - cs[np.searchsorted(ft, a, "right")])


def _load_csv(path, tcol):
    if not os.path.exists(path):
        return None
    try:
        d = pd.read_csv(path); t = pd.to_numeric(d[tcol], errors="coerce")
        if t.isna().any() or not t.is_monotonic_increasing or t.iloc[-1] < 1.5e12:
            return None
        return d
    except Exception:
        return None


def lane_data(sp, cache_dir=None):
    cd = cache_dir or CACHE
    klp = _find_kl(cd, sp["symbol"], sp["timeframe"])
    kl = _load_csv(klp, "open_time") if klp else None
    if kl is None:
        return None, None
    for c in ["open", "high", "low", "close", "volume"]:
        kl[c] = kl[c].astype(float)
    kl["open_time"] = kl["open_time"].astype("int64"); kl["close_time"] = kl["close_time"].astype("int64")
    kl = kl.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    fdp = _find_fd(cd, sp["symbol"])
    fd = _load_csv(fdp, "fundingTime") if fdp else None
    if fd is not None:
        ft = fd["fundingTime"].values.astype("int64"); fr = fd["fundingRate"].values.astype(float)
    else:
        ft = fr = None
    return D.attach_funding_oi(kl, ft, fr, None), _mk_fl(ft, fr)


def _lev_scale(implied_lev, lev_cap):
    if lev_cap is None:
        return 1.0
    lev_cap = float(lev_cap)
    if not (lev_cap > 0) or not (implied_lev > lev_cap):
        return 1.0
    return lev_cap / float(implied_lev)


def trade_implied_lev(recs, open_time, atr, atr_mult, risk_pct):
    ot = np.asarray(open_time, dtype="int64"); atr = np.asarray(atr, dtype=float)
    out = np.full(len(recs), np.nan)
    am = float(atr_mult); rp = float(risk_pct)
    for j, r in enumerate(recs):
        try:
            et = int(r["entry_time"]); px = float(r.get("entry_px", 0.0) or 0.0)
        except Exception:
            continue
        i = int(np.searchsorted(ot, et))
        if i <= 0 or i >= len(ot) or ot[i] != et or px <= 0:
            continue
        a = atr[i - 1]
        if not np.isfinite(a) or a <= 0:
            continue
        stop = am * a / px
        if stop > 0:
            out[j] = rp / stop
    return out


def _skip_mask(lev_tr, lev_cap, margin_use=MARGIN_USE):
    lev_tr = np.asarray(lev_tr, dtype=float)
    if lev_cap is None:
        return np.zeros(len(lev_tr), dtype=bool)
    lev_cap = float(lev_cap)
    if not (lev_cap > 0):
        return np.zeros(len(lev_tr), dtype=bool)
    thr = lev_cap * float(margin_use)
    with np.errstate(invalid="ignore"):
        return np.isfinite(lev_tr) & (lev_tr > thr)


def lane_equity_records_ex(sp, cfg, lev_cap=None, cache_dir=None, lev_mode="skip", sizing="median"):
    if lev_mode not in LEV_MODES:
        raise ValueError(f"lev_mode: unknown value {lev_mode!r} (supported: {LEV_MODES})")
    if sizing not in SIZINGS:
        raise ValueError(f"sizing: unknown value {sizing!r} (supported: {SIZINGS})")
    df, fl = lane_data(sp, cache_dir)
    if df is None:
        return None
    spec = dict(sp)
    cfg = dict(cfg)
    if sp.get("max_hold_bars") is not None:
        cfg["max_hold_bars"] = int(sp["max_hold_bars"])
    if sp.get("dead_zone_calendar"):
        cfg["dead_zone_calendar"] = str(sp["dead_zone_calendar"])
    L, Sx = C.signals_for_spec(spec, df)
    atr = D.atr(df, 14).values
    ep = dict(atr_mult=float(sp["atr_mult"]), rr=float(sp["rr"]), exit_mode=sp["exit_mode"],
              be_trigger=float(sp["be_trigger"]), trail_k=float(sp["trail_k"]))
    recs = C.backtest(df, L, Sx, atr, ep, cfg, fl, with_times=True)
    gross = C.backtest(df, L, Sx, atr, ep, cfg, None)
    med_stop = float(np.nanmedian(sp["atr_mult"] * atr / df["close"].values))
    mult = (float(sp["risk_pct"]) / med_stop) if med_stop > 0 else 0.0
    lev_tr = trade_implied_lev(recs, df["open_time"].values, atr, sp["atr_mult"], sp.get("risk_pct", 0))
    scale = 1.0
    mask = np.zeros(len(recs), dtype=bool)
    if lev_cap is not None and lev_mode == "skip":
        mask = _skip_mask(lev_tr, lev_cap)
    elif lev_cap is not None and lev_mode == "scale":
        scale = _lev_scale(mult, lev_cap)
    mult_eff = mult if scale >= 1.0 else mult * scale
    n_skip = int(mask.sum())
    if sizing == "per_trade":
        m_tr = np.where(np.isfinite(lev_tr), lev_tr, mult)
        if lev_cap is not None and lev_mode == "scale" and float(lev_cap) > 0:
            m_tr = np.minimum(m_tr, float(lev_cap) * MARGIN_USE)
        recs_exec = []
        for j, (r, s) in enumerate(zip(recs, mask)):
            r["skipped"] = bool(s); r["lev_i"] = float(lev_tr[j]) if np.isfinite(lev_tr[j]) else None
            if s:
                r["eq"] = 0.0
            else:
                r["eq"] = r["net"] * float(m_tr[j]); recs_exec.append(r)
        if len(gross) == len(recs):
            fund_pnl = float(sum((r["net"] - g) * float(m_tr[j]) for j, (r, g, s) in enumerate(zip(recs, gross, mask)) if not s))
        else:
            fund_pnl = (sum(r["net"] for r in recs) - sum(gross)) * mult_eff
        mult_eff = float(np.median(m_tr[~mask])) if (n_skip < len(recs) and len(recs)) else mult_eff
    elif n_skip > 0:
        recs_exec = []
        for r, s in zip(recs, mask):
            r["skipped"] = bool(s)
            if s:
                r["eq"] = 0.0
            else:
                r["eq"] = r["net"] * mult_eff; recs_exec.append(r)
        if len(gross) == len(recs):
            fund_pnl = (sum(r["net"] for r, s in zip(recs, mask) if not s)
                        - sum(g for g, s in zip(gross, mask) if not s)) * mult_eff
        else:
            fund_pnl = (sum(r["net"] for r in recs) - sum(gross)) * mult_eff
    else:
        for r in recs:
            r["eq"] = r["net"] * mult_eff
        fund_pnl = (sum(r["net"] for r in recs) - sum(gross)) * mult_eff
        recs_exec = recs
    fin = lev_tr[np.isfinite(lev_tr)]
    ot0 = int(df["open_time"].iloc[0]); ot1 = int(df["open_time"].iloc[-1])
    return dict(recs=recs, recs_exec=recs_exec, fund_pnl=fund_pnl, implied_lev=mult, lev_applied=mult_eff, lev_scale=scale,
                lev_mode=(lev_mode if lev_cap is not None else None), sizing=sizing, n_skipped=n_skip,
                skip_frac=(n_skip / len(recs)) if recs else 0.0, trades_exec=len(recs) - n_skip,
                lev_tr=lev_tr, lev_tr_med=(float(np.median(fin)) if len(fin) else float("nan")),
                lev_tr_p90=(float(np.percentile(fin, 90)) if len(fin) else float("nan")),
                lev_tr_max=(float(fin.max()) if len(fin) else float("nan")),
                med_stop=med_stop, n_bars=int(len(df)), data_start=ot0, data_end=ot1,
                data_start_day=pd.Timestamp(ot0, unit="ms").floor("D"), data_end_day=pd.Timestamp(ot1, unit="ms").floor("D"))


def lane_equity_records(sp, cfg, lev_cap=None, cache_dir=None, lev_mode="skip", sizing="median"):
    out = lane_equity_records_ex(sp, cfg, lev_cap=lev_cap, cache_dir=cache_dir, lev_mode=lev_mode, sizing=sizing)
    if out is None:
        return None
    return out["recs"], out["fund_pnl"], out["implied_lev"]


def daily_equity(records):
    if not records:
        return pd.Series(dtype=float)
    s = pd.DataFrame(records); s["day"] = pd.to_datetime(s["exit_time"], unit="ms").dt.floor("D")
    return s.groupby("day")["eq"].sum()


def stats(daily):
    r = daily.values.astype(float)
    if len(r) == 0:
        return dict(days=0, total=0, sharpe=0, maxdd=0, vol=0)
    eq = np.concatenate([[0.0], np.cumsum(r)]); mdd = float((np.maximum.accumulate(eq) - eq).max())
    sd = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    sharpe = (float(r.mean()) / sd * math.sqrt(252)) if sd > 0 else 0.0
    return dict(days=int(len(r)), total=float(r.sum()), sharpe=sharpe, maxdd=mdd, vol=sd)


def _corr_matrix(port):
    with np.errstate(invalid="ignore", divide="ignore"):
        return port.corr().fillna(0.0)


def combine_series(series):
    idx = None
    for s in series.values():
        if len(s) == 0:
            continue
        idx = s.index if idx is None else idx.union(s.index)
    if idx is None or len(idx) == 0:
        return None
    full = pd.date_range(idx.min(), idx.max(), freq="D")
    aligned = {k: s.reindex(full, fill_value=0.0) for k, s in series.items()}
    return pd.DataFrame(aligned)


def concurrency_stats(rec_map, full):
    n = int(len(full))
    if n == 0:
        return dict(max=0, median=0.0, mean=0.0, days=0, days_any=0), pd.Series(dtype=int)
    base = int(full[0].value // (_DAY_MS * 1_000_000))
    counts = np.zeros(n, dtype=int)
    for recs in rec_map.values():
        occ = np.zeros(n, dtype=bool)
        for r in recs:
            a = int(int(r["entry_time"]) // _DAY_MS) - base
            b = int(int(r["exit_time"]) // _DAY_MS) - base
            a = max(a, 0); b = min(b, n - 1)
            if b >= a:
                occ[a:b + 1] = True
        counts += occ
    return (dict(max=int(counts.max()), median=float(np.median(counts)), mean=float(counts.mean()),
                 days=n, days_any=int((counts > 0).sum())),
            pd.Series(counts, index=full))


def run_portfolio(specs, cfg_overrides=None, lev_cap=None, heat_cap=0.06, cache_dir=None, lev_mode="skip", sizing="median"):
    if lev_mode not in LEV_MODES:
        raise ValueError(f"lev_mode: unknown value {lev_mode!r} (supported: {LEV_MODES})")
    if sizing not in SIZINGS:
        raise ValueError(f"sizing: unknown value {sizing!r} (supported: {SIZINGS})")
    cfg = dict(D.CONFIG); cfg.update(DEFAULT_CFG); cfg.update(cfg_overrides or {})
    warnings, skipped, series, rec_map, per_lane, lane_order, lev_capped = [], [], {}, {}, {}, [], []
    heat = 0.0
    seen = {}
    for sp in specs:
        heat += float(sp.get("risk_pct", 0))
        lid = str(sp.get("id") or f"{sp.get('strategy')}_{sp.get('symbol')}_{sp.get('timeframe')}")
        key = lid
        if lid in seen:
            seen[lid] += 1; key = f"{lid}#{seen[lid]}"
            warnings.append(f"duplicate_lane_id:{lid} -> {key}")
        else:
            seen[lid] = 1
        out = lane_equity_records_ex(sp, cfg, lev_cap=lev_cap, cache_dir=cache_dir, lev_mode=lev_mode, sizing=sizing)
        if out is None:
            skipped.append(key); warnings.append(f"cache_missing:{key}"); continue
        recs = out["recs"]
        recs_exec = out.get("recs_exec", recs)
        n_skip = int(out.get("n_skipped", 0))
        d = daily_equity(recs_exec); series[key] = d; rec_map[key] = recs_exec; lane_order.append(key)
        st = stats(d)
        if out["lev_scale"] < 1.0:
            lev_capped.append(key)
            warnings.append(f"lev_capped:{key} mode=scale implied={out['implied_lev']:.2f} cap={float(lev_cap):.2f} scale={out['lev_scale']:.3f}")
        elif n_skip > 0:
            lev_capped.append(key)
            warnings.append(f"lev_capped:{key} mode=skip implied={out['implied_lev']:.2f} cap={float(lev_cap):.2f} "
                            f"thr={float(lev_cap) * MARGIN_USE:.2f} skipped={n_skip}/{len(recs)} ({out.get('skip_frac', 0.0):.0%})")
        if not recs:
            warnings.append(f"no_trades:{key}")
        elif not recs_exec:
            warnings.append(f"all_trades_skipped:{key}")
        per_lane[key] = dict(id=lid, trades=len(recs), trades_exec=len(recs_exec), n_skipped=n_skip,
                             skip_frac=float(out.get("skip_frac", 0.0)), total=st["total"], maxdd=st["maxdd"], sharpe=st["sharpe"],
                             days=st["days"], fund_pnl=out["fund_pnl"], implied_lev=out["implied_lev"],
                             lev_applied=out["lev_applied"], lev_scale=out["lev_scale"], lev_mode=out.get("lev_mode"),
                             sizing=out.get("sizing", "median"),
                             lev_tr_med=out.get("lev_tr_med", float("nan")), lev_tr_p90=out.get("lev_tr_p90", float("nan")),
                             lev_tr_max=out.get("lev_tr_max", float("nan")), med_stop=out["med_stop"],
                             risk_pct=float(sp.get("risk_pct", 0)),
                             data_start=out.get("data_start"), data_end=out.get("data_end"),
                             data_start_day=out.get("data_start_day"), data_end_day=out.get("data_end_day"))
    heat_scale = (heat_cap / heat) if (heat_cap is not None and heat_cap > 0 and heat > heat_cap) else 1.0
    if heat_scale < 1.0:
        warnings.append(f"heat_over_cap:{heat:.4f}>{heat_cap:.4f} scale={heat_scale:.3f}")
    res = dict(equity_curve=None, port_daily=None, ret_total=0.0, sharpe_ann=0.0, maxdd=0.0, vol=0.0, n_days=0,
               heat=heat, heat_cap=heat_cap, heat_scale=heat_scale, corr=None, avg_pairwise_corr=0.0,
               per_lane=per_lane, lane_order=lane_order, lev_cap=lev_cap, lev_mode=lev_mode, sizing=sizing, lev_capped_lanes=lev_capped,
               max_concurrent=dict(max=0, median=0.0, mean=0.0, days=0, days_any=0), concurrency=None,
               skipped=skipped, warnings=warnings, portfolio=dict(days=0, total=0, sharpe=0, maxdd=0, vol=0), cfg=cfg)
    port = combine_series(series) if series else None
    if port is None:
        warnings.append("no_usable_lanes" if not series else "no_trades_in_any_lane")
        return res
    port_daily = port.sum(axis=1)
    pst = stats(port_daily)
    corr = _corr_matrix(port)
    iu = np.triu_indices_from(corr.values, k=1)
    avg_corr = float(np.nanmean(corr.values[iu])) if len(iu[0]) else 0.0
    conc, conc_series = concurrency_stats(rec_map, port.index)
    ec = port.copy(); ec["portfolio"] = port_daily; ec["equity"] = port_daily.cumsum()
    res.update(equity_curve=ec, port_daily=port_daily, ret_total=pst["total"], sharpe_ann=pst["sharpe"],
               maxdd=pst["maxdd"], vol=pst["vol"], n_days=pst["days"], corr=corr, avg_pairwise_corr=avg_corr,
               max_concurrent=conc, concurrency=conc_series, portfolio=pst)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--funding-veto", type=float, default=None, help="對 mean_reversion lane 套 adverse-funding 否決門檻(每8h)")
    ap.add_argument("--fill-model", default="taker", choices=["taker", "maker"])
    ap.add_argument("--heat-cap", type=float, default=0.06, help="組合層總熱度上限(Σrisk_pct)")
    ap.add_argument("--lev-cap", type=float, default=None,
                    help="單 lane 槓桿上限(預設 None=舊行為)。skip 模式:逐筆 risk_pct/該筆停損距離 > cap×0.95 → 整筆跳過(鏡像 size_qty)")
    ap.add_argument("--lev-mode", default="skip", choices=list(LEV_MODES),
                    help="lev-cap 語意:skip(逐筆跳單,預設)| scale(lane 級 cap/implied 等比例縮,舊近似,僅供對照)")
    ap.add_argument("--sizing", default="median", choices=list(SIZINGS),
                    help="權益報酬乘數:median(lane 中位隱含槓桿;預設=舊輸出)| per_trade(每筆 risk_pct/該筆停損距離,鏡像 size_qty)")
    a = ap.parse_args()
    champ = json.load(open(os.path.join(BASE, "research_out", "stock_portfolio.json"), encoding="utf-8"))
    print("=" * 104)
    print(f"G1-5 組合層回測 — fill_model={a.fill_model} funding_veto={a.funding_veto} (cost: taker+slippage+8h funding)")
    print("=" * 104)
    specs = []
    for sp in champ["portfolio"]:
        spec = dict(sp)
        if a.funding_veto and sp["family"] == "mean_reversion":
            spec["funding_veto_thr"] = a.funding_veto
        specs.append(spec)
    R = run_portfolio(specs, cfg_overrides=dict(fill_model=a.fill_model), lev_cap=a.lev_cap, heat_cap=a.heat_cap,
                      lev_mode=a.lev_mode, sizing=a.sizing)
    if not R["lane_order"]:
        print("無可用 lane(快取全缺)"); return
    if R["equity_curve"] is None:
        print("無可用 lane(有快取但全部 0 筆交易)"); return
    lane_rows = [(R["per_lane"][k]["id"], R["per_lane"][k]["trades"], R["per_lane"][k]["total"], R["per_lane"][k]["maxdd"],
                  R["per_lane"][k]["fund_pnl"], R["per_lane"][k]["implied_lev"]) for k in R["lane_order"]]
    skipped = R["skipped"]; agg_heat = R["heat"]; pst = R["portfolio"]; avg_corr = R["avg_pairwise_corr"]

    print(f"\n單腿(權益基準,risk_pct 加權;含資金費):")
    print(f"  {'lane':27s}{'trades':>7}{'total%':>9}{'mdd%':>7}{'fundPnL%':>9}{'impliedLev':>11}")
    for lid, n, tot, mdd, fp, mult in lane_rows:
        print(f"  {lid:27s}{n:7d}{tot*100:9.2f}{mdd*100:7.1f}{fp*100:9.2f}{mult:11.2f}")
    if skipped:
        print(f"  [略過(快取損毀): {', '.join(skipped)}]")

    print(f"\n組合(等權加總 {len(R['lane_order'])} 條,目前各 risk_pct):")
    print(f"  交易日 {pst['days']} | 總報酬(佔權益) {pst['total']*100:+.1f}% | 年化Sharpe {pst['sharpe']:.2f} | MaxDD {pst['maxdd']*100:.1f}% | 日波動 {pst['vol']*100:.2f}%")
    print(f"  組合總熱度 Σrisk_pct = {agg_heat*100:.0f}%")
    if agg_heat > a.heat_cap:
        sc = a.heat_cap / agg_heat
        print(f"  → heat-cap {a.heat_cap*100:.0f}%:等比例縮放 ×{sc:.2f} → 總報酬 {pst['total']*sc*100:+.1f}% / MaxDD {pst['maxdd']*sc*100:.1f}%(Sharpe 不變 {pst['sharpe']:.2f})")
        print(f"    [註:線性縮放是下界近似;真正的逐棒並倉熱度上限會在高並倉時多砍,風險更低。建議以總熱度而非單腿 2% 控倉(對應 G1-3)。]")

    print(f"\n分散度:lane 間平均相關 = {avg_corr:.2f}(越低越好;低相關 → 組合 Sharpe 高於單腿平均)")

    if a.sizing != "median":
        print("\n[sizing=per_trade:每筆權益報酬 = net x (risk_pct/該筆停損距離),鏡像 qr_core.size_qty;上表 impliedLev 仍為中位定義]")
    if a.lev_cap is not None:
        mc = R["max_concurrent"]
        if a.lev_mode == "skip":
            capped = ", ".join(f"{k}(跳 {R['per_lane'][k]['n_skipped']}/{R['per_lane'][k]['trades']}"
                               f"={R['per_lane'][k]['skip_frac']:.0%}, 逐筆lev中位 {R['per_lane'][k]['lev_tr_med']:.2f})"
                               for k in R["lev_capped_lanes"]) or "無"
            print(f"\n槓桿上限 lev-cap {a.lev_cap:.2f}x mode=skip(逐筆 risk_pct/該筆停損距離 > cap×{MARGIN_USE:.2f}={a.lev_cap*MARGIN_USE:.2f} → 整筆跳過,鏡像 qr_core.size_qty insufficient_margin;未跳過筆沿用中位乘數;見檔頭):")
            print(f"  被跳單 lane:{capped}")
        else:
            capped = ", ".join(f"{k}(x{R['per_lane'][k]['lev_scale']:.2f})" for k in R["lev_capped_lanes"]) or "無"
            print(f"\n槓桿上限 lev-cap {a.lev_cap:.2f}x mode=scale(隱含槓桿 = risk_pct/中位停損距離;超過者按 cap/implied 縮每筆權益報酬;舊近似,方向見檔頭):")
            print(f"  被縮 lane:{capped}")
        print(f"  同時持倉 lane 數:最大 {mc['max']} / 中位 {mc['median']:.1f} / 均值 {mc['mean']:.2f}(日曆日 {mc['days']},有倉日 {mc['days_any']};揭露用,報酬計算假設各 lane 獨立疊加)")

    out = dict(generated="portfolio_backtest", fill_model=a.fill_model, funding_veto=a.funding_veto,
               aggregate_heat_pct=agg_heat * 100, heat_cap_pct=a.heat_cap * 100,
               portfolio=pst, avg_pairwise_corr=avg_corr,
               lanes=[dict(id=l, trades=n, total_pct=t * 100, maxdd_pct=m * 100, fund_pnl_pct=f * 100, implied_lev=mu)
                      for (l, n, t, m, f, mu) in lane_rows], skipped=skipped,
               lev_cap=a.lev_cap, lev_mode=(a.lev_mode if a.lev_cap is not None else None), sizing=a.sizing,
               lev_capped_lanes=R["lev_capped_lanes"],
               lane_skip={k: dict(n_skipped=R["per_lane"][k]["n_skipped"], trades=R["per_lane"][k]["trades"],
                                  skip_frac=R["per_lane"][k]["skip_frac"]) for k in R["lev_capped_lanes"]},
               max_concurrent=R["max_concurrent"], warnings=R["warnings"])
    p = os.path.join(BASE, "research_out", "portfolio_backtest_latest.json")
    _tmp = p + ".tmp.%d" % os.getpid()
    with open(_tmp, "w") as _f:
        json.dump(out, _f, ensure_ascii=False, indent=1, default=float)
        _f.flush(); os.fsync(_f.fileno())
    os.replace(_tmp, p)
    print(f"\nWrote {p}")


if __name__ == "__main__":
    main()
