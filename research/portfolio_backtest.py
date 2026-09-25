# -*- coding: utf-8 -*-
import os, json, math, argparse
import numpy as np, pandas as pd
import qr_core as C, qr_strategies as S, qr_data as D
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


def lane_data(sp):
    klp = _find_kl(CACHE, sp["symbol"], sp["timeframe"])
    kl = _load_csv(klp, "open_time") if klp else None
    if kl is None:
        return None, None
    for c in ["open", "high", "low", "close", "volume"]:
        kl[c] = kl[c].astype(float)
    kl["open_time"] = kl["open_time"].astype("int64"); kl["close_time"] = kl["close_time"].astype("int64")
    kl = kl.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    fdp = _find_fd(CACHE, sp["symbol"])
    fd = _load_csv(fdp, "fundingTime") if fdp else None
    if fd is not None:
        ft = fd["fundingTime"].values.astype("int64"); fr = fd["fundingRate"].values.astype(float)
    else:
        ft = fr = None
    return D.attach_funding_oi(kl, ft, fr, None), _mk_fl(ft, fr)


def lane_equity_records(sp, cfg):
    df, fl = lane_data(sp)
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
    for r in recs:
        r["eq"] = r["net"] * mult
    fund_pnl = (sum(r["net"] for r in recs) - sum(gross)) * mult
    return recs, fund_pnl, mult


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--funding-veto", type=float, default=None, help="對 mean_reversion lane 套 adverse-funding 否決門檻(每8h)")
    ap.add_argument("--fill-model", default="taker", choices=["taker", "maker"])
    ap.add_argument("--heat-cap", type=float, default=0.06, help="組合層總熱度上限(Σrisk_pct)")
    a = ap.parse_args()
    cfg = dict(D.CONFIG); cfg.update(taker_fee=0.0005, slippage=0.0002, use_funding=True,
                                     max_hold_bars=48, fill_model=a.fill_model)
    champ = json.load(open(os.path.join(BASE, "research_out", "stock_portfolio.json"), encoding="utf-8"))
    print("=" * 104)
    print(f"G1-5 組合層回測 — fill_model={a.fill_model} funding_veto={a.funding_veto} (cost: taker+slippage+8h funding)")
    print("=" * 104)
    series = {}; agg_heat = 0.0; lane_rows = []; skipped = []
    for sp in champ["portfolio"]:
        agg_heat += float(sp.get("risk_pct", 0))
        spec = dict(sp)
        if a.funding_veto and sp["family"] == "mean_reversion":
            spec["funding_veto_thr"] = a.funding_veto
        out = lane_equity_records(spec, cfg)
        if out is None:
            skipped.append(sp["id"]); continue
        recs, fund_pnl, mult = out
        d = daily_equity(recs); series[sp["id"]] = d
        st = stats(d)
        lane_rows.append((sp["id"], len(recs), st["total"], st["maxdd"], fund_pnl, mult))
    if series:
        idx = None
        for s in series.values():
            idx = s.index if idx is None else idx.union(s.index)
        full = pd.date_range(idx.min(), idx.max(), freq="D")
        aligned = {k: s.reindex(full, fill_value=0.0) for k, s in series.items()}
        port = pd.DataFrame(aligned)
        port_daily = port.sum(axis=1)
        pst = stats(port_daily)
        corr = port.corr().fillna(0.0)
    else:
        print("無可用 lane(快取全缺)"); return

    print(f"\n單腿(權益基準,risk_pct 加權;含資金費):")
    print(f"  {'lane':27s}{'trades':>7}{'total%':>9}{'mdd%':>7}{'fundPnL%':>9}{'impliedLev':>11}")
    for lid, n, tot, mdd, fp, mult in lane_rows:
        print(f"  {lid:27s}{n:7d}{tot*100:9.2f}{mdd*100:7.1f}{fp*100:9.2f}{mult:11.2f}")
    if skipped:
        print(f"  [略過(快取損毀): {', '.join(skipped)}]")

    print(f"\n組合(等權加總 {len(series)} 條,目前各 risk_pct):")
    print(f"  交易日 {pst['days']} | 總報酬(佔權益) {pst['total']*100:+.1f}% | 年化Sharpe {pst['sharpe']:.2f} | MaxDD {pst['maxdd']*100:.1f}% | 日波動 {pst['vol']*100:.2f}%")
    print(f"  組合總熱度 Σrisk_pct = {agg_heat*100:.0f}%")
    if agg_heat > a.heat_cap:
        sc = a.heat_cap / agg_heat
        print(f"  → heat-cap {a.heat_cap*100:.0f}%:等比例縮放 ×{sc:.2f} → 總報酬 {pst['total']*sc*100:+.1f}% / MaxDD {pst['maxdd']*sc*100:.1f}%(Sharpe 不變 {pst['sharpe']:.2f})")
        print(f"    [註:線性縮放是下界近似;真正的逐棒並倉熱度上限會在高並倉時多砍,風險更低。建議以總熱度而非單腿 2% 控倉(對應 G1-3)。]")

    iu = np.triu_indices_from(corr.values, k=1)
    avg_corr = float(np.nanmean(corr.values[iu])) if len(iu[0]) else 0.0
    print(f"\n分散度:lane 間平均相關 = {avg_corr:.2f}(越低越好;低相關 → 組合 Sharpe 高於單腿平均)")

    out = dict(generated="portfolio_backtest", fill_model=a.fill_model, funding_veto=a.funding_veto,
               aggregate_heat_pct=agg_heat * 100, heat_cap_pct=a.heat_cap * 100,
               portfolio=pst, avg_pairwise_corr=avg_corr,
               lanes=[dict(id=l, trades=n, total_pct=t * 100, maxdd_pct=m * 100, fund_pnl_pct=f * 100, implied_lev=mu)
                      for (l, n, t, m, f, mu) in lane_rows], skipped=skipped)
    p = os.path.join(BASE, "research_out", "portfolio_backtest_latest.json")
    _tmp = p + ".tmp.%d" % os.getpid()
    with open(_tmp, "w") as _f:
        json.dump(out, _f, ensure_ascii=False, indent=1, default=float)
        _f.flush(); os.fsync(_f.fileno())
    os.replace(_tmp, p)
    print(f"\nWrote {p}")


if __name__ == "__main__":
    main()
