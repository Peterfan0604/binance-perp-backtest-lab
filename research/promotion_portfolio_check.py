#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys
import json
import math
import argparse
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CHAMPION = os.path.join(BASE, "research_out", "stock_portfolio.json")
MAXDD_RATIO = 1.5
CORR_THR = 0.5
MIN_OVERLAP_DAYS = 30
MIN_WINDOW_DAYS = 30
W_MAXDD = "maxdd_after>1.5x_before"
W_CORR = "corr_max_with_existing>0.5"
W_HEAT = "heat_after>heat_cap"
W_SHARPE = "sharpe_after<sharpe_before"
W_CAND_CAPPED = "candidate_lev_capped"
W_CAND_NOTRADES = "candidate_no_trades"
W_CAND_ALLSKIP = "candidate_all_trades_skipped"
W_CAND_ID_DUP = "candidate_id_exists_in_champion"
W_CHAMP_EMPTY = "champion_empty_before"
W_WINDOW_SHORT = "window_too_short"
W_WINDOW_EXT = "window_extended"
W_CORR_SHORT = "corr_overlap_too_short"
W_CORR_UNDEF = "corr_undefined_in_overlap"
C4_KEYS = ("ok", "maxdd_before", "maxdd_after", "sharpe_before", "sharpe_after", "heat_after",
           "lev_capped_lanes", "corr_max_with_existing", "warnings", "error")


def _empty_result():
    return dict(ok=False, maxdd_before=None, maxdd_after=None, sharpe_before=None, sharpe_after=None,
                heat_after=0.0, lev_capped_lanes=[], corr_max_with_existing=None, warnings=[], error=None)


def load_champion_specs(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict) and isinstance(d.get("portfolio"), list):
        specs = d["portfolio"]
    elif isinstance(d, list):
        specs = d
    else:
        raise ValueError(f"champion file has no portfolio[]: {path}")
    return [dict(s) for s in specs if isinstance(s, dict)]


def load_candidate_spec(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict) and isinstance(d.get("portfolio"), list):
        d = d["portfolio"]
    if isinstance(d, list):
        if len(d) != 1:
            raise ValueError(f"candidate file must hold exactly one spec, got {len(d)}: {path}")
        d = d[0]
    if not isinstance(d, dict):
        raise ValueError(f"candidate file is not a spec dict: {path}")
    return dict(d)


def corr_max_with_existing(corr, cand_key, existing_keys):
    if corr is None or cand_key not in getattr(corr, "columns", []):
        return None
    vals = []
    for k in existing_keys:
        if k == cand_key or k not in corr.columns:
            continue
        v = float(corr.loc[cand_key, k])
        if math.isfinite(v):
            vals.append(v)
    return max(vals) if vals else None


def corr_max_overlap(ec, cand_key, existing_keys, windows, min_overlap_days=MIN_OVERLAP_DAYS):
    detail, warns, vals = {}, [], []
    if ec is None or cand_key not in getattr(ec, "columns", []) or cand_key not in windows:
        return None, detail, warns
    cs, ce = windows[cand_key]
    if cs is None or ce is None:
        return None, detail, warns
    for k in existing_keys:
        if k == cand_key or k not in ec.columns or k not in windows:
            continue
        ks, ke = windows[k]
        if ks is None or ke is None:
            continue
        lo, hi = max(cs, ks), min(ce, ke)
        sub = ec.loc[lo:hi, [cand_key, k]] if lo <= hi else ec.iloc[0:0][[cand_key, k]]
        n = int(len(sub))
        if n < int(min_overlap_days):
            detail[k] = dict(corr=None, overlap_days=n); warns.append(f"{W_CORR_SHORT}:{k}:{n}"); continue
        with np.errstate(invalid="ignore", divide="ignore"):
            v = float(sub[cand_key].corr(sub[k]))
        if not math.isfinite(v):
            detail[k] = dict(corr=None, overlap_days=n); warns.append(f"{W_CORR_UNDEF}:{k}"); continue
        detail[k] = dict(corr=v, overlap_days=n); vals.append(v)
    return (max(vals) if vals else None), detail, warns


def common_window(before_idx_min, before_idx_max, cand_start_day, cand_end_day):
    if cand_start_day is None or cand_end_day is None:
        return None
    lo, hi = cand_start_day, cand_end_day
    if before_idx_min is not None and before_idx_max is not None:
        lo, hi = max(lo, before_idx_min), min(hi, before_idx_max)
    return (lo, hi) if lo <= hi else None


def _iso_day(ts):
    try:
        return None if ts is None else str(ts.date())
    except Exception:
        return str(ts)


def check(candidate_spec, champion_path, lev_cap=5.0, heat_cap=0.10, cache_dir=None, cfg_overrides=None, lev_mode="skip",
          sizing="per_trade"):
    out = _empty_result()
    warnings = out["warnings"]
    try:
        import portfolio_backtest as PB
        import pandas as pd
        if not isinstance(candidate_spec, dict):
            raise TypeError(f"candidate_spec must be a dict, got {type(candidate_spec).__name__}")
        champion_path = str(champion_path or DEFAULT_CHAMPION)
        specs_before = load_champion_specs(champion_path)
        cand = dict(candidate_spec)
        cid = str(cand.get("id") or f"{cand.get('strategy')}_{cand.get('symbol')}_{cand.get('timeframe')}")
        existing_ids = {str(s.get("id")) for s in specs_before}
        if cid in existing_ids:
            new_id = cid + "#cand"
            warnings.append(f"{W_CAND_ID_DUP}:{cid} -> {new_id}")
            cid = new_id
        cand["id"] = cid
        out["candidate_id"] = cid
        out["lev_mode"] = lev_mode if lev_cap is not None else None
        out["sizing"] = sizing
        before = PB.run_portfolio(specs_before, cfg_overrides=cfg_overrides, lev_cap=lev_cap,
                                  heat_cap=heat_cap, cache_dir=cache_dir, lev_mode=lev_mode, sizing=sizing)
        after = PB.run_portfolio(specs_before + [cand], cfg_overrides=cfg_overrides, lev_cap=lev_cap,
                                 heat_cap=heat_cap, cache_dir=cache_dir, lev_mode=lev_mode, sizing=sizing)
        out.update(maxdd_before=float(before["maxdd"]), sharpe_before=float(before["sharpe_ann"]),
                   ret_before=float(before["ret_total"]), n_days_before=int(before["n_days"]),
                   n_lanes_before=len(before["lane_order"]),
                   maxdd_before_full=float(before["maxdd"]), sharpe_before_full=float(before["sharpe_ann"]),
                   ret_before_full=float(before["ret_total"]))
        for w in before["warnings"]:
            if w.startswith(("cache_missing:", "no_trades:", "duplicate_lane_id:", "all_trades_skipped:")):
                warnings.append("champion:" + w)
        if cid in after["skipped"] or cid not in after["per_lane"]:
            out["error"] = (f"candidate cache missing: symbol={cand.get('symbol')} timeframe={cand.get('timeframe')} "
                            f"cache_dir={cache_dir or PB.CACHE}")
            out["ok"] = False
            return out
        pl = after["per_lane"][cid]
        out.update(maxdd_after=float(after["maxdd"]), sharpe_after=float(after["sharpe_ann"]),
                   ret_after=float(after["ret_total"]), n_days_after=int(after["n_days"]),
                   maxdd_after_full=float(after["maxdd"]), sharpe_after_full=float(after["sharpe_ann"]),
                   ret_after_full=float(after["ret_total"]),
                   heat_after=float(after["heat"]), lev_capped_lanes=list(after["lev_capped_lanes"]),
                   max_concurrent_after=dict(after["max_concurrent"]),
                   candidate_trades=int(pl["trades"]), candidate_trades_exec=int(pl.get("trades_exec", pl["trades"])),
                   candidate_n_skipped=int(pl.get("n_skipped", 0)), candidate_skip_frac=float(pl.get("skip_frac", 0.0)),
                   candidate_implied_lev=float(pl["implied_lev"]), candidate_lev_tr_med=pl.get("lev_tr_med"),
                   candidate_data_start=_iso_day(pl.get("data_start_day")), candidate_data_end=_iso_day(pl.get("data_end_day")))
        existing_keys = [k for k in after["lane_order"] if k != cid]
        ec = after["equity_curve"]
        bec = before["equity_curve"]
        b_lo = bec.index.min() if bec is not None and len(bec.index) else None
        b_hi = bec.index.max() if bec is not None and len(bec.index) else None
        win = common_window(b_lo, b_hi, pl.get("data_start_day"), pl.get("data_end_day"))
        wdays = 0
        if ec is not None and win is not None:
            sub = ec.loc[win[0]:win[1]]
            wdays = int(len(sub))
            if wdays > 0:
                cols = [k for k in existing_keys if k in sub.columns]
                bw = sub[cols].sum(axis=1) if cols else pd.Series(0.0, index=sub.index)
                aw = bw + sub[cid]
                sb_, sa_ = PB.stats(bw), PB.stats(aw)
                out.update(maxdd_before=float(sb_["maxdd"]), sharpe_before=float(sb_["sharpe"]), ret_before=float(sb_["total"]),
                           maxdd_after=float(sa_["maxdd"]), sharpe_after=float(sa_["sharpe"]), ret_after=float(sa_["total"]),
                           window_start=_iso_day(sub.index.min()), window_end=_iso_day(sub.index.max()))
        out["window_days"] = wdays
        if wdays < MIN_WINDOW_DAYS:
            warnings.append(f"{W_WINDOW_SHORT}:{wdays}")
        if ec is not None and bec is not None and (ec.index.min() < b_lo or ec.index.max() > b_hi):
            warnings.append(f"{W_WINDOW_EXT}:{int(before['n_days'])}->{int(after['n_days'])}")
        windows = {k: (after["per_lane"][k].get("data_start_day"), after["per_lane"][k].get("data_end_day"))
                   for k in after["lane_order"]}
        cm, cdetail, cwarns = corr_max_overlap(ec, cid, existing_keys, windows)
        out["corr_max_with_existing"] = cm
        out["corr_overlap"] = cdetail
        warnings.extend(cwarns)
        mb, ma = out["maxdd_before"], out["maxdd_after"]
        sb, sa = out["sharpe_before"], out["sharpe_after"]
        if not before["lane_order"]:
            warnings.append(W_CHAMP_EMPTY)
        elif mb > 0 and ma > mb * MAXDD_RATIO:
            warnings.append(f"{W_MAXDD}:{ma:.4f} vs {mb:.4f}")
        elif mb <= 0 and ma > 0:
            warnings.append(f"{W_MAXDD}:{ma:.4f} vs 0")
        if cm is not None and cm > CORR_THR:
            warnings.append(f"{W_CORR}:{cm:.3f}")
        if heat_cap is not None and out["heat_after"] > float(heat_cap):
            warnings.append(f"{W_HEAT}:{out['heat_after']:.4f}>{float(heat_cap):.4f}")
        if before["lane_order"] and sa < sb - 1e-12:
            warnings.append(f"{W_SHARPE}:{sa:.3f}<{sb:.3f}")
        if cid in after["lev_capped_lanes"]:
            if pl.get("lev_mode") == "skip":
                thr = float(lev_cap) * PB.MARGIN_USE
                warnings.append(f"{W_CAND_CAPPED}:{cid} mode=skip implied={pl['implied_lev']:.2f} lev_tr_med={pl.get('lev_tr_med', float('nan')):.2f} "
                                f"cap={lev_cap} thr={thr:.2f}(=cap x {PB.MARGIN_USE}) skipped={pl['n_skipped']}/{pl['trades']}="
                                f"{pl['skip_frac']:.0%} (實盤 size_qty insufficient_margin 整筆跳單;after 數字已按跳單計)")
            else:
                warnings.append(f"{W_CAND_CAPPED}:{cid} mode=scale implied={pl['implied_lev']:.2f} cap={lev_cap} "
                                f"scale={pl['lev_scale']:.3f} (lane 級等比例縮放近似;實盤是逐筆跳單)")
        if pl["trades"] == 0:
            warnings.append(f"{W_CAND_NOTRADES}:{cid}")
        elif pl.get("trades_exec", pl["trades"]) == 0:
            warnings.append(f"{W_CAND_ALLSKIP}:{cid}")
        out["ok"] = True
    except Exception as e:
        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def _fmt(v, pct=False, nd=2):
    if v is None:
        return "-"
    try:
        return f"{v * 100:.{nd}f}%" if pct else f"{v:.{nd}f}"
    except Exception:
        return str(v)


def format_report(r, lev_cap, heat_cap):
    L = []
    L.append("=" * 88)
    L.append(f"組合層晉升檢查(advisory,不擋)— candidate={r.get('candidate_id', '?')} lev_cap={lev_cap} "
             f"lev_mode={r.get('lev_mode') or '-'} sizing={r.get('sizing') or '-'} heat_cap={heat_cap}")
    L.append("=" * 88)
    L.append(f"  ok = {r.get('ok')}" + (f"   error = {r.get('error')}" if r.get("error") else ""))
    if r.get("window_days") is not None:
        L.append(f"  共同窗口 {r.get('window_start') or '-'} → {r.get('window_end') or '-'}({r.get('window_days')} 日曆日;"
                 f"候選資料窗 {r.get('candidate_data_start') or '-'} → {r.get('candidate_data_end') or '-'})")
    L.append(f"  {'指標(窗內)':14s}{'before':>14s}{'after':>14s}{'before_full':>14s}{'after_full':>14s}")
    L.append(f"  {'MaxDD':14s}{_fmt(r.get('maxdd_before'), True):>14s}{_fmt(r.get('maxdd_after'), True):>14s}"
             f"{_fmt(r.get('maxdd_before_full'), True):>14s}{_fmt(r.get('maxdd_after_full'), True):>14s}")
    L.append(f"  {'Sharpe(ann)':14s}{_fmt(r.get('sharpe_before')):>14s}{_fmt(r.get('sharpe_after')):>14s}"
             f"{_fmt(r.get('sharpe_before_full')):>14s}{_fmt(r.get('sharpe_after_full')):>14s}")
    L.append(f"  {'總報酬':14s}{_fmt(r.get('ret_before'), True):>14s}{_fmt(r.get('ret_after'), True):>14s}"
             f"{_fmt(r.get('ret_before_full'), True):>14s}{_fmt(r.get('ret_after_full'), True):>14s}")
    L.append(f"  {'交易日(全窗)':14s}{str(r.get('n_days_before', '-')):>14s}{str(r.get('n_days_after', '-')):>14s}")
    L.append(f"  heat_after(Σrisk_pct) = {_fmt(r.get('heat_after'), True)}  (heat_cap {_fmt(heat_cap, True) if heat_cap is not None else '-'})")
    L.append(f"  lev_capped_lanes = {r.get('lev_capped_lanes') or '無'}")
    if r.get("candidate_trades") is not None:
        L.append(f"  候選:訊號 {r.get('candidate_trades')} 筆 / 成交 {r.get('candidate_trades_exec')} 筆 / 跳單 "
                 f"{r.get('candidate_n_skipped')}({_fmt(r.get('candidate_skip_frac'), True, 0)});"
                 f"隱含槓桿 中位乘數 {_fmt(r.get('candidate_implied_lev'))} / 逐筆中位 {_fmt(r.get('candidate_lev_tr_med'))}")
    L.append(f"  corr_max_with_existing = {_fmt(r.get('corr_max_with_existing'), nd=3)}(重疊窗)")
    co = r.get("corr_overlap") or {}
    for k, d in co.items():
        L.append(f"    {k}: corr={_fmt(d.get('corr'), nd=3)} overlap_days={d.get('overlap_days')}")
    mc = r.get("max_concurrent_after")
    if mc:
        L.append(f"  max_concurrent_after = 最大 {mc.get('max')} / 中位 {mc.get('median')} / 均值 {_fmt(mc.get('mean'))}(日曆日 {mc.get('days')})")
    ws = r.get("warnings") or []
    L.append(f"  warnings({len(ws)}):" + ("" if ws else " 無"))
    for w in ws:
        L.append(f"    - {w}")
    L.append("  [advisory:本檢查不擋晉升;是否採納由使用者裁決]")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="組合層晉升檢查(契約 C4;advisory;純離線)")
    ap.add_argument("--candidate", required=True, help="候選 spec JSON(單 spec dict / {'portfolio':[spec]} / [spec])")
    ap.add_argument("--champion", default=DEFAULT_CHAMPION, help="現役 Champion JSON(預設 research_out/stock_portfolio.json)")
    ap.add_argument("--lev-cap", type=float, default=5.0, help="單 lane 槓桿上限(預設 5 = 幣安子帳戶夾的槓桿;跳單門檻 = cap×0.95)")
    ap.add_argument("--lev-mode", default="skip", choices=["skip", "scale"], help="skip=逐筆跳單(預設,鏡像 size_qty)| scale=舊等比例縮放近似")
    ap.add_argument("--sizing", default="per_trade", choices=["per_trade", "median"],
                    help="權益報酬乘數:per_trade(每筆 risk_pct/該筆停損距離,預設,鏡像 size_qty)| median(lane 中位,= portfolio_backtest CLI 預設)")
    ap.add_argument("--heat-cap", type=float, default=0.10, help="加入後 Σrisk_pct 警告門檻(預設 0.10)")
    ap.add_argument("--cache-dir", default=None, help="K 線/資金費快取目錄(預設 backtst/data_cache;測試用)")
    ap.add_argument("--json", action="store_true", help="改印 JSON(給程式讀)")
    a = ap.parse_args(argv)
    try:
        cand = load_candidate_spec(a.candidate)
    except Exception as e:
        r = _empty_result(); r["error"] = f"candidate load failed: {type(e).__name__}: {e}"
        print(json.dumps(r, ensure_ascii=False, indent=1) if a.json else format_report(r, a.lev_cap, a.heat_cap))
        return 2
    r = check(cand, a.champion, lev_cap=a.lev_cap, heat_cap=a.heat_cap, cache_dir=a.cache_dir, lev_mode=a.lev_mode, sizing=a.sizing)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1, default=float))
    else:
        print(format_report(r, a.lev_cap, a.heat_cap))
    return 0 if r.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())
