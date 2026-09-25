# -*- coding: utf-8 -*-
import json
import math
import os
import numpy as np
import pandas as pd

from qr_data import atr, CONFIG
from qr_engine import _split_entry_params, metrics, rankable, HARD_REJECT
import qr_core


def numeric_gate_ok(oos, cfg, min_tstat):
    o = oos or {}
    return bool(o.get("n", 0) >= cfg["min_trades_oos"] and o.get("ev", 0) > 0
                and o.get("tstat", 0) >= min_tstat and o.get("ci_excludes_zero", False))


def candidate_ok(res, cfg, min_tstat, require_ci=True):
    if not isinstance(res, dict):
        return False, "NOT_A_RESULT"
    if res.get("validation_status") == "INVALID":
        return False, "INVALID"
    if not rankable(res):
        hard = sorted(set(res.get("rejection_reasons") or []) & HARD_REJECT)
        return False, ("|".join(hard) if hard else "HARD_REJECT")
    o = res.get("oos") or {}
    if o.get("n", 0) < cfg["min_trades_oos"]:
        return False, "INSUFFICIENT_OOS_TRADES"
    if not o.get("ev", 0) > 0:
        return False, "NON_POSITIVE_EV"
    if o.get("tstat", 0) < min_tstat:
        return False, "TSTAT_BELOW_MIN"
    if require_ci and not o.get("ci_excludes_zero", False):
        return False, "CI_INCLUDES_ZERO"
    return True, "ok"


def trade_records(df, long_sig, short_sig, atr_arr, atr_mult, rr, cfg, fund_lookup, exitp=None):
    base = exitp or {"exit_mode": "fixed", "be_trigger": 0.0, "trail_k": 0.0}
    full = {"atr_mult": atr_mult, "rr": rr, "exit_mode": base["exit_mode"],
            "be_trigger": base["be_trigger"], "trail_k": base["trail_k"]}
    return qr_core.backtest(df, long_sig, short_sig, atr_arr, full, cfg, fund_lookup, with_times=True)


def strategy_trades(df, fn, params, cfg, fund_lookup, exitp=None):
    atr_arr = atr(df, 14).values
    long_sig, short_sig = fn(df, **_split_entry_params(fn, params))
    return trade_records(df, long_sig, short_sig, atr_arr,
                         params["atr_mult"], params["rr"], cfg, fund_lookup, exitp)


def daily_pnl(records):
    if not records:
        return pd.Series(dtype=float)
    s = pd.DataFrame(records)
    s["day"] = pd.to_datetime(s["exit_time"], unit="ms").dt.floor("D")
    return s.groupby("day")["net"].sum()


def correlation_matrix(series_map, method="fill0", min_overlap=10, shrink_k=0.0):
    if not series_map:
        return pd.DataFrame()
    if method == "fill0":
        idx = None
        for s in series_map.values():
            idx = s.index if idx is None else idx.union(s.index)
        if idx is None or len(idx) == 0:
            return pd.DataFrame()
        full = pd.date_range(idx.min(), idx.max(), freq="D")
        aligned = {k: s.reindex(full, fill_value=0.0) for k, s in series_map.items()}
        mat = pd.DataFrame(aligned)
        return mat.corr().fillna(0.0)
    if method != "intersection":
        raise ValueError("correlation_matrix: unknown method %r" % (method,))
    ids = list(series_map.keys())
    out = pd.DataFrame(np.nan, index=ids, columns=ids, dtype=float)
    for a in ids:
        out.loc[a, a] = 1.0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            common = series_map[a].index.intersection(series_map[b].index)
            n = len(common)
            r = np.nan
            if n >= min_overlap:
                va = series_map[a].reindex(common).values.astype(float)
                vb = series_map[b].reindex(common).values.astype(float)
                if np.std(va) > 0.0 and np.std(vb) > 0.0:
                    r = float(np.corrcoef(va, vb)[0, 1])
                    if shrink_k and shrink_k > 0.0:
                        r = r * max(0.0, 1.0 - float(shrink_k) / n)
            out.loc[a, b] = r
            out.loc[b, a] = r
    return out


def factor_exposure_overlay(corr, series_map=None, factor_returns=None, cfg=None):
    if not cfg or not cfg.get("corr_factor_overlay", False):
        return corr
    if factor_returns is None or series_map is None:
        return corr
    return corr


def select_portfolio(candidates, corr, max_corr=0.5, max_n=5, prefer_family_diversity=True):
    ranked = sorted(candidates, key=lambda x: x["score"], reverse=True)
    chosen = []
    fams = set()
    for c in ranked:
        if len(chosen) >= max_n:
            break
        cid = c["id"]
        ok = True
        for s in chosen:
            raw = corr.loc[cid, s["id"]] if (cid in corr.index and s["id"] in corr.columns) else 0.0
            r = float(raw)
            thr = max_corr
            if prefer_family_diversity and c["family"] == s["family"]:
                thr = max_corr * 0.6
            if (not math.isnan(r)) and r > thr:
                ok = False
                break
        if ok:
            chosen.append(c)
            fams.add(c["family"])
    return chosen


def make_spec(symbol, timeframe, strategy, family, params, oos, side="both",
              max_hold_bars=48, risk_pct=0.005, regime_gate=None, exit=None):
    p = dict(params)
    atr_mult = p.pop("atr_mult", None)
    rr = p.pop("rr", None)
    ex = exit or qr_core.default_exit(family, CONFIG.get("exit_trail", False),
                                      CONFIG.get("trail_be", 1.0), CONFIG.get("trail_k", 3.0))
    return {
        "id": f"{strategy.upper()}_{symbol}_{timeframe}",
        "symbol": symbol, "timeframe": timeframe,
        "strategy": strategy, "family": family, "side": side,
        "params": p, "atr_mult": atr_mult, "rr": rr,
        "exit_mode": ex["exit_mode"], "be_trigger": ex["be_trigger"], "trail_k": ex["trail_k"],
        "max_hold_bars": max_hold_bars, "risk_pct": risk_pct,
        "regime_gate": regime_gate or {},
        "oos": {k: (None if (isinstance(v, float) and not math.isfinite(v)) else v)
                for k, v in oos.items()},
    }


def export_portfolio(specs, path, meta=None):
    obj = {"meta": meta or {}, "portfolio": specs}
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path
