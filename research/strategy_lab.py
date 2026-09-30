#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import csv
import io
import json
import math
import os
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import qr_core
import qr_data
import qr_engine
import qr_strategies
import qr_strategies_v2 as V2
import placebo_gate as PG
import spot_intraday as SI
import spot_proxy_research as SPR

OUT_DIR = os.path.join(HERE, "research_out", "strategy_lab")
YAHOO_DIR = os.path.join(HERE, "spot_cache")
DAY_MS = 86_400_000
YAHOO_START = "2005-01-01"
INTERVALS = ("4h", "1d")
MIN_FRAC_POS = 0.5

LANES = [
    dict(name="HD_XAUUSD", perp="XAUUSDT", interval="4h", src="intraday"),
    dict(name="HD_XAGUSD", perp="XAGUSDT", interval="4h", src="intraday"),
    dict(name="HD_WTIUSD", perp="CLUSDT", interval="4h", src="intraday"),
    dict(name="HD_BCOUSD", perp="BZUSDT", interval="4h", src="intraday"),
    dict(name="HD_NSXUSD", perp="QQQUSDT", interval="4h", src="intraday"),
    dict(name="HD_XAUUSD", perp="XAUUSDT", interval="1d", src="intraday"),
    dict(name="HD_XAGUSD", perp="XAGUSDT", interval="1d", src="intraday"),
    dict(name="HD_WTIUSD", perp="CLUSDT", interval="1d", src="intraday"),
    dict(name="HD_BCOUSD", perp="BZUSDT", interval="1d", src="intraday"),
    dict(name="YH_QQQ", perp="QQQUSDT", interval="1d", src="yahoo", ticker="QQQ"),
    dict(name="YH_NVDA", perp="NVDAUSDT", interval="1d", src="yahoo", ticker="NVDA"),
    dict(name="YH_INTC", perp="INTCUSDT", interval="1d", src="yahoo", ticker="INTC"),
    dict(name="YH_MU", perp="MUUSDT", interval="1d", src="yahoo", ticker="MU"),
]

LANES_EQUITY_VOL = [
    dict(name="YH_QQQ", perp="QQQUSDT", interval="1d", src="yahoo", ticker="QQQ"),
    dict(name="YH_NVDA", perp="NVDAUSDT", interval="1d", src="yahoo", ticker="NVDA"),
    dict(name="YH_INTC", perp="INTCUSDT", interval="1d", src="yahoo", ticker="INTC"),
    dict(name="YH_MU", perp="MUUSDT", interval="1d", src="yahoo", ticker="MU"),
    dict(name="YH_GOOGL", perp="GOOGLUSDT", interval="1d", src="yahoo", ticker="GOOGL"),
    dict(name="YH_MSFT", perp="MSFTUSDT", interval="1d", src="yahoo", ticker="MSFT"),
    dict(name="YH_TSM", perp="TSMUSDT", interval="1d", src="yahoo", ticker="TSM"),
    dict(name="YH_LRCX", perp="LRCXUSDT", interval="1d", src="yahoo", ticker="LRCX"),
]
LANE_SETS = {"daily_v2": LANES, "equity_vol": LANES_EQUITY_VOL}
NULL_MODES = ("shared_segment", "legacy")
VOLUME_NORM_BARS = 252
CONTROL_OF = {"vol_breakout": "donchian", "vol_climax": "climax_novol"}
DEFAULT_NULL_MODE = "shared_segment"
DAY_KEY_START = _ms_day = 7305
DAY_KEY_N = 16_800

CSV_COLS = ("lane", "perp", "asset_class", "interval", "strategy", "cohort", "years", "status", "oos_n", "oos_t",
            "oos_total", "oos_ev", "ci_excl0", "folds_valid", "pstab", "params", "exit_mode", "max_hold_bars",
            "lane_pass", "null_p", "R_total", "R_mean", "fund_daily", "total_after_funding", "R_total_after_funding",
            "perp_n", "perp_total", "perp_t", "recon_ok", "drift_ann_train", "drift_ann_oos", "excess_ev", "excess_t")


def _ms(s):
    return int(pd.Timestamp(s, tz="UTC").value // 1_000_000)


def load_lane(lane, intraday_root=None, yahoo_root=None):
    if lane["src"] == "intraday":
        return SI.load_intraday(lane["name"], lane["interval"], intraday_root)
    p = os.path.join(yahoo_root or YAHOO_DIR, "%s_1d.csv" % lane["ticker"])
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    if list(df.columns) != SI.CANON_COLS:
        return None
    df = df[df["open_time"] >= _ms(lane.get("start", YAHOO_START))].reset_index(drop=True)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    return df if len(df) else None


def lane_key(lane):
    return "%s|%s" % (lane["name"], lane["interval"])


def lab_strategies(registry="v2"):
    out = {}
    if registry == "v2":
        for k, v in qr_strategies.STRATEGIES.items():
            if set(v.get("asset_classes") or []) == {"crypto"}:
                continue
            out[k] = dict(v, cohort="baseline")
        for k, v in V2.STRATEGIES_V2.items():
            out[k] = dict(v, cohort="new")
    elif registry == "vol":
        d = qr_strategies.STRATEGIES["donchian"]
        out["donchian"] = dict(d, cohort="control", asset_classes=["equity"], intervals=["1d"])
        for k, v in V2.STRATEGIES_VOL.items():
            out[k] = dict(v, cohort=v.get("cohort", "new"))
    else:
        raise ValueError("unknown registry %r" % registry)
    return out


def lane_strategies(strategies, lane):
    ac = qr_strategies.asset_class_of(lane["perp"])
    return {k: v for k, v in strategies.items() if V2.applicable_v2(v, ac, lane["interval"])}


def strategy_cfg(cfg_lane, spec):
    mh = spec.get("max_hold_bars")
    if mh is not None and int(mh) != int(cfg_lane["max_hold_bars"]):
        return dict(cfg_lane, max_hold_bars=int(mh))
    return cfg_lane


def make_lab_cfg(base, lanes):
    names = list(dict.fromkeys(l["name"] for l in lanes))
    ivs = list(dict.fromkeys(l["interval"] for l in lanes))
    return dict(base, use_funding=False, universe_gate=False, symbols=names, intervals=ivs)


def oos_trades(df, spec, cfg_s, res):
    if not res or res.get("validation_status") != "VALID":
        return [], True
    fn = spec["fn"]
    atr_full = qr_data.atr(df, 14).values
    cands = {e["exit_mode"]: e for e in qr_core.exit_candidates(cfg_s)}
    wf = res.get("wf") or {}
    out, ok = [], True
    for (a, b), fp in zip(wf.get("fold_bounds") or [], wf.get("fold_params") or []):
        if fp.get("skipped") or not fp.get("params"):
            continue
        te = df.iloc[a:b].reset_index(drop=True)
        p = fp["params"]
        L, S = qr_core.entry_signals(fn, te, p)
        ex = cands.get(fp["exit_mode"]) or dict(exit_mode=fp["exit_mode"], be_trigger=0.0, trail_k=0.0)
        exitp = dict(atr_mult=p["atr_mult"], rr=p["rr"], exit_mode=ex["exit_mode"],
                     be_trigger=ex["be_trigger"], trail_k=ex["trail_k"])
        atr_k = atr_full[a:b]
        tr = qr_core.backtest(te, L, S, atr_k, exitp, cfg_s, None, with_times=True)
        tot = float(sum(t["net"] for t in tr))
        if len(tr) != int(fp.get("oos_n") or 0) or abs(tot - float(fp.get("oos_total") or 0.0)) > 1e-9:
            ok = False
        idx = {int(t): i for i, t in enumerate(te["open_time"].values)}
        for t in tr:
            e = idx[int(t["entry_time"])]
            stop_frac = float(p["atr_mult"]) * float(atr_k[e - 1]) / float(t["entry_px"])
            out.append(dict(entry_time=int(t["entry_time"]), exit_time=int(t["exit_time"]), side=int(t["side"]),
                            net=float(t["net"]), stop_frac=stop_frac, R=float(t["net"]) / stop_frac, reason=t["reason"]))
    return out, ok


def oos_window_days(df, res):
    b = ((res.get("wf") or {}).get("fold_bounds") or [[0, len(df)]])[0][0]
    return int(df["open_time"].iloc[b] // DAY_MS), int(df["close_time"].iloc[-1] // DAY_MS)


def daily_R(trades, key="R"):
    out = {}
    for t in trades:
        d = int(t["exit_time"] // DAY_MS)
        out[d] = out.get(d, 0.0) + float(t[key])
    return out


def pooled_family(items):
    items = [it for it in items if it and it[1] >= it[0]]
    if not items:
        return None
    lo = min(it[0] for it in items)
    hi = max(it[1] for it in items)
    n = hi - lo + 1
    tot = np.zeros(n)
    cnt = np.zeros(n)
    n_tr_days = 0
    for s, e, dd in items:
        cnt[s - lo:e - lo + 1] += 1
        for d, r in dd.items():
            if s <= d <= e:
                tot[d - lo] += r
                n_tr_days += 1
    keep = cnt > 0
    port = tot[keep] / cnt[keep]
    m = int(len(port))
    if m < 2 or n_tr_days == 0:
        return None
    mean = float(port.mean())
    sd = float(port.std(ddof=1))
    t = (mean / (sd / math.sqrt(m))) if sd > 0 else 0.0
    return dict(n_days=m, mean_R_per_day=mean, sd=sd, t=float(t), total_R=float(tot[keep].sum()),
                n_lanes=len(items), n_trade_days=int(n_tr_days), years=round(m / 365.25, 2))


def funding_daily(perp, cache_dir):
    try:
        ft, fr = PG.load_funding_cache(cache_dir, perp)
    except Exception:
        return None
    if ft is None or len(ft) < 10:
        return None
    step = float(np.median(np.diff(np.sort(ft))))
    if step <= 0:
        return None
    return float(np.mean(fr)) * (DAY_MS / step)


def apply_funding(trades, f_daily):
    for t in trades:
        days = max(0.0, (t["exit_time"] - t["entry_time"]) / DAY_MS)
        adj = 0.0 if f_daily is None else (-t["side"] * f_daily * days)
        t["hold_days"] = days
        t["net_f"] = t["net"] + adj
        t["R_f"] = t["net_f"] / t["stop_frac"]
    return trades


def lane_drift(df, res):
    b = ((res.get("wf") or {}).get("fold_bounds") or [[0, len(df)]])[0][0]
    c = df["close"].values.astype(float)
    ot = df["open_time"].values
    if b < 2 or b >= len(c) - 1:
        return None
    mu_oos = float(np.mean(c[b + 1:] / c[b:-1] - 1.0))
    mu_tr = float(np.mean(c[1:b + 1] / c[:b] - 1.0))
    o = df["open"].values.astype(float) if "open" in df.columns else None
    mu_oc = float(np.mean(c[b:] / o[b:] - 1.0)) if o is not None else mu_oos
    yr = 365.25 * DAY_MS
    ann_oos = float(math.log(c[-1] / c[b]) / ((ot[-1] - ot[b]) / yr))
    ann_tr = float(math.log(c[b] / c[0]) / ((ot[b] - ot[0]) / yr))
    return dict(mu_oos=mu_oos, mu_oc_oos=mu_oc, mu_train=mu_tr, ann_oos=ann_oos, ann_train=ann_tr)


def apply_drift(trades, df, mu_oos, mu_oc=None):
    ot = df["open_time"].values
    first = mu_oos if mu_oc is None else mu_oc
    for t in trades:
        i0 = int(np.searchsorted(ot, t["entry_time"]))
        i1 = int(np.searchsorted(ot, t["exit_time"], side="right")) - 1
        bars = max(1, i1 - i0 + 1)
        t["bars"] = bars
        t["net_x"] = t["net"] - t["side"] * (first + mu_oos * (bars - 1))
        t["R_x"] = t["net_x"] / t["stop_frac"]
    return trades


def t_of(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / math.sqrt(len(x)))) if sd > 0 else 0.0


def _task(args):
    (run_idx, lane, kl, cfg_lane, strategies, block_bars, seed, placebo, null_mode) = args[:9]
    out = dict(run=run_idx, lane=lane_key(lane), name=lane["name"], interval=lane["interval"], error=None, rows=[], elapsed=0.0)
    t0 = time.time()
    try:
        kl = normalize_volume(kl)
        if placebo and null_mode == "shared_segment":
            df_in = path_from_perm(kl, segment_day_perm(kl, cfg_lane, day_keys(seed, run_idx)))
        elif placebo:
            rng = np.random.default_rng(PG.task_seed(seed, run_idx, lane["name"], lane["interval"]))
            df_in = PG.make_placebo_path(kl, block_bars, rng)
        else:
            df_in = kl
        df, _fl, qa = PG._prepare(df_in, None, None, lane["name"], lane["interval"], cfg_lane)
        if qa.get("skip"):
            out["error"] = "QA skip[%s]: %s" % (qa.get("code"), qa.get("msg"))
            return out
        out["qa_warn"] = bool(qa.get("warn"))
    except Exception as e:
        out["error"] = "%s: %s" % (type(e).__name__, e)
        return out
    for sname, spec in strategies.items():
        cfg_s = strategy_cfg(cfg_lane, spec)
        try:
            res = qr_engine.walkforward(df, sname, spec, cfg_s, None)
            if res is None:
                out["rows"].append(dict(strategy=sname, validation_status="NONE"))
                continue
            trades, ok = oos_trades(df, spec, cfg_s, res)
            s_day, e_day = oos_window_days(df, res)
            if placebo:
                oos = res.get("oos") or {}
                out["rows"].append(dict(strategy=sname, validation_status=res.get("validation_status"),
                                        tstat=oos.get("tstat"), n=oos.get("n"), total=oos.get("total"),
                                        win=(s_day, e_day), daily=daily_R(trades), recon_ok=ok))
            else:
                row = qr_engine._jsonable(dict(res, symbol=lane["name"], interval=lane["interval"]))
                row.update(cohort=spec.get("cohort"), max_hold_bars=int(cfg_s["max_hold_bars"]),
                           slippage=float(cfg_s["slippage"]), trades=trades, win=(s_day, e_day), recon_ok=ok,
                           hypothesis=spec.get("hypothesis"), expected_regime=spec.get("expected_regime"),
                           failure_regime=spec.get("failure_regime"))
                out["rows"].append(row)
        except Exception as e:
            out["rows"].append(dict(strategy=sname, validation_status="ERROR", err="%s: %s" % (type(e).__name__, e)))
    out["elapsed"] = round(time.time() - t0, 1)
    return out


def _run_tasks(tasks, workers, on_done):
    if workers and int(workers) > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            futs = [ex.submit(_task, t) for t in tasks]
            for fu in as_completed(futs):
                on_done(fu.result())
    else:
        for t in tasks:
            on_done(_task(t))


def build_plan(lanes, cfg, strategies, slip, intraday_root=None, yahoo_root=None, log=print):
    plan, missing = [], []
    for ln in lanes:
        kl = load_lane(ln, intraday_root, yahoo_root)
        if kl is None:
            missing.append(lane_key(ln))
            log("  [缺] %s(先跑 spot_intraday.py --rebuild --intervals 4h 1d / spot_ingest.py --fetch)" % lane_key(ln))
            continue
        cfg_lane = PG.lane_cfg(cfg, ln["perp"], ln["interval"], slip)
        strats = lane_strategies(strategies, ln)
        if strats:
            plan.append((ln, kl, cfg_lane, strats))
    return plan, missing


def block_bars_of(interval):
    return PG.block_bars_for(interval, 24)


def assert_shared_calendar(plan):
    by_iv = {}
    for ln, kl, _c, _s in plan:
        by_iv.setdefault(ln["interval"], []).append((lane_key(ln), set((kl["open_time"].values.astype("int64") // DAY_MS).tolist())))
    bad = []
    for iv, items in by_iv.items():
        ref_key, ref = items[0]
        for k, days in items[1:]:
            if days != ref:
                bad.append("%s vs %s:差 %d 天" % (k, ref_key, len(days ^ ref)))
    if bad:
        raise ValueError("shared_segment 需要同週期 lane 的日曆一致:" + ";".join(bad[:6]))
    return True


def normalize_volume(df, n=VOLUME_NORM_BARS):
    if "volume" not in df.columns:
        return df
    v = df["volume"].astype(float)
    if not (v > 0).any():
        return df
    base = v.where(v > 0).rolling(int(n), min_periods=max(2, int(n) // 2)).median().shift(1)
    out = df.copy()
    out["volume"] = (v / base.where(base > 0)).values
    return out


def day_keys(seed, run_idx):
    rng = np.random.default_rng([int(seed), int(run_idx), 20260930])
    return rng.random(DAY_KEY_N)


def lane_segments(n, cfg):
    split = int(n * cfg["train_frac"])
    mode = qr_engine._wf_validate(cfg)
    if mode == "single":
        return [(0, split), (split, n)]
    _req, folds = qr_engine._wf_resolve_folds(cfg, n - split)
    return [(0, split)] + [tuple(b) for b in qr_engine._wf_fold_bounds(split, n, folds)]


def segment_day_perm(df, cfg, keys):
    n = len(df)
    days = (df["open_time"].values.astype("int64") // DAY_MS) - DAY_KEY_START
    if days.min() < 0 or days.max() >= DAY_KEY_N:
        raise ValueError("bar 日期超出日期鍵表範圍(1990~2035)")
    perm = np.empty(n, dtype=np.int64)
    perm[0] = 0
    for a, b in lane_segments(n, cfg):
        a = max(a, 1)
        if b <= a:
            continue
        idx = np.arange(a, b)
        d = days[a:b]
        starts = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
        ends = np.r_[starts[1:], len(d)]
        order = np.argsort(keys[d[starts]], kind="stable")
        out = np.concatenate([idx[starts[k]:ends[k]] for k in order]) if len(starts) else idx
        perm[a:b] = out
    return perm


def path_from_perm(df, perm):
    n = len(df)
    o = np.asarray(df["open"].values, dtype=float)
    h = np.asarray(df["high"].values, dtype=float)
    l = np.asarray(df["low"].values, dtype=float)
    c = np.asarray(df["close"].values, dtype=float)
    if n == 0:
        return df.copy().reset_index(drop=True)
    for name, arr in (("open", o), ("high", h), ("low", l), ("close", c)):
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
            raise ValueError("%s 含非有限或 <=0 的值" % name)
    perm = np.asarray(perm, dtype=np.int64)
    if perm[0] != 0 or len(perm) != n or len(set(perm.tolist())) != n:
        raise ValueError("perm 必須是 0..n-1 的排列且 perm[0] == 0")
    lr = np.diff(np.log(c))
    logc = np.empty(n)
    logc[0] = math.log(c[0])
    if n > 1:
        logc[1:] = logc[0] + np.cumsum(lr[perm[1:] - 1])
    c_new = np.exp(logc)
    c_new[0] = c[0]
    o_new = c_new * (o[perm] / c[perm])
    h_new = c_new * (h[perm] / c[perm])
    l_new = c_new * (l[perm] / c[perm])
    h_new = np.maximum(h_new, np.maximum(o_new, c_new))
    l_new = np.minimum(l_new, np.minimum(o_new, c_new))
    out = df.iloc[perm].reset_index(drop=True).copy()
    for col in ("open_time", "close_time"):
        if col in df.columns:
            out[col] = df[col].values
    out["open"] = o_new
    out["high"] = h_new
    out["low"] = l_new
    out["close"] = c_new
    return out


def lab_fingerprint(plan):
    import hashlib
    items = []
    for ln, kl, cfg_lane, strats in plan:
        items.append([lane_key(ln), int(len(kl)), int(kl["open_time"].iloc[0]), int(kl["open_time"].iloc[-1]),
                      int(block_bars_of(ln["interval"])), int(cfg_lane["max_hold_bars"]),
                      [[k, sorted((g, list(v)) for g, v in s["grid"].items()), s.get("max_hold_bars")]
                       for k, s in sorted(strats.items())]])
    raw = json.dumps(sorted(items, key=lambda x: x[0]), ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def threshold_interval(maxima, q=95, n_boot=2000, seed=20260930):
    v = np.asarray([x for x in (maxima or []) if x is not None], dtype=float)
    if len(v) < 5:
        return None
    rng = np.random.default_rng(seed)
    est = [PG.percentile(list(v[rng.integers(0, len(v), len(v))]), q) for _ in range(int(n_boot))]
    return float(np.percentile(est, 5)), float(np.percentile(est, 95))


def run_real(plan, workers=1, log=print):
    tasks = [(0, ln, kl, cfg_lane, strats, block_bars_of(ln["interval"]), 0, False, "legacy") for ln, kl, cfg_lane, strats in plan]
    recs = []
    t0 = time.time()

    def done(rec):
        recs.append(rec)
        log("  lane %-10s %-3s %s  %5.0fs  (%d/%d,累計 %.0fs)" % (
            rec["name"], rec["interval"], ("ERR " + rec["error"]) if rec["error"] else "%d 策略" % len(rec["rows"]),
            rec["elapsed"], len(recs), len(tasks), time.time() - t0))
    _run_tasks(tasks, workers, done)
    meta = {lane_key(ln): (ln, kl) for ln, kl, _c, _s in plan}
    rows, errors = [], []
    for rec in sorted(recs, key=lambda r: r["lane"]):
        if rec["error"]:
            errors.append("%s: %s" % (rec["lane"], rec["error"]))
            continue
        ln, kl = meta[rec["lane"]]
        years = round((int(kl["open_time"].iloc[-1]) - int(kl["open_time"].iloc[0])) / (365.25 * DAY_MS), 2)
        for r in rec["rows"]:
            r.update(symbol=ln["name"], interval=ln["interval"], perp=ln["perp"],
                     asset_class=qr_strategies.asset_class_of(ln["perp"]), years=years, n_bars=int(len(kl)))
            if r.get("err"):
                errors.append("%s|%s: %s" % (rec["lane"], r["strategy"], r["err"]))
            rows.append(r)
    return rows, errors


def run_null(plan, n_runs, seed, workers=1, min_oos=20, null_mode=DEFAULT_NULL_MODE, log=print):
    n_runs = int(n_runs)
    if null_mode not in NULL_MODES:
        raise ValueError("unknown null_mode %r" % null_mode)
    tasks = []
    for r in range(n_runs):
        for ln, kl, cfg_lane, strats in plan:
            tasks.append((r, ln, kl, cfg_lane, strats, block_bars_of(ln["interval"]), seed, True, null_mode))
    per_run = {r: [] for r in range(n_runs)}
    t0 = time.time()
    done_runs = [0]
    lane_max, fam_max, per_row, per_fam, errors = [None] * n_runs, [None] * n_runs, {}, {}, []
    fam_by_run = [dict() for _ in range(n_runs)]
    fam_trades_by_run = [dict() for _ in range(n_runs)]

    def finish(r):
        ts, fams = [], {}
        for rec in per_run[r]:
            if rec["error"]:
                errors.append("run%d %s: %s" % (r, rec["lane"], rec["error"]))
                continue
            for row in rec["rows"]:
                if row.get("validation_status") == "ERROR":
                    errors.append("run%d %s|%s: %s" % (r, rec["lane"], row.get("strategy"), row.get("err")))
                if row.get("validation_status") != "VALID" or row.get("tstat") is None:
                    continue
                if row.get("n") is not None and int(row["n"]) >= int(min_oos):
                    ts.append(float(row["tstat"]))
                    per_row.setdefault("%s|%s" % (rec["lane"], row["strategy"]), []).append(float(row["tstat"]))
                fkey = "%s|%s" % (row["strategy"], rec["interval"])
                fams.setdefault(fkey, []).append((row["win"][0], row["win"][1], row["daily"]))
                fam_trades_by_run[r][fkey] = fam_trades_by_run[r].get(fkey, 0) + int(row.get("n") or 0)
        ft = []
        for fam, items in fams.items():
            pf = pooled_family(items)
            if pf:
                per_fam.setdefault(fam, []).append(pf["t"])
                fam_by_run[r][fam] = pf["t"]
                ft.append(pf["t"])
        lane_max[r] = max(ts) if ts else None
        fam_max[r] = max(ft) if ft else None
        done_runs[0] += 1
        el = time.time() - t0
        log("  run %3d/%d: lane 最大 t=%s  家族最大 t=%s  elapsed=%6.0fs  eta≈%5.0fs" % (
            r + 1, n_runs, "null" if lane_max[r] is None else "%+.2f" % lane_max[r],
            "null" if fam_max[r] is None else "%+.2f" % fam_max[r], el, el / done_runs[0] * (n_runs - done_runs[0])))
        per_run[r] = None

    n_per_run = len(plan)

    def done(rec):
        per_run[rec["run"]].append(rec)
        if len(per_run[rec["run"]]) == n_per_run:
            finish(rec["run"])
    _run_tasks(tasks, workers, done)
    fam_null = {}
    for fam, vals in per_fam.items():
        v = np.asarray(vals, dtype=float)
        tr = [fam_trades_by_run[r].get(fam) for r in range(n_runs) if fam in fam_trades_by_run[r]]
        fam_null[fam] = dict(mean=float(v.mean()), sd=(float(v.std(ddof=1)) if len(v) > 1 else 0.0), n=int(len(v)),
                             n_trades_mean=(float(np.mean(tr)) if tr else None))
    all_fams = set(fam_null)
    zmax, n_missing_runs = [], 0
    for r in range(n_runs):
        if set(fam_by_run[r]) != all_fams:
            n_missing_runs += 1
            zmax.append(None)
            continue
        zs = [(t - fam_null[f]["mean"]) / fam_null[f]["sd"] for f, t in fam_by_run[r].items() if fam_null[f]["sd"] > 0]
        zmax.append(max(zs) if zs else None)
    return dict(n_runs=n_runs, seed=int(seed), null_mode=null_mode, lane_max_t=lane_max, family_max_t=fam_max,
                p95_lane_max_t=PG.percentile(lane_max, 95), p99_lane_max_t=PG.percentile(lane_max, 99),
                p95_family_max_t=PG.percentile(fam_max, 95), p99_family_max_t=PG.percentile(fam_max, 99),
                family_null=fam_null, zmax=zmax, p95_zmax=PG.percentile(zmax, 95), p99_zmax=PG.percentile(zmax, 99),
                n_runs_missing_family=n_missing_runs,
                per_row=per_row, per_family=per_fam, errors=errors[:50], elapsed_sec=round(time.time() - t0, 1))


def null_p(real_t, null_ts):
    if real_t is None or not null_ts:
        return None
    k = sum(1 for v in null_ts if v >= real_t)
    return (1 + k) / (1 + len(null_ts))


def family_pass(fam, p95_family_max):
    if not fam or fam.get("total_R", 0) <= 0 or fam.get("frac_lanes_pos", 0) < MIN_FRAC_POS:
        return False
    if "total_R_after_funding" in fam and not fam["total_R_after_funding"] > 0:
        return False
    if p95_family_max is None:
        return None
    return bool(fam["t"] > p95_family_max)


def family_pass_std(fam, null):
    if not fam or fam.get("total_R", 0) <= 0 or fam.get("frac_lanes_pos", 0) < MIN_FRAC_POS:
        return False
    if "total_R_after_funding" in fam and not fam["total_R_after_funding"] > 0:
        return False
    if not null or null.get("p95_zmax") is None:
        return None
    fn = (null.get("family_null") or {}).get("%s|%s" % (fam["strategy"], fam["interval"]))
    if not fn or not fn.get("sd"):
        return None
    return bool((fam["t"] - fn["mean"]) / fn["sd"] > null["p95_zmax"])


def build_families(rows):
    fams = {}
    for r in rows:
        if r.get("validation_status") != "VALID":
            continue
        key = "%s|%s" % (r["strategy"], r["interval"])
        f = fams.setdefault(key, dict(strategy=r["strategy"], interval=r["interval"], cohort=r.get("cohort"),
                                      lanes=[], items=[], items_f=[], items_x=[], rx=[], n_trades=0, pos=0))
        f["lanes"].append(r["symbol"])
        f["items"].append((r["win"][0], r["win"][1], daily_R(r.get("trades") or [], "R")))
        f["items_f"].append((r["win"][0], r["win"][1], daily_R(r.get("trades") or [], "R_f")))
        if all("R_x" in t for t in (r.get("trades") or [])):
            f["items_x"].append((r["win"][0], r["win"][1], daily_R(r.get("trades") or [], "R_x")))
            f["rx"].extend(t["R_x"] for t in (r.get("trades") or []))
        f["n_trades"] += len(r.get("trades") or [])
        f["pos"] += int(((r.get("oos") or {}).get("total") or 0) > 0)
    out = {}
    for key, f in fams.items():
        pf = pooled_family(f["items"]) or dict(t=0.0, total_R=0.0, n_days=0, mean_R_per_day=0.0, years=0.0)
        pff = pooled_family(f["items_f"]) or dict(t=0.0, total_R=0.0)
        pfx = (pooled_family(f["items_x"]) if len(f["items_x"]) == len(f["items"]) else None)
        out[key] = dict(strategy=f["strategy"], interval=f["interval"], cohort=f["cohort"], lanes=f["lanes"],
                        n_lanes=len(f["lanes"]), n_trades=f["n_trades"], frac_lanes_pos=f["pos"] / max(1, len(f["lanes"])),
                        t=pf["t"], total_R=pf["total_R"], n_days=pf["n_days"], years=pf.get("years"),
                        R_per_year=(pf["total_R"] / pf["years"]) if pf.get("years") else None,
                        t_after_funding=pff["t"], total_R_after_funding=pff["total_R"],
                        t_excess=(pfx["t"] if pfx else None), total_R_excess=(pfx["total_R"] if pfx else None),
                        t_excess_per_trade=(t_of(f["rx"]) if pfx and f["rx"] else None))
    return out


def judge(rows, fams, null, min_oos):
    p95_lane = (null or {}).get("p95_lane_max_t")
    p95_fam = (null or {}).get("p95_family_max_t")
    for r in rows:
        r["lane_pass"] = SPR.gate_a(r, p95_lane, min_oos)
        key = "%s|%s|%s" % (r["symbol"], r["interval"], r["strategy"])
        r["null_p"] = null_p((r.get("oos") or {}).get("tstat"), ((null or {}).get("per_row") or {}).get(key))
    for key, f in fams.items():
        f["pass"] = family_pass(f, p95_fam)
        fn = ((null or {}).get("family_null") or {}).get(key)
        f["null_mean"] = fn["mean"] if fn else None
        f["null_sd"] = fn["sd"] if fn else None
        f["z"] = ((f["t"] - fn["mean"]) / fn["sd"]) if fn and fn.get("sd") else None
        f["pass_std"] = family_pass_std(f, null)
        f["null_n_trades_mean"] = fn.get("n_trades_mean") if fn else None
        f["trade_ratio_vs_null"] = (f["n_trades"] / fn["n_trades_mean"]) if fn and fn.get("n_trades_mean") else None
    for key, f in fams.items():
        ctl_key = "%s|%s" % (CONTROL_OF.get(f["strategy"], ""), f["interval"])
        ctl = fams.get(ctl_key) if f["strategy"] in CONTROL_OF else None
        f["control"] = ctl_key if ctl else None
        f["control_z"] = ctl.get("z") if ctl else None
        f["beats_control"] = ((f["z"] > ctl["z"]) if (ctl and f.get("z") is not None and ctl.get("z") is not None) else None)
        f["excess_pos"] = (f["t_excess"] > 0) if f.get("t_excess") is not None else None
        pp = f["pass_std"]
        if pp is True:
            if f["excess_pos"] is not True:
                pp = False
            elif ctl and f["beats_control"] is not True:
                pp = False
        f["pass_prereg"] = pp
        f["null_p"] = null_p(f["t"], ((null or {}).get("per_family") or {}).get(key))
        f["fw_p"] = null_p(f["t"], [v for v in ((null or {}).get("family_max_t") or []) if v is not None])
        f["survives_funding"] = bool(f["total_R_after_funding"] > 0)
    return rows, fams


def perp_bars(perp, interval, cache_dir):
    kl, _p = PG.load_kline_cache(cache_dir, perp, "1h")
    if kl is None or not len(kl):
        return None
    b = SI.resample_bars(kl, interval, merge_sunday=False)
    wd = ((b["open_time"].values // DAY_MS) + 3) % 7
    return b[wd < 5].reset_index(drop=True)


def perp_check(row, spec, cfg_s, cache_dir):
    if row.get("validation_status") != "VALID" or not row.get("params"):
        return None
    df = perp_bars(row["perp"], row["interval"], cache_dir)
    if df is None or len(df) < 60:
        return None
    ft, fr = PG.load_funding_cache(cache_dir, row["perp"])
    fl = qr_engine.make_fund_lookup(ft, fr) if ft is not None else None
    p = row["params"]
    ex = row.get("exit") or {}
    L, S = qr_core.entry_signals(spec["fn"], df, p)
    exitp = dict(atr_mult=p["atr_mult"], rr=p["rr"], exit_mode=ex.get("exit_mode", "fixed"),
                 be_trigger=float(ex.get("be_trigger", 0.0)), trail_k=float(ex.get("trail_k", 0.0)))
    nets = qr_core.backtest(df, L, S, qr_data.atr(df, 14).values, exitp, dict(cfg_s, use_funding=True), fl)
    n = len(nets)
    return dict(n=n, total=float(sum(nets)), ev=(float(np.mean(nets)) if n else 0.0), t=t_of(nets), bars=int(len(df)),
                funding_included=fl is not None)


def _atomic_write_text(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex)
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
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


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def rows_to_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(CSV_COLS), extrasaction="ignore")
    w.writeheader()
    for r in rows:
        o, wf, pc = r.get("oos") or {}, r.get("wf") or {}, r.get("perp_check") or {}
        tr = r.get("trades") or []
        w.writerow(dict(lane=r["symbol"], perp=r.get("perp"), asset_class=r.get("asset_class"), interval=r["interval"],
                        strategy=r["strategy"], cohort=r.get("cohort"), years=r.get("years"), status=r.get("validation_status"),
                        oos_n=o.get("n"), oos_t=o.get("tstat"), oos_total=o.get("total"), oos_ev=o.get("ev"),
                        ci_excl0=o.get("ci_excludes_zero"), folds_valid=wf.get("folds_valid"), pstab=wf.get("param_stability"),
                        params=json.dumps(r.get("params"), ensure_ascii=False), exit_mode=(r.get("exit") or {}).get("exit_mode"),
                        max_hold_bars=r.get("max_hold_bars"), lane_pass=r.get("lane_pass"), null_p=r.get("null_p"),
                        R_total=(sum(t["R"] for t in tr) if tr else None), R_mean=(float(np.mean([t["R"] for t in tr])) if tr else None),
                        fund_daily=r.get("fund_daily"), total_after_funding=(sum(t["net_f"] for t in tr) if tr else None),
                        R_total_after_funding=(sum(t["R_f"] for t in tr) if tr else None),
                        perp_n=pc.get("n"), perp_total=pc.get("total"), perp_t=pc.get("t"), recon_ok=r.get("recon_ok"),
                        drift_ann_train=(r.get("drift") or {}).get("ann_train"), drift_ann_oos=(r.get("drift") or {}).get("ann_oos"),
                        excess_ev=(float(np.mean([t["net_x"] for t in tr])) if tr and all("net_x" in t for t in tr) else None),
                        excess_t=(t_of([t["net_x"] for t in tr]) if tr and all("net_x" in t for t in tr) else None)))
    return buf.getvalue()


def trades_to_csv(rows):
    buf = io.StringIO()
    cols = ["lane", "interval", "strategy", "entry_utc", "exit_utc", "side", "net", "R", "hold_days", "net_f", "R_f", "reason"]
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        for t in r.get("trades") or []:
            w.writerow(dict(lane=r["symbol"], interval=r["interval"], strategy=r["strategy"],
                            entry_utc=pd.Timestamp(t["entry_time"], unit="ms").strftime("%Y-%m-%d %H:%M"),
                            exit_utc=pd.Timestamp(t["exit_time"], unit="ms").strftime("%Y-%m-%d %H:%M"),
                            side=t["side"], net=round(t["net"], 6), R=round(t["R"], 4), hold_days=round(t.get("hold_days", 0), 2),
                            net_f=round(t.get("net_f", t["net"]), 6), R_f=round(t.get("R_f", t["R"]), 4), reason=t["reason"]))
    return buf.getvalue()


def _f(v, fmt):
    return "-" if v is None else (fmt % v)


_MARK = {True: "✓", False: "✗", None: "?"}


def render(rows, fams, null, null_reason, errors, cfg, elapsed=None):
    L = []
    L.append("# 日線級新策略實驗室 — %s" % datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    L.append("")
    _reg_vol = any(r.get("strategy") in V2.STRATEGIES_VOL for r in rows)
    L.append("設計與判定規則:`docs/%s`(跑結果之前寫死)。" % (
        "G1提案_成交量策略_預先登記_2026-09-30.md" if _reg_vol else "G1提案_日線級新策略_設計與預先登記_2026-09-30.md"))
    L.append("走查同永續研究(anchored %s 折、同成本);現貨無資金費,改以對應永續的實際平均資金費事後扣除。" % cfg.get("wf_folds"))
    L.append("")
    valid = [r for r in rows if r.get("validation_status") == "VALID" and (r.get("oos") or {}).get("tstat") is not None]
    p95l = (null or {}).get("p95_lane_max_t")
    p95f = (null or {}).get("p95_family_max_t")
    L.append("## 總覽")
    L.append("")
    n_ctl = len({r["strategy"] for r in valid if r.get("cohort") != "new"})
    n_new = len({r["strategy"] for r in valid if r.get("cohort") == "new"})
    L.append("| 項目 | 對照組(%d 把) | 新策略(%d 把) |" % (n_ctl, n_new))
    L.append("|---|---|---|")
    for label, fn in (
        ("列數(VALID)", lambda rs: "%d" % len(rs)),
        ("OOS t 最大 / 中位", lambda rs: ("%.2f / %.2f" % (max(float(r["oos"]["tstat"]) for r in rs),
                                                     float(np.median([float(r["oos"]["tstat"]) for r in rs])))) if rs else "-"),
        ("OOS 總報酬 > 0 的列", lambda rs: "%d" % sum(1 for r in rs if (r["oos"].get("total") or 0) > 0)),
        ("CI 排除 0 且為正", lambda rs: "%d" % sum(1 for r in rs if r["oos"].get("ci_excludes_zero") and (r["oos"].get("total") or 0) > 0)),
        ("單 lane 通過", lambda rs: "%d%s" % (sum(1 for r in rs if r.get("lane_pass") is True),
                                           "(待 placebo)" if p95l is None else "")),
    ):
        L.append("| %s | %s | %s |" % (label, fn([r for r in valid if r.get("cohort") != "new"]),
                                      fn([r for r in valid if r.get("cohort") == "new"])))
    L.append("")
    L.append("| placebo 門檻 | 數值 |")
    L.append("|---|---|")
    if null:
        L.append("| 次數 / 重排方式 | %d / %s |" % (null.get("n_runs"), null.get("null_mode", "legacy")))
        if null.get("p95_zmax") is not None:
            L.append("| **主閘:家族標準化 z 最大值的 p95 / p99** | **%.2f** / %s |" % (null["p95_zmax"], _f(null.get("p99_zmax"), "%.2f")))
            iz = threshold_interval(null.get("zmax"))
            if iz:
                L.append("| 主閘 p95 的抽樣區間(5%%~95%%) | %.2f ~ %.2f |" % iz)
            if null.get("n_runs_missing_family"):
                L.append("| 缺家族而不計入門檻的 run | %d |" % null["n_runs_missing_family"])
        L.append("| 單 lane:純運氣最大 t 的 p95 / p99 | %s / %s |" % (_f(p95l, "%.2f"), _f(null.get("p99_lane_max_t"), "%.2f")))
        L.append("| 家族:純運氣最大 t 的 p95 / p99 | %s / %s |" % (_f(p95f, "%.2f"), _f(null.get("p99_family_max_t"), "%.2f")))
        il, if_ = threshold_interval(null.get("lane_max_t")), threshold_interval(null.get("family_max_t"))
        if il and if_:
            L.append("| p95 門檻的抽樣區間(5%%~95%%) | 單 lane %.2f ~ %.2f;家族 %.2f ~ %.2f |" % (il[0], il[1], if_[0], if_[1]))
            L.append("| 提醒 | %d 次的 p95 由最大的 2、3 個值內插而來,門檻附近的判定不穩;要定案需 ≥ 300 次 |" % null.get("n_runs"))
    else:
        L.append("| 狀態 | 未跑:%s |" % null_reason)
    bad = [r for r in valid if r.get("recon_ok") is False]
    if bad:
        L.append("")
        L.append("⚠ 交易重建與走查不一致 %d 列(家族層與資金費調整對這些列不可信):%s" % (
            len(bad), "、".join("%s|%s|%s" % (r["symbol"], r["interval"], r["strategy"]) for r in bad[:8])))
    L.append("")
    L.append("## 家族層(同一把策略跨標的合成每日損益;R = 停損距離為單位)")
    L.append("")
    L.append("「扣漲幅後」= 每筆再減去同一段時間隨便持有該資產的期望報酬(**事後診斷**,不是預先登記的閘)。")
    L.append("")
    L.append("p 值 = 與自己家族的 null 比;整體 p = 與「所有家族最大值」的 null 比(多重比較後)。")
    L.append("")
    L.append("z = (t − 家族自己 null 的平均) ÷ 標準差。**主閘通過 = z > 所有家族 z 最大值的 p95,且扣漲幅後超額 t > 0,且(有對照組時)z 高於對照組**"
             "(預先登記 §4)。「原始閘」= 第一輪的未標準化規則。交易數比 = 真資料 OOS 筆數 ÷ null 平均(0.7~1.4 之外表示 null 跑的不是同一把策略)。")
    L.append("")
    L.append("| 策略 | 週期 | 組別 | lane 數 | 交易筆數 | 交易數比 | 正報酬 lane | 總 R | 每年 R | t | null 平均 / sd | z | 主閘 | 扣資金費後總 R | 扣後 t | p 值 | 整體 p | 原始閘 | 扣漲幅後總 R | 扣漲幅後 t |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, f in sorted(fams.items(), key=lambda kv: -kv[1]["t"]):
        L.append("| %s | %s | %s | %d | %d | %s | %d/%d | %+.1f | %s | %.2f | %s / %s | %s | %s | %+.1f | %.2f | %s | %s | %s | %s | %s |" % (
            f["strategy"], f["interval"], "新" if f["cohort"] == "new" else "對照", f["n_lanes"], f["n_trades"],
            _f(f.get("trade_ratio_vs_null"), "%.2f"),
            round(f["frac_lanes_pos"] * f["n_lanes"]), f["n_lanes"], f["total_R"], _f(f.get("R_per_year"), "%+.1f"),
            f["t"], _f(f.get("null_mean"), "%.2f"), _f(f.get("null_sd"), "%.2f"), _f(f.get("z"), "%.2f"),
            _MARK[f.get("pass_prereg", f.get("pass_std"))],
            f["total_R_after_funding"], f["t_after_funding"], _f(f.get("null_p"), "%.2f"), _f(f.get("fw_p"), "%.2f"),
            _MARK[f.get("pass")],
            _f(f.get("total_R_excess"), "%+.1f"), _f(f.get("t_excess"), "%.2f")))
    ctl_rows = [f for f in fams.values() if f.get("control")]
    if ctl_rows:
        L.append("")
        L.append("## 新策略 vs 對照組(同一套 null 的 z;成交量有貢獻 = 新策略 z 高於對照組)")
        L.append("")
        L.append("| 新策略 | z | 對照組 | 對照組 z | 新策略較高 | 扣漲幅後超額 t > 0 | 主閘 |")
        L.append("|---|---|---|---|---|---|---|")
        for f in sorted(ctl_rows, key=lambda x: x["strategy"]):
            L.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                f["strategy"], _f(f.get("z"), "%.2f"), f["control"].split("|")[0], _f(f.get("control_z"), "%.2f"),
                _MARK[f.get("beats_control")], _MARK[f.get("excess_pos")], _MARK[f.get("pass_prereg")]))
    seen = {}
    for r in valid:
        if r.get("drift"):
            seen.setdefault((r["symbol"], r["interval"]), r["drift"])
    if seen:
        L.append("")
        L.append("## 資產本身的漲幅(訓練段 vs OOS 段,年化)")
        L.append("")
        if (null or {}).get("null_mode") == "shared_segment":
            L.append("OOS 段漲幅高於訓練段時,偏多的策略光靠持有就賺;本輪 placebo 在各段內重排,假路徑保留各段漲幅(null 已含此效果)。")
        else:
            L.append("OOS 段漲幅高於訓練段時,偏多的策略光靠持有就賺;placebo 重排整段歷史,假路徑 OOS 段的漲幅 = 全期平均,對偏多策略偏鬆。")
        L.append("")
        L.append("| lane | 週期 | 訓練段 | OOS 段 |")
        L.append("|---|---|---|---|")
        for (sym, itv), d in sorted(seen.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            L.append("| %s | %s | %+.1f%% | %+.1f%% |" % (sym, itv, d["ann_train"] * 100, d["ann_oos"] * 100))
    L.append("")
    L.append("## 新策略逐 lane")
    L.append("")
    L.append("永續對照少於 5 筆不列 t(樣本太少,數字無意義)。超額 EV = 每筆淨報酬扣掉資產本身漲幅(事後診斷)。")
    L.append("")
    L.append("| 策略 | lane | 週期 | 年 | OOS 筆 | t | 總報酬 | 每筆 EV | 超額 EV | 超額 t | CI 排除 0 | 折 | 總 R | 扣資金費後總報酬 | 永續 筆 / 總報酬 / t | 單 lane 通過 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted([r for r in valid if r.get("cohort") == "new"], key=lambda r: (r["strategy"], r["interval"], -float(r["oos"]["tstat"]))):
        o, wf, pc, tr = r["oos"], r.get("wf") or {}, r.get("perp_check") or {}, r.get("trades") or []
        xs = [t["net_x"] for t in tr if "net_x" in t]
        L.append("| %s | %s | %s | %.1f | %d | %.2f | %+.1f%% | %+.3f%% | %s | %s | %s | %s/%s | %s | %s | %s | %s |" % (
            r["strategy"], r["symbol"], r["interval"], r.get("years") or 0, o["n"], o["tstat"], o["total"] * 100, o["ev"] * 100,
            _f(float(np.mean(xs)) * 100 if xs else None, "%+.3f%%"), _f(t_of(xs) if xs else None, "%.2f"),
            "✓" if o.get("ci_excludes_zero") else "✗", wf.get("folds_valid"), wf.get("folds"),
            _f(sum(t["R"] for t in tr) if tr else None, "%+.1f"),
            _f(sum(t["net_f"] for t in tr) * 100 if tr else None, "%+.1f%%"),
            ("%d / %+.1f%% / %s" % (pc["n"], pc["total"] * 100, ("%.2f" % pc["t"]) if pc["n"] >= 5 else "-")) if pc else "-",
            _MARK[r.get("lane_pass")]))
    L.append("")
    L.append("## 對照組依 t 排序前 12 列")
    L.append("")
    L.append("| 策略 | lane | 週期 | OOS 筆 | t | 總報酬 | CI 排除 0 | 總 R | 扣資金費後總報酬 | 單 lane 通過 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted([r for r in valid if r.get("cohort") != "new"], key=lambda r: -float(r["oos"]["tstat"]))[:12]:
        o, tr = r["oos"], r.get("trades") or []
        L.append("| %s | %s | %s | %d | %.2f | %+.1f%% | %s | %s | %s | %s |" % (
            r["strategy"], r["symbol"], r["interval"], o["n"], o["tstat"], o["total"] * 100,
            "✓" if o.get("ci_excludes_zero") else "✗", _f(sum(t["R"] for t in tr) if tr else None, "%+.1f"),
            _f(sum(t["net_f"] for t in tr) * 100 if tr else None, "%+.1f%%"), _MARK[r.get("lane_pass")]))
    L.append("")
    by = {}
    for r in valid:
        by.setdefault(r["interval"], []).append(float(r["oos"]["tstat"]))
    L.append("## 週期對照(所有策略的 t 值中位數)")
    L.append("")
    L.append("| 週期 | 列數 | t 中位 | t > 0 的比例 |")
    L.append("|---|---|---|---|")
    for k in ("4h", "1d"):
        if k in by:
            L.append("| %s | %d | %.2f | %.0f%% |" % (k, len(by[k]), float(np.median(by[k])), 100 * np.mean(np.asarray(by[k]) > 0)))
    L.append("")
    nm_ = (null or {}).get("null_mode", "legacy")
    if nm_ == "legacy":
        L.append("## 已知的方法限制(第一輪 legacy 重排;2026-09-30 獨立審查;都讓門檻偏鬆或檢定力偏低)")
        L.append("")
        L.append("| 項目 | 影響 |")
        L.append("|---|---|")
        L.append("| placebo 重排整段歷史,假路徑 OOS 段只有全期平均漲幅 | 對偏多策略偏鬆;8 條日線 lane 的家族閘誤報率約 10%(名目 5%) |")
        L.append("| 各 lane 獨立重排,真實資產卻高度相關(金銀 0.79、WTI-Brent 0.89、股票 0.47~0.70) | 家族 t 的離散度被低估,趨勢家族偏鬆 |")
        L.append("| 30 次的 p95 門檻抽樣誤差大 | 門檻附近的判定不穩 |")
        L.append("| 所有家族共用一個最大值門檻,但各家族 null 的平均差很多 | 對多空對稱與 4h 家族偏嚴(漏報) |")
        L.append("| dip_long 就是對照組 rsi2 的做多那一半(同格點) | 「新策略贏對照組」只代表拿掉空單,不是新優勢 |")
        L.append("| turn_of_month 不含假日表 | 260 個月漏掉 11 個月、5 次晚一天進場(檢定力下降) |")
        L.append("| Brent 序列含換月跳空(84 次 > 1%) | 可能美化 Brent 上的趨勢策略 |")
        L.append("| 走查在每折測試段重算指標 | 日線每折開頭 18~36% 的 K 線無法出訊號(檢定力下降) |")
        L.append("| 時間停損:研究路徑 max_hold=3 持有 4 根,實盤死區計數持有 3 根 | 晉升前須對齊 |")
    else:
        L.append("## 本輪方法(shared_segment)與仍存在的限制")
        L.append("")
        L.append("| 項目 | 說明 |")
        L.append("|---|---|")
        L.append("| placebo | 訓練段與每個 OOS 折內各自重排(各段漲幅保留);所有 lane 共用日期亂數鍵(日曆一致 → 跨資產相關保留;build_plan 對日曆不一致 fail-loud) |")
        L.append("| 成交量 | 真資料與 null 都先除以前 252 根中位數(平穩化),null 才跑同一把策略;「交易數比」欄檢查 |")
        L.append("| 主閘 | 各家族以自身 null 標準化後取最大值的 p95(模擬 FWER 5.6%%);次數 %d |" % (null or {}).get("n_runs", 0))
        L.append("| 仍存在 | 不含假日表;每折重算指標(檢定力下降);選股偏誤(都是今天有名的科技股);Yahoo 日線為正規盤 |")
    if errors:
        L.append("")
        L.append("## 錯誤")
        L.extend("- %s" % e for e in errors[:30])
    if elapsed is not None:
        L.append("")
        L.append("耗時 %.0f 秒。" % elapsed)
    return "\n".join(L) + "\n"


def write_all(out_dir, rows, fams, null, report):
    slim = [{k: v for k, v in r.items() if k != "trades"} for r in rows]
    _atomic_write_text(os.path.join(out_dir, "results.json"), json.dumps(rows, ensure_ascii=False, default=_jd))
    _atomic_write_text(os.path.join(out_dir, "results.csv"), rows_to_csv(rows))
    _atomic_write_text(os.path.join(out_dir, "trades.csv"), trades_to_csv(rows))
    _atomic_write_text(os.path.join(out_dir, "families.json"), json.dumps(fams, ensure_ascii=False, indent=1, default=_jd))
    _atomic_write_text(os.path.join(out_dir, "report.md"), report)
    return slim


def run(lanes=None, workers=4, placebo_runs=0, seed=12345, out_dir=OUT_DIR, intraday_root=None, yahoo_root=None,
        perp_cache=None, report_only=False, strategies=None, registry="v2", null_mode=DEFAULT_NULL_MODE, log=print):
    lanes = list(lanes or LANES)
    cfg = make_lab_cfg(qr_data.CONFIG, lanes)
    strategies = strategies or lab_strategies(registry)
    perp_cache = perp_cache or os.path.join(HERE, qr_data.CONFIG.get("cache_dir", "data_cache"))
    slip = qr_engine._load_slippage_table(dict(qr_data.CONFIG))
    min_oos = int(cfg["min_trades_oos"])
    t0 = time.time()
    errors = []
    plan = None
    if report_only:
        rows = json.load(open(os.path.join(out_dir, "results.json"), encoding="utf-8"))
        for r in rows:
            if r.get("win"):
                r["win"] = tuple(r["win"])
    else:
        plan, missing = build_plan(lanes, cfg, strategies, slip, intraday_root, yahoo_root, log=log)
        errors += ["缺資料 %s" % m for m in missing]
        if not plan:
            log("[錯誤] 沒有任何 lane 可跑")
            return None
        if null_mode == "shared_segment":
            assert_shared_calendar(plan)
        log("[走查] %d lanes、%d 個 (lane, 策略) 組合、workers=%d、null_mode=%s" % (len(plan), sum(len(p[3]) for p in plan), workers, null_mode))
        rows, errs = run_real(plan, workers=workers, log=log)
        errors += errs
    null_path = os.path.join(out_dir, "placebo_null.json")
    null, null_reason = None, None
    if placebo_runs and int(placebo_runs) > 0:
        if plan is None:
            plan, _m = build_plan(lanes, cfg, strategies, slip, intraday_root, yahoo_root, log=log)
        log("[placebo] %d runs × %d lanes" % (int(placebo_runs), len(plan)))
        null = run_null(plan, int(placebo_runs), seed, workers=workers, min_oos=min_oos, null_mode=null_mode, log=log)
        null.update(schema=1, kind="strategy_lab_null", generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    lanes=[lane_key(l) for l in lanes], strategies=sorted(strategies), cfg_fingerprint=PG.cfg_fingerprint(cfg),
                    lab_fingerprint=lab_fingerprint(plan) + "|" + null_mode + "|voln%d" % VOLUME_NORM_BARS)
        _atomic_write_text(null_path, json.dumps(null, ensure_ascii=False, indent=1, default=_jd))
    elif os.path.exists(null_path):
        try:
            null = json.load(open(null_path, encoding="utf-8"))
            if sorted(null.get("lanes") or []) != sorted(lane_key(l) for l in lanes) \
                    or sorted(null.get("strategies") or []) != sorted(strategies) \
                    or null.get("cfg_fingerprint") != PG.cfg_fingerprint(cfg):
                null, null_reason = None, "既有 null 的 lane / 策略 / cfg 與本次不同 → 需重跑 placebo"
            elif null.get("lab_fingerprint"):
                if plan is None:
                    plan, _m = build_plan(lanes, cfg, strategies, slip, intraday_root, yahoo_root, log=lambda *_a: None)
                if null["lab_fingerprint"] != lab_fingerprint(plan) + "|" + null_mode + "|voln%d" % VOLUME_NORM_BARS:
                    null, null_reason = None, "既有 null 的資料版本 / 策略格點 / 時間停損與本次不同 → 需重跑 placebo"
        except Exception as e:
            null, null_reason = None, "null 檔讀取失敗(%s)" % type(e).__name__
    else:
        null_reason = "尚未跑 placebo(--placebo-runs N)"
    dfs = {lane_key(l): load_lane(l, intraday_root, yahoo_root) for l in lanes}
    for r in rows:
        df_l = dfs.get("%s|%s" % (r["symbol"], r["interval"]))
        r["drift"] = lane_drift(df_l, r) if (df_l is not None and r.get("validation_status") == "VALID") else None
        if r["drift"]:
            apply_drift(r.get("trades") or [], df_l, r["drift"]["mu_oos"], r["drift"].get("mu_oc_oos"))
    fcache = {}
    for r in rows:
        if r["perp"] not in fcache:
            fcache[r["perp"]] = funding_daily(r["perp"], perp_cache)
        r["fund_daily"] = fcache[r["perp"]]
        apply_funding(r.get("trades") or [], r["fund_daily"])
        if not report_only:
            spec = strategies.get(r["strategy"])
            try:
                cfg_s = strategy_cfg(PG.lane_cfg(cfg, r["perp"], r["interval"], slip), spec)
                r["perp_check"] = perp_check(r, spec, cfg_s, perp_cache) if spec else None
            except Exception as e:
                r["perp_check"] = None
                errors.append("永續對照 %s|%s|%s: %s" % (r["symbol"], r["interval"], r["strategy"], type(e).__name__))
    fams = build_families(rows)
    rows, fams = judge(rows, fams, null, min_oos)
    report = render(rows, fams, null, null_reason, errors, cfg, elapsed=time.time() - t0)
    write_all(out_dir, rows, fams, null, report)
    return dict(rows=rows, families=fams, null=null, null_reason=null_reason, errors=errors, report=report)


def _syn_lane(n, seed, step_ms, trend=0.0, vol=0.006, t0="2012-01-02"):
    rng = np.random.default_rng(seed)
    t = _ms(t0)
    rows, p, k = [], 100.0, 0
    while len(rows) < n:
        if ((t // DAY_MS) + 3) % 7 >= 5:
            t += step_ms
            continue
        c = max(1.0, p * math.exp(rng.normal(trend * math.sin(k / 250.0), vol)))
        rows.append((t, p, max(p, c) * (1 + abs(rng.normal(0, 0.001))), min(p, c) * (1 - abs(rng.normal(0, 0.001))), c, 0.0,
                     t + step_ms - 1))
        p, t, k = c, t + step_ms, k + 1
    return pd.DataFrame(rows, columns=SI.CANON_COLS)


def selftest():
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok)))
        print(("  ✓ " if ok else "  ✗ ") + name + (("  " + str(detail)) if detail and not ok else ""))

    base = qr_data.CONFIG
    strategies = lab_strategies()
    check("策略集合:8 對照 + 3 新,無資金費家族", sum(1 for s in strategies.values() if s["cohort"] == "baseline") == 8
          and sum(1 for s in strategies.values() if s["cohort"] == "new") == 3 and "funding_fade" not in strategies)
    check("LANES:對應永續都在研究 CONFIG.symbols、週期 ⊆ {4h, 1d}、無重複",
          all(l["perp"] in base["symbols"] and l["interval"] in INTERVALS for l in LANES)
          and len({lane_key(l) for l in LANES}) == len(LANES))
    gold4 = dict(name="HD_XAUUSD", perp="XAUUSDT", interval="4h")
    qqq1 = dict(name="YH_QQQ", perp="QQQUSDT", interval="1d")
    nsx4 = dict(name="HD_NSXUSD", perp="QQQUSDT", interval="4h")
    check("適用性以永續資產類別判定:黃金 4h 跑 tsmom、不跑 dip_long / turn_of_month",
          set(lane_strategies(strategies, gold4)) - set(qr_strategies.STRATEGIES) == {"tsmom"})
    check("QQQ 1d 三把新策略都跑;那斯達克 4h 不跑 turn_of_month",
          set(lane_strategies(strategies, qqq1)) - set(qr_strategies.STRATEGIES) == {"tsmom", "dip_long", "turn_of_month"}
          and "turn_of_month" not in lane_strategies(strategies, nsx4) and "dip_long" in lane_strategies(strategies, nsx4))
    check("失敗注入:拿代理名稱判類別會把黃金當股票(所以必須用永續)", qr_strategies.asset_class_of("HD_XAUUSD") != "metal"
          and qr_strategies.asset_class_of("XAUUSDT") == "metal")
    cfg = make_lab_cfg(base, [gold4, qqq1])
    cl = PG.lane_cfg(cfg, "QQQUSDT", "1d", {})
    check("lab cfg:無資金費 / 無流動性閘 / 其餘同 CONFIG;1d 時間停損 = 引擎預設",
          cfg["use_funding"] is False and cfg["universe_gate"] is False and cfg["taker_fee"] == base["taker_fee"]
          and cl["max_hold_bars"] == base["max_hold_bars"])
    check("strategy_cfg:turn_of_month 覆寫為 3、其餘回同一物件",
          strategy_cfg(cl, strategies["turn_of_month"])["max_hold_bars"] == 3 and strategy_cfg(cl, strategies["tsmom"]) is cl)

    sv = lab_strategies("vol")
    check("registry vol:3 新 + 2 對照(donchian、climax_novol),皆限股票 1d",
          sorted(k for k, v in sv.items() if v["cohort"] == "new") == ["vol_breakout", "vol_climax", "vol_premium"]
          and sorted(k for k, v in sv.items() if v["cohort"] == "control") == ["climax_novol", "donchian"]
          and all(v["asset_classes"] == ["equity"] and v["intervals"] == ["1d"] for v in sv.values()))
    check("lane set equity_vol:8 檔 Yahoo 日線(AVGO 因日曆不同移除)、類別皆 equity、無重複",
          len(LANES_EQUITY_VOL) == 8 and all(l["src"] == "yahoo" and qr_strategies.asset_class_of(l["perp"]) == "equity" for l in LANES_EQUITY_VOL)
          and len({l["name"] for l in LANES_EQUITY_VOL}) == 8 and "YH_AVGO" not in {l["name"] for l in LANES_EQUITY_VOL})
    la_ = _syn_lane(300, 1, DAY_MS)
    lb_ = _syn_lane(300, 2, DAY_MS)
    lc_ = _syn_lane(280, 3, DAY_MS)
    plan_ok = [(dict(name="A", perp="QQQUSDT", interval="1d"), la_, None, {}), (dict(name="B", perp="MUUSDT", interval="1d"), lb_, None, {})]
    plan_bad = plan_ok + [(dict(name="C", perp="INTCUSDT", interval="1d"), lc_, None, {})]
    ok_cal = assert_shared_calendar(plan_ok)
    try:
        assert_shared_calendar(plan_bad)
        raised = False
    except ValueError as e:
        raised = "差" in str(e)
    check("assert_shared_calendar:日曆相同通過、不同 → ValueError(fail-loud)", ok_cal and raised)
    vv = _syn_lane(600, 4, DAY_MS)
    vv["volume"] = np.r_[np.full(300, 100.0), np.full(300, 1000.0)]
    nv = normalize_volume(vv)
    check("normalize_volume:前 126 根 NaN(未就緒)、水準 10 倍的兩段各自 ≈ 1(平穩化)",
          nv["volume"].iloc[:126].isna().all() and abs(nv["volume"].iloc[250] - 1.0) < 1e-9 and abs(nv["volume"].iloc[590] - 1.0) < 1e-9
          and nv["volume"].iloc[300] > 5, (nv["volume"].iloc[250], nv["volume"].iloc[300], nv["volume"].iloc[590]))
    zv = _syn_lane(300, 5, DAY_MS)
    check("normalize_volume:全 0 成交量 → 原樣", normalize_volume(zv)["volume"].eq(0).all())
    check("pooled_family:有 lane 但零交易 → None(不得以 t=0 進 null)", pooled_family([(0, 9, {})]) is None)
    dpp = _syn_lane(1500, 41, DAY_MS, trend=0.001, vol=0.01)
    dpp["volume"] = 1000.0
    cl1 = PG.lane_cfg(make_lab_cfg(base, [qqq1]), "QQQUSDT", "1d", {})
    rng_ = np.random.default_rng(PG.task_seed(5, 0, "X", "1d"))
    pg_path, pg_perm = PG.make_placebo_path(dpp, 1, rng_, return_perm=True)
    my_path = path_from_perm(dpp, pg_perm)
    check("path_from_perm:同一 perm 與 placebo_gate.make_placebo_path 位元相同",
          all(np.array_equal(pg_path[c].values, my_path[c].values) for c in ("open", "high", "low", "close", "open_time", "volume")))
    keys = day_keys(5, 0)
    perm = segment_day_perm(dpp, cl1, keys)
    segs = lane_segments(len(dpp), cl1)
    ok_seg = perm[0] == 0 and len(set(perm.tolist())) == len(dpp)
    for a, b in segs:
        a = max(a, 1)
        ok_seg &= set(perm[a:b].tolist()) == set(range(a, b))
    check("segment_day_perm:第 0 根錨定、每個區段內是排列(漲幅留在各段)、訓練段 + 2 折 = 3 段", ok_seg and len(segs) == 3, segs)
    check("segment_day_perm:不是恆等排列", not np.array_equal(perm, np.arange(len(dpp))))
    dpp2 = dpp.copy()
    dpp2["close"] = dpp2["close"] * 1.5
    check("segment_day_perm:日曆相同的兩條 lane 得到相同日序(保留跨資產相關)", np.array_equal(perm, segment_day_perm(dpp2, cl1, keys)))
    check("segment_day_perm:不同 run 的鍵不同 → 排列不同", not np.array_equal(perm, segment_day_perm(dpp, cl1, day_keys(5, 1))))
    fake = path_from_perm(dpp, perm)
    lr0 = np.sort(np.diff(np.log(dpp["close"].values)))
    lr1 = np.sort(np.diff(np.log(fake["close"].values)))
    sp = int(len(dpp) * base["train_frac"])
    check("shared_segment 假路徑:報酬多重集合不變、訓練段終點價 = 真實(段內漲幅保留)",
          np.allclose(lr0, lr1) and abs(math.log(fake["close"].iloc[sp - 1]) - math.log(dpp["close"].iloc[sp - 1])) < 1e-6)
    fam_ = dict(strategy="a", interval="1d", t=2.0, total_R=5.0, frac_lanes_pos=1.0, total_R_after_funding=4.0)
    null_ = dict(p95_zmax=1.8, family_null={"a|1d": dict(mean=0.5, sd=0.5, n=30)})
    fams_ = {"vol_breakout|1d": dict(strategy="vol_breakout", interval="1d", t=2.5, t_excess=0.5),
             "donchian|1d": dict(strategy="donchian", interval="1d", t=2.9, t_excess=0.1),
             "vol_premium|1d": dict(strategy="vol_premium", interval="1d", t=2.5, t_excess=-0.2)}
    for f_ in fams_.values():
        f_.update(total_R=1.0, frac_lanes_pos=1.0, total_R_after_funding=1.0, n_trades=10)
    _rows, fj = judge([], fams_, dict(p95_zmax=1.0, family_null={k: dict(mean=0.0, sd=1.0, n=300, n_trades_mean=10.0) for k in fams_}), 20)
    check("pass_prereg:新策略 z 未高於對照組 → 不通過;超額 t ≤ 0 → 不通過;對照組本身只看主閘",
          fj["vol_breakout|1d"]["pass_prereg"] is False and fj["vol_breakout|1d"]["beats_control"] is False
          and fj["vol_premium|1d"]["pass_prereg"] is False and fj["donchian|1d"]["pass_prereg"] is True
          and fj["vol_breakout|1d"]["trade_ratio_vs_null"] == 1.0, {k: v.get("pass_prereg") for k, v in fj.items()})
    check("family_pass_std 決策表:z=3 > 1.8 通過;null 缺家族 → None;sd=0 → None;總 R ≤ 0 → False",
          family_pass_std(fam_, null_) is True and family_pass_std(dict(fam_, strategy="b"), null_) is None
          and family_pass_std(fam_, dict(null_, family_null={"a|1d": dict(mean=0.5, sd=0.0, n=30)})) is None
          and family_pass_std(dict(fam_, total_R=-1.0), null_) is False and family_pass_std(fam_, None) is None)

    df = _syn_lane(3000, 21, DAY_MS, trend=0.002, vol=0.012)
    dfp, _fl, _qa = PG._prepare(df, None, None, "YH_TEST", "1d", cl)
    ok_all, n_checked = True, 0
    for nm in ("tsmom", "donchian", "turn_of_month", "dip_long"):
        cfg_s = strategy_cfg(cl, strategies[nm])
        res = qr_engine.walkforward(dfp, nm, strategies[nm], cfg_s, None)
        tr, ok = oos_trades(dfp, strategies[nm], cfg_s, res)
        if res and res.get("validation_status") == "VALID":
            n_checked += 1
            ok_all &= ok and len(tr) == res["oos"]["n"] and abs(sum(t["net"] for t in tr) - res["oos"]["total"]) < 1e-9
            if nm == "turn_of_month":
                hold = max((t["exit_time"] - t["entry_time"]) / DAY_MS for t in tr)
                ok_all &= hold <= 7.01
    check("OOS 交易重建與走查逐筆一致(筆數、總報酬);turn_of_month 持有 ≤ 4 交易日", ok_all and n_checked >= 3, n_checked)
    res = qr_engine.walkforward(dfp, "tsmom", strategies["tsmom"], cl, None)
    tr, _ok = oos_trades(dfp, strategies["tsmom"], cl, res)
    t0_ = tr[0]
    check("R = 淨報酬 ÷ 停損距離", abs(t0_["R"] - t0_["net"] / t0_["stop_frac"]) < 1e-12 and t0_["stop_frac"] > 0)
    bad = dict(res, wf=dict(res["wf"], fold_params=[dict(fp, oos_n=(fp.get("oos_n") or 0) + 1) for fp in res["wf"]["fold_params"]]))
    check("失敗注入:走查紀錄被竄改 → 重建回報不一致", oos_trades(dfp, strategies["tsmom"], cl, bad)[1] is False)

    pf = pooled_family([(0, 9, {1: 2.0, 5: -1.0}), (0, 9, {1: 1.0})])
    port = np.array([0, 1.5, 0, 0, 0, -0.5, 0, 0, 0, 0.0])
    check("pooled_family:每日取平均再算 t(手算)", pf and abs(pf["t"] - t_of(port)) < 1e-12 and abs(pf["total_R"] - 2.0) < 1e-12
          and pf["n_days"] == 10, pf)
    pf2 = pooled_family([(0, 4, {1: 1.0}), (3, 9, {8: 1.0})])
    check("pooled_family:OOS 窗不同 → 只在各自窗內算分母", pf2["n_days"] == 10 and abs(pf2["mean_R_per_day"] - 0.2) < 1e-12, pf2)
    check("pooled_family:空 → None", pooled_family([]) is None)

    trs = apply_funding([dict(entry_time=0, exit_time=10 * DAY_MS, side=1, net=0.02, stop_frac=0.04, R=0.5),
                         dict(entry_time=0, exit_time=10 * DAY_MS, side=-1, net=0.02, stop_frac=0.04, R=0.5)], 0.0005)
    check("資金費:費率為正 → 做多付、做空收(10 天 × 0.05%)", abs(trs[0]["net_f"] - 0.015) < 1e-12 and abs(trs[1]["net_f"] - 0.025) < 1e-12
          and abs(trs[0]["R_f"] - 0.375) < 1e-12)
    check("資金費:無資料 → 不調整", apply_funding([dict(entry_time=0, exit_time=DAY_MS, side=1, net=0.01, stop_frac=0.02, R=0.5)], None)[0]["net_f"] == 0.01)

    n_ = 400
    c_ = 100.0 * np.cumprod(np.full(n_, 1.001))
    o_ = np.concatenate([[100.0], c_[:-1]])
    dfd = pd.DataFrame(dict(open_time=[i * DAY_MS for i in range(n_)], open=o_, close=c_))
    dr = lane_drift(dfd, dict(wf=dict(fold_bounds=[[240, n_]])))
    check("lane_drift:每根固定 +0.1% → mu_oos = mu_train = mu_oc = 0.001",
          abs(dr["mu_oos"] - 0.001) < 1e-9 and abs(dr["mu_train"] - 0.001) < 1e-9 and abs(dr["mu_oc_oos"] - 0.001) < 1e-9, dr)
    dfg = pd.DataFrame(dict(open_time=[i * DAY_MS for i in range(n_)], open=c_, close=c_))
    dg = lane_drift(dfg, dict(wf=dict(fold_bounds=[[240, n_]])))
    tg = apply_drift([dict(entry_time=250 * DAY_MS, exit_time=259 * DAY_MS + DAY_MS - 1, side=1, net=0.009, stop_frac=0.02, R=0.45)],
                     dfg, dg["mu_oos"], dg["mu_oc_oos"])
    check("apply_drift:漲幅全在隔夜 → 進場根賺不到,10 根的基準 = 9 根(超額 0)",
          abs(dg["mu_oc_oos"]) < 1e-12 and abs(tg[0]["net_x"]) < 1e-9, (dg, tg))
    tx = apply_drift([dict(entry_time=250 * DAY_MS, exit_time=259 * DAY_MS + DAY_MS - 1, side=1, net=0.010, stop_frac=0.02, R=0.5),
                      dict(entry_time=250 * DAY_MS, exit_time=259 * DAY_MS + DAY_MS - 1, side=-1, net=-0.010, stop_frac=0.02, R=-0.5)],
                     dfd, dr["mu_oos"], dr["mu_oc_oos"])
    check("apply_drift:持有 10 根、做多扣 1%、做空加 1%(多空對稱 → 兩筆超額都是 0)",
          tx[0]["bars"] == 10 and abs(tx[0]["net_x"]) < 1e-9 and abs(tx[1]["net_x"]) < 1e-9, tx)
    check("失敗注入:不扣漲幅的話同一筆做多看起來賺 1%(診斷存在的理由)", tx[0]["net"] > 0.009)

    check("null_p:經驗 p 值", abs(null_p(2.0, [1.0, 2.5, 0.5]) - 0.5) < 1e-12 and null_p(2.0, []) is None)
    fam = dict(t=3.0, total_R=10.0, frac_lanes_pos=0.6, total_R_after_funding=4.0)
    check("family_pass 決策表", family_pass(fam, 2.5) is True and family_pass(fam, 3.5) is False and family_pass(fam, None) is None
          and family_pass(dict(fam, frac_lanes_pos=0.4), 2.5) is False and family_pass(dict(fam, total_R=-1.0), None) is False)
    check("family_pass:扣資金費後總 R ≤ 0 → 不通過(預先登記 §6)", family_pass(dict(fam, total_R_after_funding=-0.1), 2.5) is False)
    ti = threshold_interval([2.0 + 0.05 * i for i in range(30)])
    check("threshold_interval:區間包住點估計、少於 5 個 → None",
          ti and ti[0] <= PG.percentile([2.0 + 0.05 * i for i in range(30)], 95) <= ti[1] and threshold_interval([1.0, 2.0]) is None, ti)

    tmp = tempfile.mkdtemp(prefix="strategy_lab_")
    try:
        iroot, yroot, cache, out = (os.path.join(tmp, x) for x in ("intraday", "yahoo", "perp", "out"))
        for d_ in (iroot, yroot, cache):
            os.makedirs(d_)
        _syn_lane(2600, 31, 14_400_000, trend=0.001, vol=0.005).to_csv(SI.intraday_path("HD_XAUUSD", "4h", iroot), index=False)
        _syn_lane(2600, 32, DAY_MS, trend=0.002, vol=0.012, t0="2005-01-03").to_csv(os.path.join(yroot, "QQQ_1d.csv"), index=False)
        h = _syn_lane(24 * 200, 33, 3_600_000, vol=0.003, t0="2026-01-05")
        h.to_csv(os.path.join(cache, "kl_QQQUSDT_1h_720d.csv"), index=False)
        pd.DataFrame(dict(fundingTime=[_ms("2026-01-05") + i * 8 * 3_600_000 for i in range(300)],
                          fundingRate=[0.0001] * 300)).to_csv(os.path.join(cache, "fund_QQQUSDT_720d.csv"), index=False)
        lanes = [dict(name="HD_XAUUSD", perp="XAUUSDT", interval="4h", src="intraday"),
                 dict(name="YH_QQQ", perp="QQQUSDT", interval="1d", src="yahoo", ticker="QQQ")]
        strat = {k: strategies[k] for k in ("donchian", "tsmom", "dip_long", "turn_of_month")}
        logs = []
        res = run(lanes=lanes, workers=1, placebo_runs=2, seed=7, out_dir=out, intraday_root=iroot, yahoo_root=yroot,
                  perp_cache=cache, strategies=strat, log=logs.append)
        rows = res["rows"]
        got = sorted((r["symbol"], r["strategy"]) for r in rows)
        check("端到端:黃金 4h 跑 2 把、QQQ 1d 跑 4 把",
              got == sorted([("HD_XAUUSD", "donchian"), ("HD_XAUUSD", "tsmom"), ("YH_QQQ", "donchian"), ("YH_QQQ", "tsmom"),
                             ("YH_QQQ", "dip_long"), ("YH_QQQ", "turn_of_month")]), got)
        check("端到端:每列帶 cohort / perp / asset_class / 假設;黃金為 metal",
              all(r.get("cohort") and r.get("perp") and r.get("hypothesis") for r in rows)
              and {r["asset_class"] for r in rows if r["symbol"] == "HD_XAUUSD"} == {"metal"})
        check("端到端:重建全部一致", all(r.get("recon_ok") for r in rows))
        check("端到端:QQQ 有資金費(0.03%/日)、黃金無快取 → None",
              all(abs(r["fund_daily"] - 0.0003) < 1e-9 for r in rows if r["symbol"] == "YH_QQQ")
              and all(r["fund_daily"] is None for r in rows if r["symbol"] == "HD_XAUUSD"))
        check("端到端:QQQ 有永續對照(含資金費)、黃金無永續快取 → None",
              all((r.get("perp_check") or {}).get("funding_included") for r in rows if r["symbol"] == "YH_QQQ" and r["validation_status"] == "VALID")
              and all(r.get("perp_check") is None for r in rows if r["symbol"] == "HD_XAUUSD"))
        check("端到端:placebo 2 次(shared_segment)、三種門檻都有值、家族已判定(原始閘 + 主閘)",
              res["null"]["n_runs"] == 2 and res["null"]["null_mode"] == "shared_segment"
              and res["null"]["p95_lane_max_t"] is not None and res["null"]["p95_family_max_t"] is not None
              and res["null"]["p95_zmax"] is not None
              and all(f.get("pass") in (True, False) and f.get("pass_std") in (True, False) for f in res["families"].values()))
        check("端到端:每筆交易帶超額欄、家族帶扣漲幅後的 t",
              all("net_x" in t for r in rows for t in (r.get("trades") or []))
              and all("t_excess" in f for f in res["families"].values()) and "扣漲幅後" in res["report"])
        check("端到端:家族鍵 = 策略|週期", set(res["families"]) <= {"donchian|4h", "tsmom|4h", "donchian|1d", "tsmom|1d", "dip_long|1d", "turn_of_month|1d"}
              and len(res["families"]) >= 4, list(res["families"]))
        check("端到端:輸出 6 檔齊、無 .tmp",
              all(os.path.exists(os.path.join(out, f)) for f in ("results.json", "results.csv", "trades.csv", "families.json", "placebo_null.json", "report.md"))
              and not [x for x in os.listdir(out) if ".tmp." in x])
        r2 = run(lanes=lanes, out_dir=out, intraday_root=iroot, yahoo_root=yroot, perp_cache=cache, strategies=strat,
                 report_only=True, log=logs.append)
        check("--report-only:同列數、沿用 null、家族 t 相同",
              len(r2["rows"]) == len(rows) and r2["null"] is not None
              and all(abs(r2["families"][k]["t"] - res["families"][k]["t"]) < 1e-9 for k in res["families"]))
        r3 = run(lanes=lanes[:1], out_dir=out, intraday_root=iroot, yahoo_root=yroot, perp_cache=cache, strategies=strat,
                 report_only=True, log=logs.append)
        check("null 的 lane 集合不同 → 不沿用並說明", r3["null"] is None and "不同" in (r3["null_reason"] or ""))
        strat2 = dict(strat, tsmom=dict(strat["tsmom"], grid=dict(strat["tsmom"]["grid"], look=[20, 60])))
        r4 = run(lanes=lanes, out_dir=out, intraday_root=iroot, yahoo_root=yroot, perp_cache=cache, strategies=strat2,
                 report_only=True, log=logs.append)
        check("null 指紋:策略格點改了 → 不沿用舊 null", r4["null"] is None and "格點" in (r4["null_reason"] or ""), r4["null_reason"])
        check("家族帶整體 p 值、報告含方法說明段", all("fw_p" in f for f in res["families"].values())
              and ("已知的方法限制" in res["report"] or "本輪方法(shared_segment)" in res["report"]))
        rows_bad = json.load(open(os.path.join(out, "results.json"), encoding="utf-8"))
        rows_bad.append(dict(symbol="YH_QQQ", interval="1d", perp="QQQUSDT", strategy="x", validation_status="ERROR", err="boom"))
        with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as fh:
            json.dump(rows_bad, fh)
        r5 = run(lanes=lanes, out_dir=out, intraday_root=iroot, yahoo_root=yroot, perp_cache=cache, strategies=strat,
                 report_only=True, log=logs.append)
        check("--report-only 遇到 ERROR 列(無 win)不崩", r5 is not None and len(r5["rows"]) == len(rows) + 1)
        yq = pd.read_csv(os.path.join(yroot, "QQQ_1d.csv"))
        yq["volume"] = np.random.default_rng(3).lognormal(15, 0.5, len(yq))
        yq.to_csv(os.path.join(yroot, "QQQ_1d.csv"), index=False)
        out2 = os.path.join(tmp, "out_vol")
        r6 = run(lanes=[lanes[1]], workers=1, placebo_runs=2, seed=9, out_dir=out2, intraday_root=iroot, yahoo_root=yroot,
                 perp_cache=cache, registry="vol", null_mode="shared_segment", log=logs.append)
        got6 = sorted(r["strategy"] for r in r6["rows"])
        check("registry vol 端到端:5 把策略都跑、cohort 帶 control", got6 == ["climax_novol", "donchian", "vol_breakout", "vol_climax", "vol_premium"]
              and {r["cohort"] for r in r6["rows"]} <= {"new", "control"}, got6)
        check("registry vol 端到端:家族帶對照組比較、交易數比、pass_prereg;報告有新 vs 對照表",
              r6["families"]["vol_breakout|1d"].get("control") == "donchian|1d" and "beats_control" in r6["families"]["vol_breakout|1d"]
              and all("pass_prereg" in f for f in r6["families"].values()) and "新策略 vs 對照組" in r6["report"]
              and r6["null"].get("n_runs_missing_family") is not None)
        check("registry vol:legacy null 與 shared_segment null 指紋不同 → 不互用",
              run(lanes=[lanes[1]], out_dir=out2, intraday_root=iroot, yahoo_root=yroot, perp_cache=cache, registry="vol",
                  null_mode="legacy", report_only=True, log=logs.append)["null"] is None)
        pb = perp_bars("QQQUSDT", "1d", cache)
        check("永續轉 K:剔除週末、UTC 對齊", pb is not None and ((pb["open_time"].values // DAY_MS + 3) % 7 < 5).all()
              and (pb["open_time"] % DAY_MS == 0).all())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    n_ok = sum(1 for _, ok in results if ok)
    print("\nstrategy_lab: %d/%d 通過" % (n_ok, len(results)))
    return 0 if n_ok == len(results) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="日線級新策略實驗室(4h / 1d 現貨長歷史;report-only)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--placebo-runs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--lane-set", choices=sorted(LANE_SETS), default="daily_v2")
    ap.add_argument("--registry", choices=["v2", "vol"], default="v2")
    ap.add_argument("--null-mode", choices=list(NULL_MODES), default=DEFAULT_NULL_MODE)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    res = run(lanes=LANE_SETS[a.lane_set], workers=a.workers, placebo_runs=a.placebo_runs, seed=a.seed, out_dir=a.out_dir,
              report_only=a.report_only, registry=a.registry, null_mode=a.null_mode)
    if res is None:
        return 1
    print("")
    print(res["report"])
    print("[寫出] %s" % a.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
