#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import inspect
import json
import math
import os
import time
import zlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import qr_data
import qr_engine
import qr_strategies
import qr_dataqa

SCHEMA = 1
FINGERPRINT_KEYS = ("wf_mode", "wf_folds", "train_frac", "min_trades_train", "min_trades_oos",
                    "optimize_exit", "taker_fee", "slippage", "max_hold_bars", "conservative_select", "lcb_z")
PERCENTILE_METHOD = "linear"
OFFICIAL_MIN_RUNS = 10
DEFAULT_BLOCK_HOURS = 24.0
OFFICIAL_BASENAME = "placebo_null.json"
_INTERVAL_MS = getattr(qr_data, "INTERVAL_MS", None) or {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
    "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000}
_PRICE_COLS = ("open", "high", "low", "close")


def block_bars_for(interval, block_hours):
    step = _INTERVAL_MS.get(interval)
    if not step:
        raise ValueError(f"未知的 K 線週期 {interval!r}(INTERVAL_MS 無此鍵)")
    return max(1, int(round(float(block_hours) * 3_600_000 / step)))


def block_permutation(n, block_bars, rng):
    n = int(n); block_bars = max(1, int(block_bars))
    if n <= 1:
        return np.arange(n)
    m = n - 1
    n_blocks = int(math.ceil(m / block_bars))
    order = rng.permutation(n_blocks)
    parts = [np.arange(b * block_bars, min((b + 1) * block_bars, m)) for b in order]
    return np.concatenate([np.array([0]), np.concatenate(parts) + 1]).astype(np.int64)


def make_placebo_path(df, block_bars, rng, return_perm=False):
    n = len(df)
    for col in _PRICE_COLS:
        if col not in df.columns:
            raise ValueError(f"df 缺 {col!r} 欄")
    o = np.asarray(df["open"].values, dtype=float)
    h = np.asarray(df["high"].values, dtype=float)
    l = np.asarray(df["low"].values, dtype=float)
    c = np.asarray(df["close"].values, dtype=float)
    if n == 0:
        out = df.copy().reset_index(drop=True)
        return (out, np.arange(0)) if return_perm else out
    for name, arr in (("open", o), ("high", h), ("low", l), ("close", c)):
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
            raise ValueError(f"{name} 含非有限或 <=0 的值,無法建假路徑")
    perm = block_permutation(n, block_bars, rng)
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
    out["open"] = o_new; out["high"] = h_new; out["low"] = l_new; out["close"] = c_new
    return (out, perm) if return_perm else out


def check_placebo_properties(orig, fake, block_bars, perm=None, atol=1e-9):
    n = len(orig)
    assert len(fake) == n, f"長度改變 {len(fake)} != {n}"
    for col in ("open_time", "close_time"):
        if col in orig.columns:
            assert col in fake.columns and np.array_equal(np.asarray(orig[col].values), np.asarray(fake[col].values)), \
                f"{col} 時間軸被改動"
    co = np.asarray(orig["close"].values, float); cf = np.asarray(fake["close"].values, float)
    oo = np.asarray(orig["open"].values, float); of = np.asarray(fake["open"].values, float)
    ho = np.asarray(orig["high"].values, float); hf = np.asarray(fake["high"].values, float)
    lo = np.asarray(orig["low"].values, float); lf = np.asarray(fake["low"].values, float)
    assert np.all(np.isfinite(cf)) and np.all(cf > 0) and np.all(of > 0) and np.all(hf > 0) and np.all(lf > 0), "價格非有限或 <=0"
    assert np.all(hf >= np.maximum(of, cf)), "high < max(open, close)"
    assert np.all(lf <= np.minimum(of, cf)), "low > min(open, close)"
    ro = np.sort(np.diff(np.log(co))); rf = np.sort(np.diff(np.log(cf)))
    assert np.allclose(ro, rf, rtol=0, atol=atol), f"對數報酬多重集合不相等(max diff {np.max(np.abs(ro - rf)) if len(ro) else 0:.3e})"
    assert n == 0 or cf[0] == co[0], "錨定 bar(第 0 根)收盤被改動"
    if "volume" in orig.columns and "volume" in fake.columns:
        vo = np.sort(np.asarray(orig["volume"].values, float)); vf = np.sort(np.asarray(fake["volume"].values, float))
        assert np.allclose(vo, vf, rtol=0, atol=0), "volume 多重集合不相等"
    stats = dict(n=n, n_returns=len(ro))
    if perm is not None:
        perm = np.asarray(perm)
        assert len(perm) == n and np.array_equal(np.sort(perm), np.arange(n)), "perm 不是 0..n-1 的排列"
        assert n == 0 or perm[0] == 0, "perm[0] != 0(錨定 bar 被移動)"
        B = max(1, int(block_bars))
        breaks = 0
        if n > 1:
            assert (int(perm[1]) - 1) % B == 0, f"perm[1]={perm[1]} 不是區塊起點(第一個區塊被截斷)"
        for t in range(2, n):
            i = int(perm[t])
            if (i - 1) % B != 0:
                assert perm[t - 1] == i - 1, f"區塊內順序被破壞 @t={t}: perm[t-1]={perm[t-1]} perm[t]={i}"
            else:
                breaks += int(perm[t - 1] != i - 1)
        assert np.allclose(of / cf, oo[perm] / co[perm], rtol=1e-9, atol=0), "open/close 比率未逐 bar 保留"
        assert np.allclose(hf / cf, ho[perm] / co[perm], rtol=1e-9, atol=0), "high/close 比率未逐 bar 保留"
        assert np.allclose(lf / cf, lo[perm] / co[perm], rtol=1e-9, atol=0), "low/close 比率未逐 bar 保留"
        stats.update(block_bars=B, n_block_breaks=breaks)
    return stats


def cfg_fingerprint(cfg):
    return {k: _json_default_scalar(cfg.get(k)) for k in FINGERPRINT_KEYS}


def _json_default_scalar(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def percentile(vals, q):
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    return float(np.percentile(np.asarray(vals, float), q, method=PERCENTILE_METHOD))


def summarize_null(max_t_per_run, per_lane_vals, strategy_vals=None):
    valid = [v for v in max_t_per_run if v is not None]
    out = dict(p95_max_t=percentile(valid, 95), p99_max_t=percentile(valid, 99), n_runs_valid=len(valid),
               per_lane={k: dict(t95=percentile(v, 95), n=len(v)) for k, v in sorted(per_lane_vals.items()) if len(v)},
               strategy_t95={})
    if strategy_vals:
        out["strategy_t95"] = {k: dict(t95=percentile(v, 95), n=len(v)) for k, v in sorted(strategy_vals.items()) if len(v)}
    return out


def gate_pass(tstat, p95_max_t):
    if p95_max_t is None or tstat is None:
        return None
    try:
        return bool(float(tstat) > float(p95_max_t))
    except (TypeError, ValueError):
        return None


def build_null_json(symbols, intervals, cfg, n_runs, seed, block_bars, result, extra=None):
    summ = summarize_null(result["max_t_per_run"], result["per_lane_vals"], result.get("strategy_vals"))
    obj = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "universe": {"symbols": [str(s) for s in symbols], "intervals": [str(i) for i in intervals]},
        "cfg_fingerprint": cfg_fingerprint(cfg),
        "n_runs": int(n_runs),
        "seed": int(seed),
        "block_bars": {str(k): int(v) for k, v in block_bars.items()},
        "max_t_per_run": [None if v is None else float(v) for v in result["max_t_per_run"]],
        "p95_max_t": summ["p95_max_t"],
        "p99_max_t": summ["p99_max_t"],
        "per_lane": summ["per_lane"],
        "use_funding": bool(cfg.get("use_funding", True)),
        "percentile_method": PERCENTILE_METHOD,
        "n_runs_valid": summ["n_runs_valid"],
        "null_row_filter": f"validation_status == VALID and oos.n >= min_trades_oos({result.get('min_trades_oos')})",
        "n_valid_per_run": result.get("n_valid_per_run"),
        "n_eligible_per_run": result.get("n_eligible_per_run"),
        "n_lanes_per_run": result.get("n_lanes_per_run"),
        "not_applicable": result.get("not_applicable", []),
        "lanes_skipped": result.get("lanes_skipped", []),
        "lane_warnings": result.get("lane_warnings", []),
        "strategy_t95": summ["strategy_t95"],
        "lane_errors": result.get("errors", []),
        "elapsed_sec": result.get("elapsed_sec"),
        "notes": [
            "成本模型與真資料 run 同款:use_funding 鏡射 cfg(fund_lookup 走時間軸;假路徑時間軸保留,查表完全可用);"
            "資金費會改變訓練段選參,不能只當『少扣一項成本』。",
            "universe 資格(universe_gate)只以真資料判定一次(lane_admission);假路徑的成交額系統性偏低,不得用它閘 → "
            "lane 集合與 seed 無關(lanes_skipped 記被剔除者)。",
            "區塊打亂保留區塊內依賴:edge 若完全落在 < block_hours 視窗內,假路徑也保有它 → null 偏高、閘偏保守。",
            "max_t_per_run 的 null = 該次 placebo 全 universe×全策略無合格列(VALID 且 oos.n >= min_trades_oos)。",
            "null 不收 oos.n < min_trades_oos 的列:真資料 run 中它們是 INSUFFICIENT_OOS_TRADES 硬拒絕、永不成候選;小 n 的 t 肥尾會灌高 p95。",
            "comparable_to_run_live=False 的 JSON 是探索用,不得放在 research_out/placebo_null.json(main 預設擋;--force 才覆寫)。",
        ],
    }
    if extra:
        obj.update(extra)
    return obj


PROVENANCE_KEYS = ("strategies", "universe_gate", "all_strategies", "max_hold_bars_by_interval_used",
                   "use_funding", "comparable_to_run_live", "non_comparable_reasons", "run_flags")


def _validate_provenance(obj, p, strict):
    for k in PROVENANCE_KEYS:
        if k not in obj:
            if strict:
                p.append(f"provenance 缺鍵 {k}")
            continue
        v = obj[k]
        if k == "strategies" and not (isinstance(v, list) and v and all(isinstance(x, str) for x in v)):
            p.append("strategies 非非空 list[str]")
        elif k in ("universe_gate", "all_strategies", "use_funding", "comparable_to_run_live") and not isinstance(v, bool):
            p.append(f"{k} 非 bool")
        elif k == "max_hold_bars_by_interval_used" and not (
                isinstance(v, dict) and v and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in v.values())):
            p.append("max_hold_bars_by_interval_used 非 {interval: int>=1}")
        elif k == "non_comparable_reasons" and not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
            p.append("non_comparable_reasons 非 list[str]")
        elif k == "run_flags" and not isinstance(v, dict):
            p.append("run_flags 非 dict")
    if "max_hold_bars_by_interval_used" in obj and isinstance(obj.get("universe"), dict) \
            and isinstance(obj["max_hold_bars_by_interval_used"], dict):
        for itv in (obj["universe"].get("intervals") or []):
            if isinstance(itv, str) and itv not in obj["max_hold_bars_by_interval_used"]:
                p.append(f"max_hold_bars_by_interval_used 缺 {itv}(E 逐週期比對會拒收)")
    if "comparable_to_run_live" in obj and "non_comparable_reasons" in obj \
            and isinstance(obj["comparable_to_run_live"], bool) and isinstance(obj["non_comparable_reasons"], list):
        if obj["comparable_to_run_live"] != (len(obj["non_comparable_reasons"]) == 0):
            p.append("comparable_to_run_live 與 non_comparable_reasons 矛盾")


def validate_null_json(obj, strict=False):
    p = []
    if not isinstance(obj, dict):
        return ["not a dict"]
    if obj.get("schema") != SCHEMA:
        p.append(f"schema != {SCHEMA}")
    if not isinstance(obj.get("generated_utc"), str):
        p.append("generated_utc 非字串")
    u = obj.get("universe")
    if not isinstance(u, dict):
        p.append("universe 缺/非 dict")
    else:
        for k in ("symbols", "intervals"):
            if not isinstance(u.get(k), list) or not all(isinstance(x, str) for x in u.get(k, [])):
                p.append(f"universe.{k} 非 list[str]")
    fp = obj.get("cfg_fingerprint")
    if not isinstance(fp, dict):
        p.append("cfg_fingerprint 缺/非 dict")
    else:
        for k in FINGERPRINT_KEYS:
            if k not in fp:
                p.append(f"cfg_fingerprint 缺鍵 {k}")
    for k in ("n_runs", "seed"):
        if not isinstance(obj.get(k), int) or isinstance(obj.get(k), bool):
            p.append(f"{k} 非 int")
    bb = obj.get("block_bars")
    if not isinstance(bb, dict) or not all(isinstance(v, int) and v >= 1 for v in bb.values()):
        p.append("block_bars 非 {interval: int>=1}")
    mt = obj.get("max_t_per_run")
    if not isinstance(mt, list):
        p.append("max_t_per_run 非 list")
    else:
        if isinstance(obj.get("n_runs"), int) and len(mt) != obj["n_runs"]:
            p.append("len(max_t_per_run) != n_runs")
        if not all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)) for v in mt):
            p.append("max_t_per_run 元素非 float|None")
    for k in ("p95_max_t", "p99_max_t"):
        v = obj.get(k, "MISSING")
        if v == "MISSING":
            p.append(f"{k} 缺鍵")
        elif v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
            p.append(f"{k} 非 float|None")
    pl = obj.get("per_lane")
    if not isinstance(pl, dict):
        p.append("per_lane 非 dict")
    else:
        for k, v in pl.items():
            if not isinstance(k, str) or k.count("|") != 2:
                p.append(f"per_lane 鍵格式錯 {k!r}(需 SYMBOL|interval|strategy)")
                break
            if (not isinstance(v, dict) or not isinstance(v.get("n"), int)
                    or not isinstance(v.get("t95"), (int, float)) or isinstance(v.get("t95"), bool)):
                p.append(f"per_lane[{k!r}] 需 {{t95: float, n: int}}")
                break
    _validate_provenance(obj, p, strict)
    return p


def _atomic_write_json(path, obj):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(obj, indent=1, ensure_ascii=False, default=_json_default))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def load_kline_cache(cache_dir, symbol, interval):
    path = qr_dataqa.find_kline_cache(cache_dir, symbol, interval)
    if not path:
        return None, None
    df = pd.read_csv(path)
    need = ["open_time", "open", "high", "low", "close", "volume", "close_time"]
    if not all(c in df.columns for c in need):
        return None, path
    df = df[need].copy()
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df["close_time"] = pd.to_numeric(df["close_time"], errors="coerce")
    if df["open_time"].isna().any() or df["close_time"].isna().any():
        return None, path
    df["open_time"] = df["open_time"].astype("int64"); df["close_time"] = df["close_time"].astype("int64")
    return df.reset_index(drop=True), path


def load_funding_cache(cache_dir, symbol):
    path = qr_dataqa.find_funding_cache(cache_dir, symbol)
    if not path:
        return None, None
    try:
        fd = pd.read_csv(path)
        qa = qr_dataqa.check_funding(fd)
        if qa.get("severity") == "FAIL":
            return None, None
        ft = pd.to_numeric(fd["fundingTime"], errors="coerce").astype("int64").values
        fr = pd.to_numeric(fd["fundingRate"], errors="coerce").astype(float).values
        return ft, fr
    except Exception:
        return None, None


def prepare_mode():
    fn = getattr(qr_engine, "prepare_lane_df", None)
    if not callable(fn):
        return "fallback", "qr_engine 無 prepare_lane_df(舊引擎)"
    try:
        n_params = len(inspect.signature(fn).parameters)
    except (TypeError, ValueError) as e:
        return "fallback", f"prepare_lane_df 簽章無法檢查({type(e).__name__})"
    if n_params != 7:
        return "fallback", f"prepare_lane_df 簽章參數數 {n_params} != 7(E 改了介面;本檔鏡射已過時)"
    return "engine", "qr_engine.prepare_lane_df(kl, ft, fr, oi, symbol, interval, cfg)"


def lane_admission(kl, symbol, interval, cfg):
    kqa = qr_dataqa.check_klines(kl, interval)
    if kqa.get("severity") == "FAIL":
        return dict(skip=True, code="DATA_DEGRADED", warn=False, universe=None,
                    msg=f"{symbol} {interval} K 線 QA={kqa.get('code')}:{kqa.get('detail', '')}")
    warn = (kqa.get("severity") == "WARN")
    ug = None
    fn = getattr(qr_engine, "universe_gate", None)
    if callable(fn):
        ug = fn(kl, symbol, interval, cfg)
        if ug.get("skip") and cfg.get("universe_gate", True):
            return dict(skip=True, code="UNIVERSE_GATE", warn=warn, universe=ug, msg=ug.get("msg"))
    return dict(skip=False, code=None, warn=warn, universe=ug, msg=None)


def _prepare(kl, ft, fr, symbol, interval, cfg):
    mode, _why = prepare_mode()
    if mode == "engine":
        df, fund_lookup, qa = qr_engine.prepare_lane_df(kl, ft, fr, None, symbol, interval, cfg)
        qa = dict(qa); qa["fallback"] = False
        return df, fund_lookup, qa
    use_funding = bool(cfg.get("use_funding", True))
    adm = lane_admission(kl, symbol, interval, cfg)
    if adm["skip"]:
        return None, None, dict(skip=True, warn=adm["warn"], code=adm["code"], universe=adm["universe"], msg=adm["msg"], fallback=True)
    if ft is not None and len(ft) > 0 and use_funding:
        fqa = qr_dataqa.check_funding(pd.DataFrame({"fundingTime": ft, "fundingRate": fr}))
        if fqa.get("severity") == "FAIL":
            return None, None, dict(skip=True, warn=adm["warn"], code="DATA_DEGRADED", universe=adm["universe"],
                                    msg=f"{symbol} funding QA={fqa.get('code')}", fallback=True)
    df = qr_data.attach_funding_oi(kl, ft, fr, None)
    fund_lookup = qr_engine.make_fund_lookup(ft, fr) if use_funding else None
    return df, fund_lookup, dict(skip=False, warn=adm["warn"], code=None, universe=adm["universe"], msg=None, fallback=True)


def task_seed(seed, run_idx, symbol, interval):
    return [int(seed), int(run_idx), int(zlib.crc32(str(symbol).encode())), int(zlib.crc32(str(interval).encode()))]


def _lane_task(args):
    (run_idx, symbol, interval, kl, ft, fr, cfg, strategies, block_bars, seed, placebo) = args
    out = dict(run=run_idx, symbol=symbol, interval=interval, error=None, qa_warn=False, prepare_fallback=False,
               fund_cost=False, rows=[])
    try:
        if placebo:
            adm = lane_admission(kl, symbol, interval, cfg)
            if adm["skip"]:
                out["error"] = f"QA skip[{adm['code']}]: {adm['msg']}"
                return out
            rng = np.random.default_rng(task_seed(seed, run_idx, symbol, interval))
            df_in = make_placebo_path(kl, block_bars, rng)
            cfg_prep = dict(cfg, universe_gate=False)
        else:
            df_in, cfg_prep = kl, cfg
        df, fund_lookup, qa = _prepare(df_in, ft, fr, symbol, interval, cfg_prep)
        if qa.get("skip"):
            out["error"] = f"QA skip[{qa.get('code')}]: {qa.get('msg')}"
            return out
        out["qa_warn"] = bool(qa.get("warn"))
        out["prepare_fallback"] = bool(qa.get("fallback"))
        out["fund_cost"] = fund_lookup is not None
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    for name, spec in strategies.items():
        row = dict(strategy=name, status=None, tstat=None, n=None, err=None)
        try:
            res = qr_engine.walkforward(df, name, spec, cfg, fund_lookup)
            if res is None:
                row["status"] = "NONE"
            else:
                row["status"] = res.get("validation_status")
                oos = res.get("oos") or {}
                t = oos.get("tstat")
                row["tstat"] = (float(t) if t is not None and math.isfinite(float(t)) else None)
                row["n"] = oos.get("n")
        except Exception as e:
            row["status"] = "ERROR"; row["err"] = f"{type(e).__name__}: {e}"
        out["rows"].append(row)
    return out


def build_lanes(cache_dir, symbols, intervals, funding_signals=True, log=print):
    lanes, missing = [], []
    fund_cache = {}
    for s in symbols:
        if funding_signals:
            fund_cache[s] = load_funding_cache(cache_dir, s)
        else:
            fund_cache[s] = (None, None)
        for itv in intervals:
            kl, path = load_kline_cache(cache_dir, s, itv)
            if kl is None:
                missing.append(f"{s}|{itv}: {'欄位/型別壞 ' + os.path.basename(path) if path else '快取缺檔'}")
                continue
            ft, fr = fund_cache[s]
            lanes.append(dict(symbol=s, interval=itv, kl=kl, ft=ft, fr=fr, path=path))
    for m in missing:
        log(f"  [缺] {m}")
    return lanes, missing


def _slippage_table(cfg):
    fn = getattr(qr_engine, "_load_slippage_table", None)
    if not callable(fn):
        return {}
    try:
        tab = fn(cfg)
        return tab if isinstance(tab, dict) else {}
    except Exception:
        return {}


def row_eligible(row, min_oos):
    if row.get("status") != "VALID" or row.get("tstat") is None:
        return False
    n = row.get("n")
    return (n is None) or (int(n) >= int(min_oos))


def resolve_max_hold(cfg, interval):
    tab = cfg.get("max_hold_bars_by_interval")
    if isinstance(tab, dict) and interval in tab and tab[interval] is not None:
        return int(tab[interval])
    return cfg["max_hold_bars"]


def lane_cfg(cfg, symbol, interval, slip_table=None):
    fn = getattr(qr_engine, "lane_cfg", None)
    if callable(fn):
        return fn(cfg, symbol, interval, slip_table)
    out = cfg
    if slip_table and symbol in slip_table:
        out = dict(out, slippage=slip_table[symbol])
    mh = resolve_max_hold(out, interval)
    if mh != out["max_hold_bars"]:
        out = dict(out, max_hold_bars=mh)
    return out


def strategies_for(strategies, symbol, cfg):
    fn = getattr(qr_engine, "eligible_strategies", None)
    if callable(fn):
        return fn(cfg, symbol, strategies)[0]
    if cfg.get("all_strategies", False):
        return dict(strategies)
    fn = getattr(qr_strategies, "applicable", None)
    if not callable(fn):
        return dict(strategies)
    out = {}
    for n, s in strategies.items():
        try:
            ok = fn(n, symbol, s)
        except TypeError:
            ok = fn(n, symbol)
        if ok:
            out[n] = s
    return out


def aggregate_runs(per_run, n_runs, min_oos):
    max_t_per_run, n_valid_per_run, n_eligible_per_run = [], [], []
    per_lane_vals, strategy_vals, errors, warnings, rows = {}, {}, [], [], []
    warn_seen = {}
    for r in range(int(n_runs)):
        ts, n_valid = [], 0
        for rec in sorted(per_run.get(r, []), key=lambda x: (x["symbol"], x["interval"])):
            lane = f"{rec['symbol']}|{rec['interval']}"
            if rec.get("error"):
                errors.append(f"run{r} {lane}: {rec['error']}")
            if rec.get("prepare_fallback"):
                warn_seen[(lane, "prepare 走 fallback 路徑(qr_engine.prepare_lane_df 簽章不合)")] = \
                    warn_seen.get((lane, "prepare 走 fallback 路徑(qr_engine.prepare_lane_df 簽章不合)"), 0) + 1
            if rec.get("qa_warn"):
                warn_seen[(lane, "K 線 QA WARN(照跑)")] = warn_seen.get((lane, "K 線 QA WARN(照跑)"), 0) + 1
            for row in rec.get("rows", []):
                rows.append(dict(run=r, symbol=rec["symbol"], interval=rec["interval"], **row))
                if row.get("err"):
                    errors.append(f"run{r} {lane}|{row['strategy']}: {row['err']}")
                n_valid += int(row.get("status") == "VALID")
                if row_eligible(row, min_oos):
                    ts.append(row["tstat"])
                    per_lane_vals.setdefault(f"{lane}|{row['strategy']}", []).append(row["tstat"])
                    strategy_vals.setdefault(row["strategy"], []).append(row["tstat"])
        max_t_per_run.append(max(ts) if ts else None)
        n_valid_per_run.append(n_valid)
        n_eligible_per_run.append(len(ts))
    warnings = [f"{lane}: {kind}(×{cnt} run)" for (lane, kind), cnt in sorted(warn_seen.items())]
    return dict(max_t_per_run=max_t_per_run, n_valid_per_run=n_valid_per_run, n_eligible_per_run=n_eligible_per_run,
                per_lane_vals=per_lane_vals, strategy_vals=strategy_vals, rows=rows, errors=errors, warnings=warnings)


def run_placebo(lanes, cfg, strategies, n_runs, seed, block_bars, workers=1, placebo=True,
                slip_table=None, log=print):
    slip_table = slip_table or {}
    n_runs = int(n_runs)
    min_oos = int(cfg.get("min_trades_oos", 0) or 0)
    plan, not_applicable, lanes_skipped, pre_errors = [], [], [], []
    for ln in lanes:
        lane = f"{ln['symbol']}|{ln['interval']}"
        try:
            adm = lane_admission(ln["kl"], ln["symbol"], ln["interval"], cfg)
        except Exception as e:
            adm = dict(skip=True, code="ADMISSION_ERROR", msg=f"{type(e).__name__}: {e}")
        if adm["skip"]:
            log(f"  [{adm['code']}] {lane}: {adm['msg']} → 不進 null")
            lanes_skipped.append(dict(lane=lane, code=adm["code"], msg=adm["msg"]))
            pre_errors.append(f"{lane}: QA skip[{adm['code']}]: {adm['msg']}")
            continue
        strats = strategies_for(strategies, ln["symbol"], cfg)
        for n in strategies:
            if n not in strats:
                not_applicable.append(f"{lane}|{n}")
        if not strats:
            log(f"  [略] {lane}: 無適用策略(C3 asset_classes)")
            continue
        plan.append((ln, lane_cfg(cfg, ln["symbol"], ln["interval"], slip_table), strats))
    tasks = []
    for r in range(n_runs):
        for ln, cfg_sym, strats in plan:
            bb = block_bars[ln["interval"]] if isinstance(block_bars, dict) else int(block_bars)
            tasks.append((r, ln["symbol"], ln["interval"], ln["kl"], ln["ft"], ln["fr"], cfg_sym,
                          strats, bb, seed, placebo))
    n_per_run = len(plan)
    t0 = time.time()
    per_run = {r: [] for r in range(n_runs)}
    done_runs = 0
    results = []

    def _on_run_complete(r):
        nonlocal done_runs
        done_runs += 1
        recs = per_run[r]
        ts = [row["tstat"] for rec in recs for row in rec["rows"] if row_eligible(row, min_oos)]
        n_valid = sum(1 for rec in recs for row in rec["rows"] if row["status"] == "VALID")
        n_err = sum(1 for rec in recs if rec["error"])
        mx = max(ts) if ts else None
        el = time.time() - t0
        eta = (el / done_runs) * (n_runs - done_runs)
        log(f"  run {r + 1:>3}/{n_runs}: max_t={'null' if mx is None else f'{mx:+.2f}'}  eligible={len(ts)}(VALID={n_valid})  "
            f"lanes={len(recs) - n_err}/{len(recs)}  elapsed={el:6.0f}s  eta≈{eta:5.0f}s")

    if n_per_run == 0:
        log("  [警告] 沒有任何 lane 可跑(全部被閘掉/無適用策略)")
    elif workers and int(workers) > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            futs = [ex.submit(_lane_task, t) for t in tasks]
            for fu in as_completed(futs):
                rec = fu.result()
                results.append(rec); per_run[rec["run"]].append(rec)
                if len(per_run[rec["run"]]) == n_per_run:
                    _on_run_complete(rec["run"])
    else:
        for t in tasks:
            rec = _lane_task(t)
            results.append(rec); per_run[rec["run"]].append(rec)
            if len(per_run[rec["run"]]) == n_per_run:
                _on_run_complete(rec["run"])
    elapsed = time.time() - t0

    agg = aggregate_runs(per_run, n_runs, min_oos)
    return dict(max_t_per_run=agg["max_t_per_run"], n_valid_per_run=agg["n_valid_per_run"],
                n_eligible_per_run=agg["n_eligible_per_run"], min_trades_oos=min_oos, per_lane_vals=agg["per_lane_vals"],
                not_applicable=not_applicable, lanes_skipped=lanes_skipped, n_lanes_per_run=n_per_run,
                strategy_vals=agg["strategy_vals"], rows=agg["rows"], errors=pre_errors + agg["errors"],
                lane_warnings=agg["warnings"], elapsed_sec=round(elapsed, 1))


def make_cfg(base=None, symbols=None, intervals=None, use_funding=None):
    cfg = dict(base if base is not None else qr_data.CONFIG)
    if "use_funding" not in cfg:
        cfg["use_funding"] = True
    if use_funding is not None:
        cfg["use_funding"] = bool(use_funding)
    if symbols is not None:
        cfg["symbols"] = list(symbols)
    if intervals is not None:
        cfg["intervals"] = list(intervals)
    return cfg


def _print_summary(obj, strategies):
    print("-" * 72)
    print(f"  n_runs={obj['n_runs']}(有效 {obj.get('n_runs_valid')})  seed={obj['seed']}  block_bars={obj['block_bars']}  "
          f"lanes/run={obj.get('n_lanes_per_run')}  use_funding={obj.get('use_funding')}")
    p95, p99 = obj["p95_max_t"], obj["p99_max_t"]
    print(f"  p95_max_t = {'None' if p95 is None else f'{p95:+.3f}'}   p99_max_t = {'None' if p99 is None else f'{p99:+.3f}'}")
    print(f"  max_t_per_run = {[None if v is None else round(v, 2) for v in obj['max_t_per_run']]}")
    st = obj.get("strategy_t95") or {}
    print("  各策略 t95(跨 lane×run 的 VALID t 之 p95):")
    for name in strategies:
        v = st.get(name)
        print(f"    {name:14s} " + ("(無 VALID 列)" if not v else f"t95={v['t95']:+.2f}  n={v['n']}"))
    if obj.get("lanes_skipped"):
        print(f"  lane 准入剔除(真資料判定,與 seed 無關){len(obj['lanes_skipped'])} 條:")
        for s in obj["lanes_skipped"][:5]:
            print(f"    - {s['lane']} [{s['code']}] {s['msg']}")
    if obj.get("lane_warnings"):
        print(f"  lane 警告 {len(obj['lane_warnings'])} 筆(前 3):")
        for w in obj["lane_warnings"][:3]:
            print(f"    - {w}")
    if obj.get("lane_errors"):
        print(f"  lane 錯誤/跳過 {len(obj['lane_errors'])} 筆(前 5):")
        for e in obj["lane_errors"][:5]:
            print(f"    - {e}")
    print(f"  comparable_to_run_live={obj.get('comparable_to_run_live')}"
          + (f"  原因:{obj.get('non_comparable_reasons')}" if obj.get("non_comparable_reasons") else ""))
    print(f"  耗時 {obj.get('elapsed_sec')} s")


def fingerprint_keys_match():
    theirs = getattr(qr_engine, "PLACEBO_FP_KEYS", None)
    if theirs is None:
        return True, "qr_engine 無 PLACEBO_FP_KEYS(舊引擎)"
    ok = tuple(theirs) == tuple(FINGERPRINT_KEYS)
    return ok, ("相符" if ok else f"P={list(FINGERPRINT_KEYS)} E={list(theirs)}")


def non_comparable_reasons(cfg, base_cfg, symbols, intervals, strategies, all_strategies, n_runs, block_hours,
                           funding_signals, prepare_path, fp_match):
    r = []
    if int(n_runs) < OFFICIAL_MIN_RUNS:
        r.append(f"--runs {int(n_runs)} < {OFFICIAL_MIN_RUNS}(p95 只是 1~2 個樣本的線性插值)")
    if set(strategies) != set(all_strategies):
        r.append(f"--strategies 子集 {sorted(strategies)} ≠ 全部 {sorted(all_strategies)}")
    if cfg.get("universe_gate") is False:
        r.append("--no-universe-gate(進 null 的 lane 集合與預設 run_live 不同)")
    if cfg.get("all_strategies"):
        r.append("--all-strategies(null 的檢定家族 ≠ 預設 run_live)")
    if not funding_signals:
        r.append("--no-funding-signals(fund_* 未載入:訊號與資金費成本一併消失)")
    if bool(cfg.get("use_funding", True)) != bool(base_cfg.get("use_funding", True)):
        r.append(f"use_funding={cfg.get('use_funding')} ≠ CONFIG {base_cfg.get('use_funding', True)}(--no-funding;E 指紋不含此鍵,偵測不到)")
    if abs(float(block_hours) - DEFAULT_BLOCK_HOURS) > 1e-9:
        r.append(f"--block-hours {float(block_hours):g} ≠ {DEFAULT_BLOCK_HOURS:g}(E 指紋不含此鍵)")
    if set(symbols) != set(base_cfg.get("symbols", [])) or set(intervals) != set(base_cfg.get("intervals", [])):
        r.append(f"universe {sorted(symbols)}×{sorted(intervals)} ≠ CONFIG {sorted(base_cfg.get('symbols', []))}×"
                 f"{sorted(base_cfg.get('intervals', []))}(E 會拒收,但會蓋掉正式 null)")
    if prepare_path != "engine":
        r.append("prepare_lane_df 簽章漂移 → 本檔走 fallback 資料準備(與 run_live 不同路徑)")
    if not fp_match:
        r.append("cfg_fingerprint 鍵與 qr_engine.PLACEBO_FP_KEYS 不符(E 會整份拒收)")
    return r


def official_path_guard(reasons, out_path, official_path, force):
    is_official = os.path.normcase(os.path.abspath(out_path)) == os.path.normcase(os.path.abspath(official_path))
    if not reasons:
        return False, []
    lines = ["⚠ 本次旗標使 null 與預設 run_live **不可比**:"] + [f"    - {x}" for x in reasons]
    if not is_official:
        lines.append(f"  → 寫到探索路徑 {out_path}(JSON comparable_to_run_live=false);不要複製到正式路徑。")
        return False, lines
    if force:
        lines.append(f"  ⚠ --force(使用者裁決):以不可比的 null 覆寫正式路徑 {official_path}。"
                     "E 的 _placebo_check 對 strategies/universe/universe_gate/all_strategies/max_hold 會拒收,"
                     "但 use_funding/block_hours/runs/funding_signals 不會 → 下次 run_live 會拿它標 placebo_pass,請自行確認。")
        return False, lines
    lines.append(f"  預設擋:不覆寫正式路徑 {official_path}(exit 2)。探索請加 --out <路徑>;確定要覆寫請加 --force(印警告)。")
    return True, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description="placebo null-distribution gate (offline; data_cache only)")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--symbols", nargs="+")
    ap.add_argument("--intervals", nargs="+")
    ap.add_argument("--block-hours", type=float, default=DEFAULT_BLOCK_HOURS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None, help="預設 <out_dir>/placebo_null.json(cfg.out_dir,相對本檔目錄)")
    ap.add_argument("--cache-dir", default=None, help="預設 cfg.cache_dir(相對本檔目錄)")
    ap.add_argument("--strategies", nargs="+", help="只跑這些策略(預設 STRATEGIES 全部;E 端比對需全部)")
    ap.add_argument("--with-real", action="store_true", help="另跑一次真資料,印每列 t vs p95(additive 寫入 real_check)")
    ap.add_argument("--no-funding", action="store_true", help="同 research.py --no-funding:不扣資金費(與預設 run_live 不可比;印警告)")
    ap.add_argument("--no-funding-signals", action="store_true",
                    help="不載入 fund_* 快取(訊號欄與資金費成本一併消失;與預設 run_live 不可比;印警告)")
    ap.add_argument("--no-universe-gate", action="store_true",
                    help="同 research.py:停用 universe_gate(歷史/成交額硬閘);印警告")
    ap.add_argument("--all-strategies", action="store_true",
                    help="同 research.py:停用 C3 策略適用性閘(不適用的 (symbol, strategy) 也跑);印警告")
    ap.add_argument("--force", action="store_true",
                    help="使用者裁決:即使 null 與 run_live 不可比,仍覆寫正式路徑 research_out/placebo_null.json(印警告)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if selftest(workers=a.workers) else 1
    if a.runs < 1:
        print("[錯誤] --runs 必須 ≥1"); return 2

    base_cfg = qr_data.CONFIG
    symbols = [s.upper() for s in a.symbols] if a.symbols else list(base_cfg.get("symbols", []))
    intervals = list(a.intervals) if a.intervals else list(base_cfg.get("intervals", []))
    cfg = make_cfg(base_cfg, symbols, intervals, use_funding=(False if a.no_funding else None))
    if a.no_funding:
        print("⚠ --no-funding:不扣資金費——真資料 run_live 預設扣(CONFIG.use_funding=True),此 null 只能和 research.py --no-funding 的結果比")
    if a.no_funding_signals:
        print("⚠ --no-funding-signals:fund_* 快取不載入——funding 訊號欄與資金費成本一併消失(與預設 run_live 不可比)")
    if a.no_universe_gate:
        print("⚠ --no-universe-gate:universe_gate 停用——歷史/成交額不足的 (symbol, interval) 也會進 null(與真資料 run 的閘設定必須一致)")
        cfg["universe_gate"] = False
    if a.all_strategies:
        print("⚠ --all-strategies:C3 適用性閘停用——不適用的 (symbol, strategy) 也進 null(真資料 run 須同樣 --all-strategies 才可比)")
        cfg["all_strategies"] = True
    for _vname in ("_wf_validate", "_universe_validate"):
        _vfn = getattr(qr_engine, _vname, None)
        if callable(_vfn):
            try:
                _vfn(cfg)
            except ValueError as e:
                print(f"[錯誤] cfg 驗證失敗({_vname}):{e}"); return 2
    cache_dir = a.cache_dir or os.path.join(HERE, cfg.get("cache_dir", "data_cache"))
    official_path = os.path.join(HERE, cfg.get("out_dir", "research_out"), OFFICIAL_BASENAME)
    out_path = a.out or official_path
    all_strats = qr_strategies.STRATEGIES
    if a.strategies:
        bad = [s for s in a.strategies if s not in all_strats]
        if bad:
            print(f"[錯誤] 未知策略 {bad};可用:{list(all_strats)}"); return 2
        strategies = {s: all_strats[s] for s in a.strategies}
        print(f"⚠ --strategies 子集({list(strategies)}):此 JSON 的 max_t 非全策略 null,E 端 _placebo_check 會拒收。")
    else:
        strategies = dict(all_strats)
    try:
        block_bars = {itv: block_bars_for(itv, a.block_hours) for itv in intervals}
    except ValueError as e:
        print(f"[錯誤] {e}"); return 2
    prep_mode, prep_why = prepare_mode()
    fp_ok, fp_why = fingerprint_keys_match()
    reasons = non_comparable_reasons(cfg, base_cfg, symbols, intervals, strategies, all_strats, a.runs, a.block_hours,
                                     funding_signals=not a.no_funding_signals, prepare_path=prep_mode, fp_match=fp_ok)
    blocked, guard_lines = official_path_guard(reasons, out_path, official_path, a.force)
    run_flags = dict(runs=int(a.runs), seed=int(a.seed), block_hours=float(a.block_hours), workers=int(a.workers),
                     strategies_subset=bool(a.strategies), no_funding=bool(a.no_funding), no_funding_signals=bool(a.no_funding_signals),
                     no_universe_gate=bool(a.no_universe_gate), all_strategies=bool(a.all_strategies), force=bool(a.force),
                     symbols_override=bool(a.symbols), intervals_override=bool(a.intervals), with_real=bool(a.with_real),
                     out_is_official=(os.path.normcase(os.path.abspath(out_path)) == os.path.normcase(os.path.abspath(official_path))))

    print("=" * 72)
    print(" placebo_gate — 空分佈閘(離線;只讀 data_cache)")
    print("=" * 72)
    print(f"  universe: {symbols} × {intervals}  → block_bars={block_bars}(--block-hours {a.block_hours:g})")
    print(f"  cfg_fingerprint: {cfg_fingerprint(cfg)}  (鍵與 qr_engine.PLACEBO_FP_KEYS:{fp_why})")
    mh_by_itv = {itv: resolve_max_hold(cfg, itv) for itv in intervals}
    print(f"  use_funding={cfg['use_funding']}({'扣資金費,同 run_live' if cfg['use_funding'] else '不扣資金費'}) "
          f"funding_signals={not a.no_funding_signals}  策略 {len(strategies)} 支  runs={a.runs} seed={a.seed} workers={a.workers}")
    print(f"  universe_gate={'OFF' if cfg.get('universe_gate') is False else 'ON(真資料判定一次,與 seed 無關)'}  "
          f"applicability(C3)={'OFF' if cfg.get('all_strategies') else 'ON'}  max_hold_bars={mh_by_itv}")
    print(f"  資料準備路徑:{prep_mode}({prep_why})")
    print(f"  cache_dir={cache_dir}\n  out={out_path}{'  [正式路徑]' if run_flags['out_is_official'] else '  [探索路徑]'}")
    for ln_ in guard_lines:
        print(ln_)
    if blocked:
        return 2
    lanes, missing = build_lanes(cache_dir, symbols, intervals, funding_signals=not a.no_funding_signals)
    if not lanes:
        print("[錯誤] universe 沒有任何可用快取 → 不寫 JSON(fail-closed)"); return 1
    slip = _slippage_table(cfg)
    if slip:
        _in = {k: v for k, v in slip.items() if k in symbols}
        print(f"  DD-10 per-symbol 滑點表:表列 {len(slip)} 個 symbol,本 universe 命中 {len(_in)} 個 {_in}(未命中用全域 {cfg.get('slippage')})")
    lane_info = []
    for ln in lanes:
        info = dict(lane=f"{ln['symbol']}|{ln['interval']}", n_bars=int(len(ln["kl"])), funding_signal=(ln["ft"] is not None),
                    strategies=sorted(strategies_for(strategies, ln["symbol"], cfg)))
        try:
            adm = lane_admission(ln["kl"], ln["symbol"], ln["interval"], cfg)
            g = adm.get("universe") or {}
            info.update(admission_code=adm.get("code"), admission_skip=bool(adm.get("skip")),
                        history_days=g.get("history_days"), med_hourly_usdt_vol=g.get("med_hourly_usdt_vol"),
                        liquidity_tier=g.get("liquidity_tier"), universe_gate_skip=bool(g.get("skip")))
        except Exception as e:
            info["universe_gate_error"] = f"{type(e).__name__}: {e}"
        lane_info.append(info)
        _g = ((f"  歷史 {info['history_days']:.0f} 天  tier={info.get('liquidity_tier')}" if info.get("history_days") is not None else "")
              + (f"  ⚠ 准入剔除[{info.get('admission_code')}]" if info.get("admission_skip") else ""))
        print(f"  lane {ln['symbol']} {ln['interval']}: {len(ln['kl'])} 根  funding訊號={'有' if ln['ft'] is not None else '無'}  "
              f"策略 {len(info['strategies'])}/{len(strategies)}{_g}  ({os.path.basename(ln['path'])})")
    print(f"  任務數 = {a.runs} runs × {len(lanes)} lanes = {a.runs * len(lanes)}(准入剔除的 lane 不產生任務)")
    print("-" * 72)
    res = run_placebo(lanes, cfg, strategies, a.runs, a.seed, block_bars, workers=a.workers, slip_table=slip)
    extra = dict(funding_signals=(not a.no_funding_signals), block_hours=float(a.block_hours),
                 universe_gate=(cfg.get("universe_gate") is not False), all_strategies=bool(cfg.get("all_strategies", False)),
                 max_hold_bars_by_interval_used=mh_by_itv, prepare_path=prep_mode,
                 comparable_to_run_live=(not reasons), non_comparable_reasons=list(reasons), run_flags=run_flags,
                 lanes=[f"{ln['symbol']}|{ln['interval']}" for ln in lanes], lanes_missing=missing, lane_info=lane_info,
                 slippage_table_symbols=sorted(k for k in slip if k in symbols),
                 strategies=list(strategies), cache_dir=os.path.abspath(cache_dir))
    obj = build_null_json(symbols, intervals, cfg, a.runs, a.seed, block_bars, res, extra)
    if obj["p95_max_t"] is None:
        print("⚠ 全部 run 都沒有合格列 → p95_max_t=None(E 端將全列 placebo_pass=None);lane_errors 見 JSON")
        for e in res["errors"][:5]:
            print(f"    - {e}")
    if a.with_real:
        print("-" * 72); print(f"  --with-real:真資料一次(同 cfg、use_funding={cfg['use_funding']})…")
        real = run_placebo(lanes, cfg, strategies, 1, a.seed, block_bars, workers=a.workers, placebo=False, slip_table=slip)
        rc = dict(max_t=real["max_t_per_run"][0], rows=[])
        for row in real["rows"]:
            if row["status"] == "VALID" and row["tstat"] is not None:
                key = f"{row['symbol']}|{row['interval']}|{row['strategy']}"
                pl = obj["per_lane"].get(key)
                elig = row_eligible(row, real.get("min_trades_oos", 0))
                rc["rows"].append(dict(lane=key, tstat=row["tstat"], n=row["n"], eligible=elig,
                                       placebo_pass=(gate_pass(row["tstat"], obj["p95_max_t"]) if elig else None),
                                       lane_t95=(pl["t95"] if pl else None)))
        obj["real_check"] = rc
        print(f"  真資料 max_t(合格列)= {rc['max_t']}  vs p95_max_t = {obj['p95_max_t']}  → "
              f"{'PASS' if gate_pass(rc['max_t'], obj['p95_max_t']) else 'no edge beyond luck'}")
        for r in sorted(rc["rows"], key=lambda x: -x["tstat"])[:15]:
            print(f"    {r['lane']:40s} t={r['tstat']:+.2f} n={r['n']:<4} pass={r['placebo_pass']}  lane_t95={r['lane_t95']}"
                  + ("" if r["eligible"] else "  (oos.n 不足,非候選)"))
    probs = validate_null_json(obj, strict=True)
    if probs:
        print(f"[錯誤] 輸出不符契約 C2:{probs} → 不寫檔"); return 1
    _atomic_write_json(out_path, obj)
    _print_summary(obj, strategies)
    print(f"  已寫 {out_path}")
    return 0


def _syn_ohlc(close, seed=0, noise=0.0015, step_ms=3_600_000, t0=1_600_000_000_000):
    rng = np.random.default_rng(seed)
    n = len(close)
    op = np.empty(n); op[0] = close[0]; op[1:] = close[:-1]
    hi = np.maximum(op, close) * (1 + np.abs(rng.normal(0, noise, n)))
    lo = np.minimum(op, close) * (1 - np.abs(rng.normal(0, noise, n)))
    ot = t0 + np.arange(n) * step_ms
    return pd.DataFrame(dict(open_time=ot, open=op, high=hi, low=lo, close=close,
                             volume=rng.uniform(1_000.0, 10_000.0, n), close_time=ot + step_ms - 1))


def _gen_random_walk(n=1500, seed=1, vol=0.006):
    rng = np.random.default_rng(seed)
    return _syn_ohlc(100 * np.exp(np.cumsum(rng.normal(0, vol, n))), seed + 99)


def _gen_regime_trend(n=3000, seed=5, regime=300, drift=0.0025, vol=0.004):
    rng = np.random.default_rng(seed)
    sign = np.repeat(rng.choice([-1.0, 1.0], size=int(math.ceil(n / regime))), regime)[:n]
    ret = sign * drift + rng.normal(0, vol, n)
    return _syn_ohlc(100 * np.exp(np.cumsum(ret)), seed + 99)


def _selftest_cfg():
    cfg = make_cfg(qr_data.CONFIG, ["SYN"], ["1h"])
    cfg.update(taker_fee=0.0, slippage=0.0, min_trades_train=15, min_trades_oos=10,
               wf_min_test_bars=100, universe_gate=False)
    return cfg


def _gen_volume_ramp(n=4000, seed=41, v0=100.0, v1=20_000.0):
    df = _gen_random_walk(n, seed=seed)
    df["volume"] = np.linspace(float(v0), float(v1), n)
    return df


def _gen_funding(kl, rate=0.01, every_ms=8 * 3600 * 1000):
    ft = np.arange(int(kl["open_time"].iloc[0]), int(kl["close_time"].iloc[-1]), int(every_ms)).astype("int64")
    return ft, np.full(len(ft), float(rate))


def selftest_cases(workers=1, log=print):
    cases = []
    S = qr_strategies.STRATEGIES

    try:
        orig = _gen_random_walk(n=2000, seed=1)
        fake, perm = make_placebo_path(orig, 24, np.random.default_rng(7), return_perm=True)
        st = check_placebo_properties(orig, fake, 24, perm)
        assert st["n_block_breaks"] > 0, "區塊沒有被重排(perm 為恆等)"
        fake2 = make_placebo_path(orig, 24, np.random.default_rng(8))
        assert not np.allclose(fake["close"].values, fake2["close"].values), "不同 seed 應得不同路徑"
        fake3 = make_placebo_path(orig, 24, np.random.default_rng(7))
        assert np.array_equal(fake["close"].values, fake3["close"].values), "同 seed 應逐位元相同"
        assert qr_dataqa.check_klines(fake, "1h")["severity"] != "FAIL", "假路徑不該被 QA FAIL"
        f4, p4 = make_placebo_path(orig.iloc[:101], 24, np.random.default_rng(1), return_perm=True)
        check_placebo_properties(orig.iloc[:101].reset_index(drop=True), f4, 24, p4)
        f5, p5 = make_placebo_path(orig, 1, np.random.default_rng(1), return_perm=True)
        check_placebo_properties(orig, f5, 1, p5)
        f6, p6 = make_placebo_path(orig.iloc[:50], 100, np.random.default_rng(1), return_perm=True)
        assert np.array_equal(p6, np.arange(50)), "block >= n 應為恆等排列"
        assert np.allclose(f6["close"].values, orig["close"].values[:50])
        bogus = orig.sample(frac=1.0, random_state=0).reset_index(drop=True)
        try:
            check_placebo_properties(orig, bogus, 24); raise RuntimeError("bogus(時間軸亂)竟通過")
        except AssertionError:
            pass
        bogus2 = orig.copy(); bogus2["close"] = orig["close"].sample(frac=1.0, random_state=1).values
        bogus2["high"] = np.maximum(bogus2["high"], bogus2["close"]); bogus2["low"] = np.minimum(bogus2["low"], bogus2["close"])
        try:
            check_placebo_properties(orig, bogus2, 24); raise RuntimeError("bogus(打亂收盤)竟通過")
        except AssertionError:
            pass
        bogus3 = fake.copy(); bogus3.loc[10, "high"] = bogus3.loc[10, "open"] * 0.99
        try:
            check_placebo_properties(orig, bogus3, 24); raise RuntimeError("bogus(high<open)竟通過")
        except AssertionError:
            pass
        bad = orig.copy(); bad.loc[3, "low"] = 0.0
        try:
            make_placebo_path(bad, 24, np.random.default_rng(0)); raise RuntimeError("low=0 未拒")
        except ValueError:
            pass
        cases.append(("placebo_path_properties", True, f"n={st['n']} breaks={st['n_block_breaks']}"))
    except Exception as e:
        cases.append(("placebo_path_properties", False, f"{type(e).__name__}: {e}"))

    try:
        assert block_bars_for("1h", 24) == 24 and block_bars_for("15m", 24) == 96 and block_bars_for("1d", 24) == 1
        assert block_bars_for("4h", 24) == 6 and block_bars_for("1h", 0.1) == 1
        try:
            block_bars_for("7x", 24); raise RuntimeError("未知週期未拒")
        except ValueError:
            pass
        cases.append(("block_bars_for", True, "1h→24 15m→96 1d→1"))
    except Exception as e:
        cases.append(("block_bars_for", False, f"{type(e).__name__}: {e}"))

    cfg = _selftest_cfg()
    strats_nc = {k: S[k] for k in ("donchian", "rsi2", "bbands", "ema_cross") if k in S}
    try:
        lanes = [dict(symbol="SYNA", interval="1h", kl=_gen_random_walk(1500, seed=11), ft=None, fr=None),
                 dict(symbol="SYNB", interval="1h", kl=_gen_random_walk(1500, seed=12), ft=None, fr=None)]
        cfg3 = make_cfg(cfg, ["SYNA", "SYNB"], ["1h"])
        null = run_placebo(lanes, cfg3, strats_nc, 10, 777, {"1h": 24}, workers=workers, log=lambda *a, **k: None)
        real = run_placebo(lanes, cfg3, strats_nc, 1, 777, {"1h": 24}, workers=1, placebo=False, log=lambda *a, **k: None)
        summ = summarize_null(null["max_t_per_run"], null["per_lane_vals"])
        rmax = real["max_t_per_run"][0]
        assert summ["n_runs_valid"] >= 8, f"null 有效 run 太少 {summ['n_runs_valid']}"
        assert rmax is not None, "真資料無 VALID 列"
        assert not null["errors"] and not real["errors"], f"errors: {(null['errors'] + real['errors'])[:3]}"
        ok = rmax <= summ["p99_max_t"]
        cases.append(("negative_control_random_walk", bool(ok),
                      f"real max_t={rmax:+.2f} vs null p95={summ['p95_max_t']:+.2f} p99={summ['p99_max_t']:+.2f} "
                      f"(runs={[round(v, 2) for v in null['max_t_per_run']]})"))
    except Exception as e:
        cases.append(("negative_control_random_walk", False, f"{type(e).__name__}: {e}"))

    try:
        strats_pc = {k: S[k] for k in ("donchian", "supertrend") if k in S}
        lanes = [dict(symbol="TRND", interval="1h", kl=_gen_regime_trend(2400, seed=5), ft=None, fr=None)]
        cfg4 = make_cfg(cfg, ["TRND"], ["1h"])
        null = run_placebo(lanes, cfg4, strats_pc, 8, 4242, {"1h": 24}, workers=workers, log=lambda *a, **k: None)
        real = run_placebo(lanes, cfg4, strats_pc, 1, 4242, {"1h": 24}, workers=1, placebo=False, log=lambda *a, **k: None)
        summ = summarize_null(null["max_t_per_run"], null["per_lane_vals"])
        rmax = real["max_t_per_run"][0]
        assert rmax is not None and summ["p95_max_t"] is not None
        ok = gate_pass(rmax, summ["p95_max_t"]) is True
        cases.append(("positive_control_trend", bool(ok),
                      f"real max_t={rmax:+.2f} vs null p95={summ['p95_max_t']:+.2f} "
                      f"(runs={[None if v is None else round(v, 2) for v in null['max_t_per_run']]})"))
    except Exception as e:
        cases.append(("positive_control_trend", False, f"{type(e).__name__}: {e}"))

    try:
        res = dict(max_t_per_run=[1.2, None, 2.5], n_valid_per_run=[3, 0, 4],
                   per_lane_vals={"A|1h|donchian": [0.5, 1.2, 2.5]}, strategy_vals={"donchian": [0.5, 1.2, 2.5]},
                   errors=[], elapsed_sec=1.0)
        obj = build_null_json(["A"], ["1h"], cfg, 3, 1, {"1h": 24}, res)
        assert validate_null_json(obj) == [], validate_null_json(obj)
        assert json.loads(json.dumps(obj, default=_json_default))["p95_max_t"] == obj["p95_max_t"]
        assert set(obj["cfg_fingerprint"]) == set(FINGERPRINT_KEYS)
        assert obj["per_lane"]["A|1h|donchian"]["n"] == 3
        for k in ("universe", "cfg_fingerprint", "max_t_per_run", "p95_max_t", "per_lane", "block_bars", "seed"):
            o2 = dict(obj); o2.pop(k)
            assert validate_null_json(o2), f"缺 {k} 竟通過"
        o3 = json.loads(json.dumps(obj)); o3["cfg_fingerprint"].pop("lcb_z")
        assert validate_null_json(o3), "fingerprint 缺鍵竟通過"
        o4 = json.loads(json.dumps(obj)); o4["max_t_per_run"] = [1.0]
        assert validate_null_json(o4), "len(max_t_per_run) != n_runs 竟通過"
        o5 = json.loads(json.dumps(obj)); o5["per_lane"] = {"A|donchian": {"t95": 1.0, "n": 1}}
        assert validate_null_json(o5), "per_lane 鍵格式錯竟通過"
        o6 = json.loads(json.dumps(obj)); o6["p95_max_t"] = "1.0"
        assert validate_null_json(o6), "p95 字串竟通過"
        assert cfg_fingerprint({})["wf_mode"] is None
        assert gate_pass(2.0, 1.5) is True and gate_pass(1.5, 1.5) is False and gate_pass(2.0, None) is None
        cases.append(("json_schema_and_gate", True, "C2 鍵全在;缺鍵/型別錯/格式錯皆被咬"))
    except Exception as e:
        cases.append(("json_schema_and_gate", False, f"{type(e).__name__}: {e}"))

    try:
        base = dict(cfg); base.pop("max_hold_bars_by_interval", None); base.pop("all_strategies", None)
        assert lane_cfg(base, "XAUUSDT", "1h") is base, "鍵缺時應回傳 cfg 本體"
        c2 = dict(base, max_hold_bars_by_interval={"15m": 192, "1h": None})
        assert lane_cfg(c2, "XAUUSDT", "15m")["max_hold_bars"] == 192 and lane_cfg(c2, "XAUUSDT", "1h") is c2
        assert lane_cfg(base, "XAUUSDT", "1h", {"XAUUSDT": 0.0015})["slippage"] == 0.0015
        assert lane_cfg(base, "XAUUSDT", "1h", {"OTHER": 0.0015}) is base
        fake_strats = {"a": dict(fn=None, family="趨勢", grid={}, asset_classes=["crypto"]),
                       "b": dict(fn=None, family="趨勢", grid={}), "c": dict(fn=None, family="趨勢", grid={}, asset_classes=["metal"])}
        if callable(getattr(qr_strategies, "applicable", None)):
            got = set(strategies_for(fake_strats, "XAUUSDT", base))
            assert got == {"b", "c"}, f"C3 過濾錯:{got}"
            assert set(strategies_for(fake_strats, "XAUUSDT", dict(base, all_strategies=True))) == {"a", "b", "c"}
            note = "applicable() 鏡射:XAUUSDT 留 {b,c};--all-strategies 全留"
        else:
            assert set(strategies_for(fake_strats, "XAUUSDT", base)) == {"a", "b", "c"}
            note = "qr_strategies 無 applicable → 全跑(舊行為)"
        cases.append(("lane_cfg_mirror", True, note))
    except Exception as e:
        cases.append(("lane_cfg_mirror", False, f"{type(e).__name__}: {e}"))

    try:
        lanes = [dict(symbol="SYNA", interval="1h", kl=_gen_random_walk(800, seed=21), ft=None, fr=None)]
        cfg6 = make_cfg(cfg, ["SYNA"], ["1h"])
        st6 = {k: S[k] for k in ("donchian",)}
        r1 = run_placebo(lanes, cfg6, st6, 2, 99, {"1h": 24}, workers=1, log=lambda *a, **k: None)
        r2 = run_placebo(lanes, cfg6, st6, 2, 99, {"1h": 24}, workers=2, log=lambda *a, **k: None)
        assert r1["max_t_per_run"] == r2["max_t_per_run"], (r1["max_t_per_run"], r2["max_t_per_run"])
        assert r1["per_lane_vals"] == r2["per_lane_vals"]
        cases.append(("workers_invariance", True, f"max_t_per_run={r1['max_t_per_run']}"))
    except Exception as e:
        cases.append(("workers_invariance", False, f"{type(e).__name__}: {e}"))

    try:
        kl7 = _gen_random_walk(1500, seed=11)
        ft7, fr7 = _gen_funding(kl7, rate=0.01)
        lanes7 = [dict(symbol="SYN", interval="1h", kl=kl7, ft=ft7, fr=fr7)]
        st7 = {"donchian": S["donchian"]}
        cT = make_cfg(cfg, ["SYN"], ["1h"], use_funding=True); cF = make_cfg(cfg, ["SYN"], ["1h"], use_funding=False)
        assert cT["use_funding"] is True and cF["use_funding"] is False
        rT = run_placebo(lanes7, cT, st7, 1, 1, {"1h": 24}, workers=1, placebo=False, log=lambda *a, **k: None)
        rF = run_placebo(lanes7, cF, st7, 1, 1, {"1h": 24}, workers=1, placebo=False, log=lambda *a, **k: None)
        assert not rT["errors"] and not rF["errors"], (rT["errors"] + rF["errors"])[:3]
        kT = [(r["tstat"], r["n"]) for r in rT["rows"]]; kF = [(r["tstat"], r["n"]) for r in rF["rows"]]
        assert kT != kF, f"use_funding True/False 結果相同 → fund_lookup 沒進 walkforward {kT}"
        pT = run_placebo(lanes7, cT, st7, 1, 1, {"1h": 24}, workers=1, placebo=True, log=lambda *a, **k: None)
        pF = run_placebo(lanes7, cF, st7, 1, 1, {"1h": 24}, workers=1, placebo=True, log=lambda *a, **k: None)
        assert [(r["tstat"], r["n"]) for r in pT["rows"]] != [(r["tstat"], r["n"]) for r in pF["rows"]], "placebo 路徑未扣資金費"
        _df, _fl, _qa = _prepare(kl7, ft7, fr7, "SYN", "1h", cT)
        assert callable(_fl) and _qa.get("fallback") is False, (_fl, _qa)
        assert _prepare(kl7, ft7, fr7, "SYN", "1h", cF)[1] is None
        cases.append(("funding_cost_mirrored", True, f"real t(True/False)={kT[0][0]:+.2f}/{kF[0][0]:+.2f} n={kT[0][1]}/{kF[0][1]}"))
    except Exception as e:
        cases.append(("funding_cost_mirrored", False, f"{type(e).__name__}: {e}"))

    try:
        kl8 = _gen_volume_ramp(4000, seed=41)
        cfg8 = dict(make_cfg(cfg, ["RAMP"], ["1h"]), universe_gate=True, min_history_days=150,
                    min_hourly_usdt_vol=1_500_000, thin_liquidity_usdt=None)
        ug = getattr(qr_engine, "universe_gate", None)
        if callable(ug):
            g_real = ug(kl8, "RAMP", "1h", cfg8)
            assert not g_real["skip"], f"夾具錯:真資料竟被閘 {g_real['msg']}"
            n_fake_skip = 0
            for s in range(4):
                fake = make_placebo_path(kl8, 24, np.random.default_rng(task_seed(777, s, "RAMP", "1h")))
                n_fake_skip += int(ug(fake, "RAMP", "1h", cfg8)["skip"])
            assert n_fake_skip == 4, f"夾具不夠尖:假路徑只有 {n_fake_skip}/4 被閘"
        st8 = {"dc": dict(fn=S["donchian"]["fn"], family="趨勢", grid=dict(dc_n=[20], atr_mult=[2.0], rr=[1.5]))}
        lanes8 = [dict(symbol="RAMP", interval="1h", kl=kl8, ft=None, fr=None)]
        res8 = run_placebo(lanes8, cfg8, st8, 3, 777, {"1h": 24}, workers=1, log=lambda *a, **k: None)
        assert res8["lanes_skipped"] == [] and res8["n_lanes_per_run"] == 1, res8["lanes_skipped"]
        assert not any("UNIVERSE_GATE" in e for e in res8["errors"]), res8["errors"][:3]
        assert len(res8["rows"]) == 3, f"lane 集合隨 seed 變:rows={len(res8['rows'])}"
        cfg8b = dict(cfg8, min_hourly_usdt_vol=5_000_000)
        res8b = run_placebo(lanes8, cfg8b, st8, 2, 777, {"1h": 24}, workers=1, log=lambda *a, **k: None)
        assert res8b["n_lanes_per_run"] == 0 and res8b["rows"] == [] and res8b["max_t_per_run"] == [None, None]
        assert res8b["lanes_skipped"] and res8b["lanes_skipped"][0]["code"] in ("UNIVERSE_GATE", None), res8b["lanes_skipped"]
        if callable(ug):
            assert res8b["lanes_skipped"][0]["code"] == "UNIVERSE_GATE"
        cases.append(("universe_gate_on_real_data", True,
                      f"real med={g_real['med_hourly_usdt_vol']:,.0f} 過閘;假路徑 4/4 會被閘但 lane 仍 3/3 run 都在" if callable(ug)
                      else "qr_engine 無 universe_gate(舊引擎)→ 不閘"))
    except Exception as e:
        cases.append(("universe_gate_on_real_data", False, f"{type(e).__name__}: {e}"))
    return cases


def selftest(workers=1):
    print("=" * 72)
    print(" placebo_gate --selftest(離線合成資料;含負控/正控/失敗注入)")
    print("=" * 72)
    t0 = time.time()
    cases = selftest_cases(workers=workers)
    npass = 0
    for name, ok, detail in cases:
        npass += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:32s} {detail}")
    print(f"placebo_gate selftest: {npass}/{len(cases)} 通過({time.time() - t0:.0f}s)")
    return npass == len(cases)


if __name__ == "__main__":
    sys.exit(main())
