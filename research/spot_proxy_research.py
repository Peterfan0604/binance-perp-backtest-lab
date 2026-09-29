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

import qr_data
import qr_engine
import qr_strategies
import placebo_gate as PG
import spot_intraday as SI

OUT_DIR = os.path.join(HERE, "research_out", "spot_proxy")
PERP_RESULTS = os.path.join(HERE, "research_out", "results.json")
PERP_T_NOT_NEG = -1.0
CSV_COLS = ("proxy", "perp", "interval", "strategy", "years", "status", "oos_n", "oos_t", "oos_total", "oos_ev",
            "oos_wr", "ci_excl0", "folds_valid", "pstab", "params", "exit_mode", "spot_pass", "perp_t", "perp_total",
            "perp_n", "same_dir", "perp_not_neg", "align_ok")


def make_spot_cfg(base, names, intervals):
    return dict(base, use_funding=False, universe_gate=False, symbols=list(names), intervals=list(intervals))


def spot_slip_table(perp_tab, proxies):
    return {nm: float(perp_tab[p["perp"]]) for nm, p in proxies.items() if p["perp"] in (perp_tab or {})}


def gate_a(row, p95, min_oos):
    o = row.get("oos") or {}
    if row.get("validation_status") != "VALID" or o.get("n") is None or int(o["n"]) < int(min_oos):
        return False
    if not (o.get("total") or 0) > 0 or not o.get("ci_excludes_zero"):
        return False
    t = o.get("tstat")
    if t is None or not math.isfinite(float(t)):
        return False
    if p95 is None:
        return None
    return bool(float(t) > float(p95))


def cross_check(spot_row, perp_row):
    empty = dict(perp_t=None, perp_total=None, perp_n=None, same_dir=None, perp_not_neg=None)
    if not perp_row or perp_row.get("validation_status") != "VALID" or not perp_row.get("oos"):
        return empty
    po = perp_row["oos"]
    so = spot_row.get("oos") or {}
    pt, ptot = po.get("tstat"), po.get("total")
    same = None
    if so.get("total") is not None and ptot is not None:
        same = bool((so["total"] > 0) == (ptot > 0))
    return dict(perp_t=pt, perp_total=ptot, perp_n=po.get("n"), same_dir=same,
                perp_not_neg=(None if pt is None else bool(pt > PERP_T_NOT_NEG)))


def lag_corr(spot_1h, perp_1h, max_lag=3, months=None):
    def rets(df):
        s = pd.Series(np.log(df["close"].values.astype(float)), index=df["open_time"].values.astype("int64"))
        prev = s.reindex(s.index - 3_600_000)
        r = pd.Series(s.values - prev.values, index=s.index)
        return r.dropna()
    a, b = rets(spot_1h), rets(perp_1h)
    if months:
        mo = pd.to_datetime(a.index, unit="ms", utc=True).month
        a = a[np.isin(mo, list(months))]
    out = {}
    n0 = 0
    for lag in range(-max_lag, max_lag + 1):
        bb = b.reindex(a.index + lag * 3_600_000)
        m = np.isfinite(a.values) & np.isfinite(bb.values)
        if m.sum() < 100:
            continue
        r = float(np.corrcoef(a.values[m], bb.values[m])[0, 1])
        out[lag] = round(r, 4)
        if lag == 0:
            n0 = int(m.sum())
    if not out:
        return dict(best_lag=None, corr={}, n=0)
    best = max(out.items(), key=lambda kv: kv[1])[0]
    return dict(best_lag=int(best), corr=out, n=n0)


def price_ratio(spot_1h, perp_1h):
    m = pd.merge(spot_1h[["open_time", "close"]], perp_1h[["open_time", "close"]], on="open_time", suffixes=("_s", "_p"))
    if len(m) < 100:
        return None
    r = m["close_s"] / m["close_p"]
    q1, q2, q3 = np.percentile(r, [25, 50, 75])
    return dict(median=round(float(q2), 5), iqr_rel=round(float((q3 - q1) / q2), 5), n=int(len(m)))


def alignment_for(name, proxy, spot_root, perp_cache):
    s = SI.load_intraday_full(name, spot_root)
    p, _ = PG.load_kline_cache(perp_cache, proxy["perp"], "1h")
    if s is None or p is None:
        return dict(ok=None, reason="缺資料(代理或永續 1h)")
    allm = lag_corr(s, p)
    win = lag_corr(s, p, months=(11, 12, 1, 2))
    summ = lag_corr(s, p, months=(4, 5, 6, 7, 8, 9, 10))
    lags = [x["best_lag"] for x in (allm, win, summ) if x["best_lag"] is not None]
    ok = bool(lags) and all(l == 0 for l in lags)
    return dict(ok=ok, all=allm, winter=win, summer=summ, ratio=price_ratio(s, p),
                reason=None if ok else "lag 相關最大值不在 0(時區/資料錯位?)")


def gross_stats(row, cfg):
    import qr_core
    o = row.get("oos") or {}
    if row.get("validation_status") != "VALID" or not o.get("n") or not o.get("sd"):
        return None
    c = qr_core.trade_cost(dict(cfg, slippage=float(row.get("slippage", cfg["slippage"]))))
    gev = float(o["ev"]) + c
    gt = gev / (float(o["sd"]) / math.sqrt(int(o["n"])))
    return dict(cost=c, gross_ev=gev, gross_t=gt, cost_ratio=(c / gev if gev > 0 else None))


def rows_to_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(CSV_COLS), extrasaction="ignore")
    w.writeheader()
    for r in rows:
        o = r.get("oos") or {}
        wf = r.get("wf") or {}
        cc = r.get("cross") or {}
        w.writerow(dict(proxy=r["symbol"], perp=r.get("perp"), interval=r["interval"], strategy=r["strategy"],
                        years=r.get("years"), status=r.get("validation_status"), oos_n=o.get("n"), oos_t=o.get("tstat"),
                        oos_total=o.get("total"), oos_ev=o.get("ev"), oos_wr=o.get("wr"),
                        ci_excl0=o.get("ci_excludes_zero"), folds_valid=wf.get("folds_valid"),
                        pstab=wf.get("param_stability"), params=json.dumps(r.get("params"), ensure_ascii=False),
                        exit_mode=(r.get("exit") or {}).get("exit_mode"), spot_pass=r.get("spot_pass"),
                        perp_t=cc.get("perp_t"), perp_total=cc.get("perp_total"), perp_n=cc.get("perp_n"),
                        same_dir=cc.get("same_dir"), perp_not_neg=cc.get("perp_not_neg"), align_ok=r.get("align_ok")))
    return buf.getvalue()


def _real_lane_task(args):
    (name, interval, kl, cfg_lane, strategies) = args
    out = dict(symbol=name, interval=interval, error=None, rows=[], elapsed=0.0)
    t0 = time.time()
    try:
        df, fund_lookup, qa = PG._prepare(kl, None, None, name, interval, cfg_lane)
        if qa.get("skip"):
            out["error"] = "QA skip[%s]: %s" % (qa.get("code"), qa.get("msg"))
            return out
        out["qa_warn"] = bool(qa.get("warn"))
        for sname, spec in strategies.items():
            try:
                res = qr_engine.walkforward(df, sname, spec, cfg_lane, fund_lookup)
                if res is None:
                    out["rows"].append(dict(symbol=name, interval=interval, strategy=sname, validation_status="NONE"))
                    continue
                res = dict(res, symbol=name, interval=interval)
                row = qr_engine._jsonable(res)
                row["max_hold_bars"] = int(cfg_lane["max_hold_bars"])
                row["slippage"] = float(cfg_lane["slippage"])
                row["use_funding"] = bool(cfg_lane.get("use_funding"))
                out["rows"].append(row)
            except Exception as e:
                out["rows"].append(dict(symbol=name, interval=interval, strategy=sname, validation_status="ERROR",
                                        err="%s: %s" % (type(e).__name__, e)))
    except Exception as e:
        out["error"] = "%s: %s" % (type(e).__name__, e)
    out["elapsed"] = round(time.time() - t0, 1)
    return out


def build_spot_lanes(names, intervals, spot_root, log=print):
    lanes, missing = [], []
    for nm in names:
        for itv in intervals:
            kl = SI.load_intraday(nm, itv, spot_root)
            if kl is None:
                missing.append("%s|%s" % (nm, itv))
                continue
            lanes.append(dict(symbol=nm, interval=itv, kl=kl, ft=None, fr=None))
    for m in missing:
        log("  [缺] %s(先跑 spot_intraday.py --fetch)" % m)
    return lanes, missing


def run_real(lanes, cfg, proxies, strategies, slip, workers=1, log=print):
    tasks = []
    for ln in lanes:
        cfg_lane = PG.lane_cfg(cfg, ln["symbol"], ln["interval"], slip)
        strats = PG.strategies_for(strategies, ln["symbol"], cfg)
        tasks.append((ln["symbol"], ln["interval"], ln["kl"], cfg_lane, strats))
    recs = []
    t0 = time.time()
    if workers and int(workers) > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            futs = [ex.submit(_real_lane_task, t) for t in tasks]
            for fu in as_completed(futs):
                rec = fu.result()
                recs.append(rec)
                log("  lane %-12s %-3s %s  %5.0fs  (%d/%d,累計 %.0fs)" % (
                    rec["symbol"], rec["interval"], "ERR " + rec["error"] if rec["error"] else "%d 策略" % len(rec["rows"]),
                    rec["elapsed"], len(recs), len(tasks), time.time() - t0))
    else:
        for t in tasks:
            rec = _real_lane_task(t)
            recs.append(rec)
            log("  lane %-12s %-3s %s  %5.0fs  (%d/%d)" % (
                rec["symbol"], rec["interval"], "ERR " + rec["error"] if rec["error"] else "%d 策略" % len(rec["rows"]),
                rec["elapsed"], len(recs), len(tasks)))
    rows = []
    for rec in sorted(recs, key=lambda r: (r["symbol"], r["interval"])):
        kl = next(ln["kl"] for ln in lanes if ln["symbol"] == rec["symbol"] and ln["interval"] == rec["interval"])
        years = round((int(kl["open_time"].iloc[-1]) - int(kl["open_time"].iloc[0])) / (365.25 * 86_400_000), 2)
        for r in rec["rows"]:
            r["perp"] = proxies[rec["symbol"]]["perp"]
            r["years"] = years
            r["n_bars"] = int(len(kl))
            rows.append(r)
    errors = ["%s|%s: %s" % (r["symbol"], r["interval"], r["error"]) for r in recs if r["error"]]
    return rows, errors


def run_null(lanes, cfg, strategies, slip, n_runs, seed, workers, log=print):
    bb = {itv: PG.block_bars_for(itv, 24) for itv in set(ln["interval"] for ln in lanes)}
    res = PG.run_placebo(lanes, cfg, strategies, n_runs, seed, bb, workers=workers, placebo=True, slip_table=slip, log=log)
    summ = PG.summarize_null(res["max_t_per_run"], res["per_lane_vals"], res.get("strategy_vals"))
    return dict(schema=1, kind="spot_proxy_null", generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                universe=dict(symbols=sorted(set(ln["symbol"] for ln in lanes)),
                              intervals=sorted(set(ln["interval"] for ln in lanes))),
                cfg_fingerprint=PG.cfg_fingerprint(cfg), use_funding=False, universe_gate=False,
                n_runs=int(n_runs), seed=int(seed), block_bars=bb,
                p95_max_t=summ["p95_max_t"], p99_max_t=summ["p99_max_t"], n_runs_valid=summ["n_runs_valid"],
                max_t_per_run=res["max_t_per_run"], strategy_t95=summ.get("strategy_t95"),
                n_lanes_per_run=res["n_lanes_per_run"], errors=res["errors"][:50], elapsed_sec=res["elapsed_sec"])


def load_null(path, names, intervals, cfg):
    if not os.path.exists(path):
        return None, "尚未跑現貨 placebo(--placebo-runs N)"
    try:
        obj = json.load(open(path, encoding="utf-8"))
    except Exception as e:
        return None, "null 檔讀取失敗(%s)" % type(e).__name__
    u = obj.get("universe") or {}
    if sorted(u.get("symbols") or []) != sorted(names) or sorted(u.get("intervals") or []) != sorted(intervals):
        return None, "null 的代理/週期集合與本次不同 → 需重跑 placebo"
    if obj.get("cfg_fingerprint") != PG.cfg_fingerprint(cfg):
        return None, "null 的 cfg 指紋與本次不同 → 需重跑 placebo"
    return obj, None


def load_perp_rows(path):
    if not os.path.exists(path):
        return {}
    try:
        rows = json.load(open(path, encoding="utf-8"))
    except Exception:
        return {}
    return {(r.get("symbol"), r.get("interval"), r.get("strategy")): r for r in rows}


def judge(rows, null_obj, perp_rows, align, min_oos):
    p95 = (null_obj or {}).get("p95_max_t")
    for r in rows:
        r["spot_pass"] = gate_a(r, p95, min_oos)
        r["cross"] = cross_check(r, perp_rows.get((r.get("perp"), r.get("interval"), r.get("strategy"))))
        r["align_ok"] = (align.get(r["symbol"]) or {}).get("ok")
    return rows


def _f(v, fmt):
    return "-" if v is None else (fmt % v)


def render(rows, null_obj, null_reason, align, errors, cfg, elapsed=None):
    L = []
    p95 = (null_obj or {}).get("p95_max_t")
    L.append("# 現貨代理研究(閘門 A)— %s" % datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    L.append("")
    L.append("走查同永續研究(anchored %s 折、同成本、同時間停損);**不含資金費**(現貨無)、流動性閘關閉(HistData 無成交量)。"
             % cfg.get("wf_folds"))
    L.append("閘門 A = VALID、n ≥ %d、OOS 總報酬 > 0、bootstrap CI 排除 0、t > 現貨 placebo p95。" % cfg["min_trades_oos"])
    L.append("閘門 B 對照 = 同 (永續, 週期, 策略) 的永續列方向一致、永續 t > %.0f(**report-only,不改選擇規則**)。" % PERP_T_NOT_NEG)
    L.append("")
    L.append("## 對齊檢查(代理 vs 永續 1h 報酬,lag 相關最大值須在 0)")
    L.append("")
    L.append("| 代理 | 永續 | 結果 | 全期 best lag / r(0) | 冬令 | 夏令 | 價格比中位 / IQR |")
    L.append("|---|---|---|---|---|---|---|")
    for nm, a in align.items():
        if a.get("ok") is None:
            L.append("| %s | %s | - | %s | | | |" % (nm, a.get("perp", ""), a.get("reason")))
            continue
        c0 = (a["all"].get("corr") or {}).get(0)
        rt = a.get("ratio") or {}
        L.append("| %s | %s | %s | %s / %s | %s | %s | %s / %s |" % (
            nm, a.get("perp", ""), "✓" if a["ok"] else "✗", a["all"]["best_lag"], _f(c0, "%.3f"),
            a["winter"]["best_lag"], a["summer"]["best_lag"], _f(rt.get("median"), "%.4f"), _f(rt.get("iqr_rel"), "%.4f")))
    L.append("")
    valid = [r for r in rows if r.get("validation_status") == "VALID" and (r.get("oos") or {}).get("tstat") is not None]
    ts = [float(r["oos"]["tstat"]) for r in valid]
    L.append("## 總覽")
    L.append("")
    L.append("| 項目 | 數值 |")
    L.append("|---|---|")
    L.append("| 列數 / VALID | %d / %d |" % (len(rows), len(valid)))
    if ts:
        L.append("| OOS t 最大 / 中位 | %.2f / %.2f |" % (max(ts), float(np.median(ts))))
        L.append("| t > 2 的列 | %d |" % sum(t > 2 for t in ts))
        L.append("| OOS 總報酬 > 0 的列 | %d |" % sum((r["oos"].get("total") or 0) > 0 for r in valid))
    L.append("| 現貨 placebo p95 / p99 | %s |" % (
        ("%.2f / %.2f(%d runs)" % (p95, null_obj.get("p99_max_t"), null_obj.get("n_runs"))) if p95 is not None
        else "未跑:%s" % null_reason))
    npass = sum(1 for r in rows if r.get("spot_pass") is True)
    nnone = sum(1 for r in rows if r.get("spot_pass") is None)
    L.append("| 閘門 A 通過 | %d%s |" % (npass, ("(另 %d 列待 placebo 才能判)" % nnone) if nnone else ""))
    both = [r for r in rows if r.get("spot_pass") is True and (r.get("cross") or {}).get("same_dir")
            and (r.get("cross") or {}).get("perp_not_neg")]
    L.append("| 閘門 A 通過且永續同向、未顯著為負 | %d |" % len(both))
    L.append("")
    L.append("## 依 t 值排序前 15 列")
    L.append("")
    L.append("| 代理 | 週期 | 策略 | 年 | OOS 筆 | t | 總報酬 | 每筆 EV | CI 排除 0 | 折 | 閘門 A | 永續 t | 同向 | 對齊 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(valid, key=lambda r: -float(r["oos"]["tstat"]))[:15]:
        o, cc, wf = r["oos"], r.get("cross") or {}, r.get("wf") or {}
        L.append("| %s | %s | %s | %.1f | %d | %.2f | %+.1f%% | %+.3f%% | %s | %s/%s | %s | %s | %s | %s |" % (
            r["symbol"], r["interval"], r["strategy"], r.get("years") or 0, o["n"], o["tstat"], o["total"] * 100,
            o["ev"] * 100, "✓" if o.get("ci_excludes_zero") else "✗", wf.get("folds_valid"), wf.get("folds"),
            {True: "✓", False: "✗", None: "?"}[r.get("spot_pass")], _f(cc.get("perp_t"), "%.2f"),
            {True: "✓", False: "✗", None: "-"}[cc.get("same_dir")], {True: "✓", False: "✗", None: "-"}[r.get("align_ok")]))
    L.append("")
    gs = [(r, gross_stats(r, cfg)) for r in valid]
    gs = [(r, g) for r, g in gs if g]
    if gs:
        L.append("## 扣成本前診斷(毛 EV = 淨 EV + 每筆來回成本;參數以淨報酬選出,屬近似)")
        L.append("")
        L.append("區分「策略本身沒有優勢」與「有小優勢但被成本吃掉」。成本比 = 來回成本 ÷ 毛 EV,> 1 代表優勢小於成本。")
        L.append("")
        L.append("| 項目 | 數值 |")
        L.append("|---|---|")
        L.append("| 扣成本前 t > 2 的列 | %d / %d |" % (sum(1 for _, g in gs if g["gross_t"] > 2), len(gs)))
        L.append("| 其中成本比 < 1(優勢大於成本)| %d |" % sum(1 for _, g in gs if g["gross_t"] > 2 and g["cost_ratio"] and g["cost_ratio"] < 1))
        L.append("")
        L.append("| 代理 | 週期 | 策略 | OOS 筆 | 淨 t | 毛 t | 毛 EV | 來回成本 | 成本比 |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for r, g in sorted(gs, key=lambda x: -x[1]["gross_t"])[:10]:
            L.append("| %s | %s | %s | %d | %.2f | %.2f | %+.3f%% | %.3f%% | %s |" % (
                r["symbol"], r["interval"], r["strategy"], r["oos"]["n"], r["oos"]["tstat"], g["gross_t"],
                g["gross_ev"] * 100, g["cost"] * 100, _f(g["cost_ratio"], "%.1f")))
        L.append("")
    by = {}
    for r in valid:
        by.setdefault(r["strategy"], []).append(float(r["oos"]["tstat"]))
    L.append("## 各策略 t 值中位數(跨代理 × 週期)")
    L.append("")
    L.append("| 策略 | 列數 | t 中位 | t 最大 |")
    L.append("|---|---|---|---|")
    for k, v in sorted(by.items(), key=lambda kv: -float(np.median(kv[1]))):
        L.append("| %s | %d | %.2f | %.2f |" % (k, len(v), float(np.median(v)), max(v)))
    if errors:
        L.append("")
        L.append("## 錯誤")
        L.extend("- %s" % e for e in errors)
    if elapsed is not None:
        L.append("")
        L.append("耗時 %.0f 秒。" % elapsed)
    return "\n".join(L) + "\n"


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


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def write_all(out_dir, rows, null_obj, align, report):
    _atomic_write_text(os.path.join(out_dir, "results_spot.json"),
                       json.dumps(rows, ensure_ascii=False, indent=1, default=_json_default))
    _atomic_write_text(os.path.join(out_dir, "results_spot.csv"), rows_to_csv(rows))
    _atomic_write_text(os.path.join(out_dir, "alignment.json"),
                       json.dumps(align, ensure_ascii=False, indent=1, default=_json_default))
    _atomic_write_text(os.path.join(out_dir, "report.md"), report)


def run(names=None, intervals=None, workers=4, placebo_runs=0, seed=12345, out_dir=OUT_DIR, spot_root=None,
        perp_results=PERP_RESULTS, perp_cache=None, report_only=False, strategies=None, proxies=None, log=print):
    proxies = proxies or SI.PROXIES
    names = list(names or proxies)
    intervals = list(intervals or qr_data.CONFIG["intervals"])
    cfg = make_spot_cfg(qr_data.CONFIG, names, intervals)
    strategies = strategies or qr_strategies.STRATEGIES
    perp_cache = perp_cache or os.path.join(HERE, qr_data.CONFIG.get("cache_dir", "data_cache"))
    slip = spot_slip_table(qr_engine._load_slippage_table(dict(qr_data.CONFIG)), {k: proxies[k] for k in names})
    t0 = time.time()
    errors = []
    if report_only:
        rows = json.load(open(os.path.join(out_dir, "results_spot.json"), encoding="utf-8"))
        lanes = None
    else:
        lanes, missing = build_spot_lanes(names, intervals, spot_root, log=log)
        errors += ["缺資料 %s" % m for m in missing]
        if not lanes:
            log("[錯誤] 沒有任何現貨 lane(先跑 spot_intraday.py --fetch)")
            return None
        log("[走查] %d lanes × %d 策略(資金費家族對現貨不適用)、workers=%d" % (len(lanes), len(strategies), workers))
        rows, errs = run_real(lanes, cfg, {k: proxies[k] for k in names}, strategies, slip, workers=workers, log=log)
        errors += errs
    null_path = os.path.join(out_dir, "placebo_null_spot.json")
    if placebo_runs and int(placebo_runs) > 0:
        if lanes is None:
            lanes, _m = build_spot_lanes(names, intervals, spot_root, log=log)
        log("[placebo] %d runs × %d lanes(每 run 完成印一行)" % (int(placebo_runs), len(lanes)))
        null_obj = run_null(lanes, cfg, strategies, slip, int(placebo_runs), seed, workers, log=log)
        _atomic_write_text(null_path, json.dumps(null_obj, ensure_ascii=False, indent=1, default=_json_default))
        null_reason = None
    else:
        null_obj, null_reason = load_null(null_path, names, intervals, cfg)
    align = {}
    for nm in names:
        a = alignment_for(nm, proxies[nm], spot_root, perp_cache)
        a["perp"] = proxies[nm]["perp"]
        align[nm] = a
    rows = judge(rows, null_obj, load_perp_rows(perp_results), align, cfg["min_trades_oos"])
    report = render(rows, null_obj, null_reason, align, errors, cfg, elapsed=time.time() - t0)
    write_all(out_dir, rows, null_obj, align, report)
    return dict(rows=rows, null=null_obj, null_reason=null_reason, align=align, errors=errors, report=report)


def _syn_lane(n, seed, trend=0.0, step=3_600_000, t0=1_600_000_000_000, skip_weekend=True):
    rng = np.random.default_rng(seed)
    rows, p, t = [], 100.0, t0
    k = 0
    while len(rows) < n:
        wd = ((t // 86_400_000) + 3) % 7
        if skip_weekend and wd >= 5:
            t += step
            continue
        r = rng.normal(trend * math.sin(k / 400.0), 0.004)
        o = p
        c = max(1.0, o * math.exp(r))
        h = max(o, c) * (1 + abs(rng.normal(0, 0.001)))
        l = min(o, c) * (1 - abs(rng.normal(0, 0.001)))
        rows.append((t, o, h, l, c, 0.0, t + step - 1))
        p = c
        t += step
        k += 1
    return pd.DataFrame(rows, columns=SI.CANON_COLS)


def selftest():
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok)))
        print(("  ✓ " if ok else "  ✗ ") + name + (("  " + str(detail)) if detail and not ok else ""))

    base = qr_data.CONFIG
    cfg = make_spot_cfg(base, ["HD_A"], ["1h"])
    check("spot cfg:use_funding False / universe_gate False / 其餘同 CONFIG",
          cfg["use_funding"] is False and cfg["universe_gate"] is False and cfg["wf_mode"] == base["wf_mode"]
          and cfg["taker_fee"] == base["taker_fee"] and cfg["min_trades_oos"] == base["min_trades_oos"])
    check("spot cfg 不改到 CONFIG 本體", base["use_funding"] is True and base["symbols"] != ["HD_A"])
    prox = {"HD_A": dict(perp="SNDKUSDT"), "HD_B": dict(perp="XAUUSDT")}
    check("slip 映射:有列的永續 → 代理鍵;無列 → 不映射",
          spot_slip_table({"SNDKUSDT": 0.0005}, prox) == {"HD_A": 0.0005})

    def row(t=3.0, n=60, total=0.2, ci=True, status="VALID"):
        return dict(validation_status=status, oos=dict(tstat=t, n=n, total=total, ci_excludes_zero=ci))
    tbl = [("全過", row(), 2.5, True), ("t 未過 p95", row(t=2.0), 2.5, False), ("CI 含 0", row(ci=False), 2.5, False),
           ("總報酬 ≤ 0", row(total=-0.1), 2.5, False), ("n 不足", row(n=10), 2.5, False),
           ("INVALID", row(status="INVALID"), 2.5, False), ("null 未跑 → None", row(), None, None),
           ("null 未跑但 CI 含 0 → False", row(ci=False), None, False)]
    for nm, r, p95, want in tbl:
        check("gate_a %s" % nm, gate_a(r, p95, 20) is want, gate_a(r, p95, 20))

    def bad_gate(r, p95, m):
        o = r["oos"]
        return None if p95 is None else bool(r["validation_status"] == "VALID" and o["n"] >= m and o["total"] > 0 and o["tstat"] > p95)
    check("失敗注入:忽略 CI 的 gate_a 必被決策表抓到", any(bad_gate(r, p, 20) is not w for _, r, p, w in tbl))

    sp = dict(oos=dict(total=0.3))
    c1 = cross_check(sp, dict(validation_status="VALID", oos=dict(tstat=0.5, total=0.02, n=30)))
    c2 = cross_check(sp, dict(validation_status="VALID", oos=dict(tstat=-1.5, total=-0.1, n=30)))
    c3 = cross_check(sp, None)
    check("cross:同向 + 未顯著為負", c1["same_dir"] is True and c1["perp_not_neg"] is True)
    check("cross:反向 + 顯著為負", c2["same_dir"] is False and c2["perp_not_neg"] is False)
    check("cross:永續無列 → 全 None", all(v is None for v in c3.values()))

    g = gross_stats(dict(validation_status="VALID", slippage=base["slippage"], oos=dict(ev=-0.001, sd=0.01, n=100)), base)
    import qr_core as _qc
    c0 = _qc.trade_cost(base)
    check("gross_stats:毛 EV = 淨 EV + 來回成本、t 與成本比正確",
          g and abs(g["gross_ev"] - (-0.001 + c0)) < 1e-12 and abs(g["gross_t"] - (-0.001 + c0) / 0.001) < 1e-9
          and abs(g["cost_ratio"] - c0 / (-0.001 + c0)) < 1e-9, g)
    check("gross_stats:毛 EV ≤ 0 → 成本比 None;非 VALID → None",
          gross_stats(dict(validation_status="VALID", slippage=base["slippage"], oos=dict(ev=-0.01, sd=0.01, n=100)), base)["cost_ratio"] is None
          and gross_stats(dict(validation_status="INVALID", oos=dict(ev=0.0, sd=0.01, n=100)), base) is None)

    s = _syn_lane(3000, 5, skip_weekend=False)
    p_same = s.copy()
    p_shift = s.copy()
    p_shift["open_time"] = p_shift["open_time"] + 3_600_000
    p_shift["close_time"] = p_shift["close_time"] + 3_600_000
    check("lag_corr 同步 → best 0 且 r≈1", lag_corr(s, p_same)["best_lag"] == 0 and lag_corr(s, p_same)["corr"][0] > 0.999)
    check("lag_corr 平移 1h → best +1(會抓到時區錯位)", lag_corr(s, p_shift)["best_lag"] == 1, lag_corr(s, p_shift))
    check("price_ratio 同價 → 1.0", abs(price_ratio(s, p_same)["median"] - 1.0) < 1e-9)

    tmp = tempfile.mkdtemp(prefix="spot_proxy_")
    try:
        root = os.path.join(tmp, "intraday")
        cache = os.path.join(tmp, "perp")
        out = os.path.join(tmp, "out")
        os.makedirs(root)
        os.makedirs(cache)
        la = _syn_lane(4200, 11, trend=0.0015)
        lb = _syn_lane(4200, 12)
        la.to_csv(SI.intraday_path("HD_A", "1h", root), index=False)
        lb.to_csv(SI.intraday_path("HD_B", "1h", root), index=False)
        la.to_csv(os.path.join(cache, "kl_SNDKUSDT_1h_720d.csv"), index=False)
        sh = lb.copy()
        sh["open_time"] += 3_600_000
        sh["close_time"] += 3_600_000
        sh.to_csv(os.path.join(cache, "kl_XAUUSDT_1h_720d.csv"), index=False)
        perp_rows = [dict(symbol="SNDKUSDT", interval="1h", strategy="donchian", validation_status="VALID",
                          oos=dict(tstat=-2.0, total=-0.3, n=25))]
        pr = os.path.join(tmp, "perp_results.json")
        json.dump(perp_rows, open(pr, "w", encoding="utf-8"))
        strat = {k: qr_strategies.STRATEGIES[k] for k in ("donchian", "rsi2", "funding_fade")}
        logs = []
        res = run(names=["HD_A", "HD_B"], intervals=["1h"], workers=1, placebo_runs=2, seed=7, out_dir=out,
                  spot_root=root, perp_results=pr, perp_cache=cache, strategies=strat, proxies=prox, log=logs.append)
        rows = res["rows"]
        check("走查:2 代理 × 2 策略 = 4 列(funding_fade 對現貨不適用、不跑)",
              len(rows) == 4 and not any(r["strategy"] == "funding_fade" for r in rows), [r["strategy"] for r in rows])
        tab = qr_engine._load_slippage_table(dict(base))
        want_slip = {"HD_A": max(base["slippage"], tab.get("SNDKUSDT", base["slippage"])), "HD_B": base["slippage"]}
        check("每列 use_funding=False、1h 時間停損 = 48、滑價 = 對應永續的 tca 值(無列 → 全域)",
              all(r.get("use_funding") is False and r.get("max_hold_bars") == 48
                  and abs(r.get("slippage") - want_slip[r["symbol"]]) < 1e-12 for r in rows),
              [(r["symbol"], r.get("slippage")) for r in rows])
        check("每列帶 perp / years / wf 折資訊", all(r.get("perp") and r.get("years") and (r.get("wf") or {}).get("mode") == base["wf_mode"]
                                                   for r in rows if r.get("validation_status") == "VALID"))
        check("placebo 2 runs 已寫、p95 有值", res["null"] and res["null"]["n_runs"] == 2 and res["null"]["p95_max_t"] is not None)
        check("對齊:HD_A ✓、HD_B(平移 1h)✗", res["align"]["HD_A"]["ok"] is True and res["align"]["HD_B"]["ok"] is False,
              {k: v.get("ok") for k, v in res["align"].items()})
        ra = [r for r in rows if r["symbol"] == "HD_A" and r["strategy"] == "donchian"][0]
        check("永續對照接上(HD_A donchian ↔ SNDKUSDT 1h donchian,t −2 → 未顯著為負 ✗)",
              ra["cross"]["perp_t"] == -2.0 and ra["cross"]["perp_not_neg"] is False)
        check("輸出 5 檔齊、無 .tmp", all(os.path.exists(os.path.join(out, f)) for f in
                                        ("results_spot.json", "results_spot.csv", "alignment.json", "report.md", "placebo_null_spot.json"))
              and not [x for x in os.listdir(out) if ".tmp." in x])
        check("report 含閘門 A/B、對齊、扣成本前診斷段落",
              "閘門 A" in res["report"] and "對齊檢查" in res["report"] and "扣成本前診斷" in res["report"])
        n0 = load_null(os.path.join(out, "placebo_null_spot.json"), ["HD_A", "HD_B"], ["1h"], make_spot_cfg(base, ["HD_A", "HD_B"], ["1h"]))
        n1 = load_null(os.path.join(out, "placebo_null_spot.json"), ["HD_A"], ["1h"], make_spot_cfg(base, ["HD_A"], ["1h"]))
        check("load_null:同集合可用、集合不同 → None + 原因", n0[0] is not None and n1[0] is None and "不同" in n1[1])
        res2 = run(names=["HD_A", "HD_B"], intervals=["1h"], out_dir=out, spot_root=root, perp_results=pr, perp_cache=cache,
                   strategies=strat, proxies=prox, report_only=True, log=logs.append)
        check("--report-only 讀回同列數並沿用 null", len(res2["rows"]) == 4 and res2["null"] is not None)
        check("不碰永續研究產物(research_out/results.json / placebo_null.json 未被寫)",
              not os.path.exists(os.path.join(out, "results.json")) and not os.path.exists(os.path.join(out, "placebo_null.json")))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    n_ok = sum(1 for _, ok in results if ok)
    print("\nspot_proxy_research: %d/%d 通過" % (n_ok, len(results)))
    return 0 if n_ok == len(results) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="閘門 A:現貨代理長歷史走查 + 現貨 placebo + 永續對照(report-only)")
    ap.add_argument("--names", help="逗號分隔代理名(預設全部;見 spot_intraday.py --list)")
    ap.add_argument("--intervals", nargs="+", help="預設 = CONFIG.intervals")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--placebo-runs", type=int, default=0, help="> 0 → 另跑現貨 null(耗時)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--report-only", action="store_true", help="不重跑走查:讀 results_spot.json + null 重算判定/報告")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    names = [x.strip() for x in a.names.split(",")] if a.names else None
    if names:
        bad = [x for x in names if x not in SI.PROXIES]
        if bad:
            print("[錯誤] 未知代理:%s" % bad)
            return 1
    res = run(names=names, intervals=a.intervals, workers=a.workers, placebo_runs=a.placebo_runs, seed=a.seed,
              out_dir=a.out_dir, report_only=a.report_only)
    if res is None:
        return 1
    print("")
    print(res["report"])
    print("[寫出] %s" % a.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
