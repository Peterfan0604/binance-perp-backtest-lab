# -*- coding: utf-8 -*-
import hashlib
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from itertools import product

import numpy as np
import pandas as pd

from qr_data import (CONFIG, atr, fetch_klines, fetch_funding, fetch_oi, attach_funding_oi, INTERVAL_MS)
from qr_strategies import STRATEGIES, asset_class_of, applicable
import qr_core
import qr_stats
import qr_dataqa
from qr_core import split_entry_params as _split_entry_params


def make_fund_lookup(times_ms, rates):
    if times_ms is None or len(times_ms) == 0:
        return None
    ft = np.asarray(times_ms, dtype="int64")
    fr = np.asarray(rates, dtype=float)
    order = np.argsort(ft)
    ft, fr = ft[order], fr[order]
    csum = np.concatenate([[0.0], np.cumsum(fr)])

    def lookup(t0, t1):
        a = np.searchsorted(ft, t0, side="right")
        b = np.searchsorted(ft, t1, side="right")
        return float(csum[b] - csum[a])
    return lookup


def run_backtest(df, long_sig, short_sig, atr_arr, atr_mult, rr, cfg, fund_lookup, exitp=None):
    base = exitp or {"exit_mode": "fixed", "be_trigger": 0.0, "trail_k": 0.0}
    full = {"atr_mult": atr_mult, "rr": rr,
            "exit_mode": base["exit_mode"], "be_trigger": base["be_trigger"], "trail_k": base["trail_k"]}
    return qr_core.backtest(df, long_sig, short_sig, atr_arr, full, cfg, fund_lookup)


def max_drawdown(rets):
    r = np.asarray(rets, dtype=float)
    if len(r) == 0:
        return 0.0
    eq = np.concatenate([[0.0], np.cumsum(r)])
    peak = np.maximum.accumulate(eq)
    return float((peak - eq).max())


def metrics(rets, lcb_z=1.0):
    r = np.asarray(rets, dtype=float)
    n = len(r)
    if n == 0:
        return dict(n=0, wr=0, avg_w=0, avg_l=0, payoff=0, ev=0, total=0,
                    tstat=0, maxdd=0, pf=0, sharpe=0, sortino=0, calmar=0, sd=0.0, ev_lcb=0.0,
                    trade_sharpe=0, sum_trade_return_frac=0)
    wins = r[r > 0]
    losses = r[r <= 0]
    ev = float(r.mean())
    sd = float(r.std(ddof=1)) if n > 1 else 0.0
    maxdd = max_drawdown(r)
    avg_w = float(wins.mean()) if len(wins) else 0.0
    avg_l = float(losses.mean()) if len(losses) else 0.0
    lsum = float(losses.sum())
    if len(wins) and len(losses) and avg_l != 0:
        payoff = avg_w / abs(avg_l)
    else:
        payoff = float("inf") if len(losses) == 0 else 0.0
    total = float(r.sum())
    downside = r[r < 0]
    dsd = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
    se = (sd / math.sqrt(n)) if n > 0 else 0.0
    sharpe = (ev / sd) if sd > 0 else 0.0
    return dict(
        n=n, wr=len(wins) / n, avg_w=avg_w, avg_l=avg_l, payoff=payoff, ev=ev,
        total=total,
        tstat=(ev / se) if se > 0 else 0.0,
        maxdd=maxdd,
        pf=(float(wins.sum()) / abs(lsum)) if lsum != 0 else float("inf"),
        sharpe=sharpe,
        trade_sharpe=sharpe,
        sortino=(ev / dsd) if dsd > 0 else (float("inf") if ev > 0 else 0.0),
        calmar=(total / maxdd) if maxdd > 0 else (float("inf") if total > 0 else 0.0),
        sd=sd, ev_lcb=float(ev - float(lcb_z) * se),
        sum_trade_return_frac=total,
    )


def evaluate(df, fn, params, atr_arr, cfg, fund_lookup, exitp=None, return_rets=False):
    long_sig, short_sig = fn(df, **_split_entry_params(fn, params))
    rets = run_backtest(df, long_sig, short_sig, atr_arr,
                        params["atr_mult"], params["rr"], cfg, fund_lookup, exitp)
    m = metrics(rets, cfg.get("lcb_z", 1.0))
    return (m, rets) if return_rets else m


HARD_REJECT = {"FULL_SAMPLE_FIT", "INSUFFICIENT_OOS_TRADES", "NEGATIVE_OOS_TOTAL"}
def _n_univ(cfg=None):
    c = cfg if cfg is not None else CONFIG
    return max(1, len(c.get("symbols", [])) * len(c.get("intervals", [])))
N_UNIV = _n_univ()


def rankable(r):
    return not (set(r.get("rejection_reasons", [])) & HARD_REJECT)


def _assign_ranks(all_rows):
    order = sorted(range(len(all_rows)), key=lambda i: all_rows[i]["oos"]["total"], reverse=True)
    ranks = [None] * len(all_rows)
    k = 0
    for i in order:
        if rankable(all_rows[i]):
            k += 1
            ranks[i] = k
    return ranks


def _select_on_train(tr, atr_tr, fn, combos, exit_cands, cfg, fund_lookup, sel_key):
    best_p, best_x, best_m, best_xi = None, None, None, None
    train_grid = []
    for xi, ex in enumerate(exit_cands):
        row = []
        for p in combos:
            m = evaluate(tr, fn, p, atr_tr, cfg, fund_lookup, ex)
            row.append(m)
            if m["n"] >= cfg["min_trades_train"] and (best_m is None or m[sel_key] > best_m[sel_key]):
                best_p, best_x, best_m, best_xi = p, ex, m, xi
        train_grid.append(row)
    return best_p, best_x, best_m, best_xi, train_grid


def _wf_fold_bounds(split, n, folds):
    total = n - split
    edges = [split + (total * k) // folds for k in range(folds + 1)]
    return [[edges[k], edges[k + 1]] for k in range(folds)]


def _wf_resolve_folds(cfg, test_len):
    req = max(1, int(cfg.get("wf_folds", 4)))
    min_bars = max(1, int(cfg.get("wf_min_test_bars", 300)))
    return req, max(1, min(req, test_len // min_bars))


def _wf_validate(cfg):
    mode = cfg.get("wf_mode", "single")
    if mode not in ("single", "anchored"):
        raise ValueError(f"cfg['wf_mode'] 必須是 'single' 或 'anchored',收到 {mode!r}")
    for k in ("wf_folds", "wf_min_test_bars"):
        if k in cfg:
            v = cfg[k]
            try:
                iv = int(v)
            except (TypeError, ValueError):
                raise ValueError(f"cfg[{k!r}] 須為 ≥1 的整數,收到 {v!r}") from None
            if isinstance(v, bool) or iv < 1:
                raise ValueError(f"cfg[{k!r}] 須為 ≥1 的整數,收到 {v!r}")
    return mode


def _wf_describe(cfg):
    mode = cfg.get("wf_mode", "single")
    if mode == "single":
        return "walk-forward:wf_mode=single(單折一刀切 = R1 前行為;CONFIG wf_mode='anchored' 可顯式啟用多折)"
    req = max(1, int(cfg.get("wf_folds", 4)))
    mb = max(1, int(cfg.get("wf_min_test_bars", 300)))
    return (f"walk-forward:wf_mode=anchored wf_folds={req} wf_min_test_bars={mb}"
            f"(測試區 < {req * mb} 根自動減折,1 折 = 與 single 同義;每 lane 實際折數見標頭與 results.csv wf_folds 欄;"
            f"多折輸出的 params/oos/VALID 判定與 single 模式的既有 results 不可直接比較)")


def walkforward(df, name, spec, cfg, fund_lookup):
    fn = spec["fn"]
    grid = spec["grid"]
    combos = [dict(zip(grid.keys(), v)) for v in product(*grid.values())]
    if cfg.get("optimize_exit", False):
        exit_cands = qr_core.exit_candidates(cfg)
    else:
        exit_cands = [qr_core.default_exit(spec["family"], cfg.get("exit_trail", False),
                                           cfg.get("trail_be", 1.0), cfg.get("trail_k", 3.0))]
    atr_full = atr(df, 14).values
    split = int(len(df) * cfg["train_frac"])
    tr, te = df.iloc[:split].reset_index(drop=True), df.iloc[split:].reset_index(drop=True)
    atr_tr, atr_te = atr_full[:split], atr_full[split:]

    sel_key = "ev_lcb" if cfg.get("conservative_select", False) else "ev"
    wf_mode = _wf_validate(cfg)

    fold_params, fold_rets = [], []
    if wf_mode == "single":
        folds_req, folds = 1, 1
        bounds = [[split, len(df)]]
        best_p, best_x, best_m, best_xi, train_grid = _select_on_train(
            tr, atr_tr, fn, combos, exit_cands, cfg, fund_lookup, sel_key)
        folds_valid = 0 if best_p is None else 1
    else:
        folds_req, folds = _wf_resolve_folds(cfg, len(df) - split)
        bounds = _wf_fold_bounds(split, len(df), folds)
        best_p, best_x, best_m, best_xi = None, None, None, None
        train_grid = None
        folds_valid = 0
        for seg_start, seg_end in bounds:
            tr_k = df.iloc[:seg_start].reset_index(drop=True)
            te_k = df.iloc[seg_start:seg_end].reset_index(drop=True)
            bp, bx, bm, bxi, tg = _select_on_train(
                tr_k, atr_full[:seg_start], fn, combos, exit_cands, cfg, fund_lookup, sel_key)
            if train_grid is None:
                train_grid = tg
            if bp is None:
                fold_params.append(dict(params=None, exit_mode=None, oos_n=0, oos_total=None, skipped=True))
                continue
            ok, rk = evaluate(te_k, fn, bp, atr_full[seg_start:seg_end], cfg, fund_lookup, bx, return_rets=True)
            fold_params.append(dict(params=bp, exit_mode=bx["exit_mode"], oos_n=ok["n"], oos_total=ok["total"]))
            fold_rets.extend(list(rk))
            folds_valid += 1
            best_p, best_x, best_m, best_xi = bp, bx, bm, bxi
    full_sample_fit = False
    if best_p is None:
        full_sample_fit = True
        for ex in exit_cands:
            for p in combos:
                m = evaluate(df, fn, p, atr_full, cfg, fund_lookup, ex)
                if best_m is None or m[sel_key] > best_m[sel_key]:
                    best_p, best_x, best_m = p, ex, m
        if best_p is None:
            return None
        oos, oos_rets = evaluate(df, fn, best_p, atr_full, cfg, fund_lookup, best_x, return_rets=True)
        note = "樣本不足(全段擬合,慎)"
    elif wf_mode == "single":
        oos, oos_rets = evaluate(te, fn, best_p, atr_te, cfg, fund_lookup, best_x, return_rets=True)
        note = "walk-forward OOS"
        fold_params.append(dict(params=best_p, exit_mode=best_x["exit_mode"], oos_n=oos["n"], oos_total=oos["total"]))
    else:
        oos_rets = fold_rets
        oos = metrics(oos_rets, cfg.get("lcb_z", 1.0))
        note = f"walk-forward OOS (anchored {folds_valid}/{folds} folds)"
    oos["ci_excludes_zero"] = bool(qr_stats.bootstrap_ci(oos_rets)["ev_ci_excludes_zero"])
    if wf_mode == "anchored" and folds_valid:
        _same = sum(1 for fp in fold_params if not fp.get("skipped")
                    and fp["params"] == best_p and fp["exit_mode"] == best_x["exit_mode"])
        param_stability = _same / folds_valid
    else:
        param_stability = None
    wf = dict(mode=wf_mode, folds_requested=folds_req, folds=folds, folds_valid=folds_valid,
              fold_bounds=bounds, fold_params=fold_params, param_stability=param_stability)

    _rob_df, _rob_atr = (tr, atr_tr) if not full_sample_fit else (df, atr_full)
    pos, tot = 0, 0
    for p in combos:
        m = evaluate(_rob_df, fn, p, _rob_atr, cfg, fund_lookup, best_x)
        if m["n"] >= cfg["min_trades_train"]:
            tot += 1
            pos += int(m["ev"] > 0)
    robust = (pos / tot) if tot else 0.0
    n_trials = len(combos) * len(exit_cands)
    t_thr = math.sqrt(2 * math.log(n_trials)) if n_trials > 1 else 0.0
    mt_pass = bool(oos["tstat"] > t_thr)
    _nu = _n_univ(cfg)
    t_thr_univ = math.sqrt(2 * math.log(n_trials * _nu)) if n_trials * _nu > 1 else 0.0
    mt_pass_universe = bool(oos["tstat"] > t_thr_univ)
    validation_status = "INVALID" if full_sample_fit else "VALID"
    reasons = []
    if full_sample_fit:
        reasons.append("FULL_SAMPLE_FIT")
    if oos["n"] < cfg["min_trades_oos"]:
        reasons.append("INSUFFICIENT_OOS_TRADES")
    if oos["total"] <= 0:
        reasons.append("NEGATIVE_OOS_TOTAL")
    if not mt_pass:
        reasons.append("MT_FAIL")
    pick_plateau = None
    try:
        if (not full_sample_fit) and best_xi is not None and best_p in combos:
            train_evs = [mm["ev"] for mm in train_grid[best_xi]]
            pick_plateau = qr_stats.neighborhood_robustness(combos, train_evs, combos.index(best_p))
    except Exception:
        pick_plateau = None
    plateau_ok = (bool(pick_plateau["frac_pos_neighbors"] >= 0.5) if pick_plateau else None)
    return dict(strategy=name, family=spec["family"], params=best_p, exit=best_x,
                train=best_m, oos=oos, robust=robust, n_combos=len(combos),
                n_trials=n_trials, mt_t_threshold=round(t_thr, 2),
                mt_pass=mt_pass, mt_t_universe=round(t_thr_univ, 2), mt_pass_universe=mt_pass_universe,
                plateau_ok=plateau_ok, oos_ci_excludes_zero=oos.get("ci_excludes_zero"),
                validation_status=validation_status,
                rejection_reasons=reasons, pick_plateau=pick_plateau, note=note, wf=wf)


def fmt_params(p):
    return " ".join(f"{k}={v}" for k, v in p.items())


def _dw(s):
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in str(s))


def _lj(s, n):
    return str(s) + " " * max(0, n - _dw(s))


def _rj(s, n):
    return " " * max(0, n - _dw(s)) + str(s)


_COLS = [("策略", 15, _lj), ("家族", 10, _lj), ("OOS筆", 7, _rj), ("勝率", 8, _rj),
         ("投報率", 10, _rj), ("每筆EV", 10, _rj), ("t值", 7, _rj), ("盈虧比", 8, _rj), ("穩健%", 8, _rj)]
_LINEW = 2 + sum(w for _, w, _ in _COLS)


def print_block(title, rows, min_oos):
    print("\n" + "=" * _LINEW)
    print(title)
    print("=" * _LINEW)
    print(_lj("", 2) + "".join(fn(h, w) for h, w, fn in _COLS))
    print("-" * _LINEW)
    for r in rows:
        o = r["oos"]
        flag = "* " if (o["total"] > 0 and o["n"] >= min_oos and r.get("validation_status") != "INVALID") else "  "
        payoff = o["payoff"] if math.isfinite(o["payoff"]) else 9.99
        cells = [str(r["strategy"]), str(r["family"]), o["n"], f"{o['wr']*100:.1f}%",
                 f"{o['total']*100:+.1f}%", f"{o['ev']*100:+.3f}%", f"{o['tstat']:.2f}",
                 f"{payoff:.2f}", f"{r['robust']*100:.0f}%"]
        print(_lj(flag, 2) + "".join(fn(c, w) for c, (_, w, fn) in zip(cells, _COLS)))


def _jsonable(r):
    def clean(m):
        return {k: (None if (isinstance(v, float) and not math.isfinite(v)) else v) for k, v in m.items()}
    invalid = r.get("validation_status") == "INVALID"

    def wf_clean(wf):
        if not isinstance(wf, dict):
            return None
        out = dict(wf)
        out["fold_params"] = [clean(fp) for fp in (wf.get("fold_params") or [])]
        return out
    return dict(symbol=r["symbol"], interval=r["interval"], strategy=r["strategy"],
                family=r["family"], params=r["params"], exit=r.get("exit", {}), robust=r["robust"],
                validation_status=r.get("validation_status"), rejection_reasons=r.get("rejection_reasons", []),
                pick_plateau=r.get("pick_plateau"),
                n_trials=r.get("n_trials"), mt_pass=r.get("mt_pass"), mt_t_threshold=r.get("mt_t_threshold"),
                mt_pass_universe=r.get("mt_pass_universe"), mt_t_universe=r.get("mt_t_universe"),
                note=r["note"], train=clean(r["train"]),
                oos=(None if invalid else clean(r["oos"])),
                insample_=(clean(r["oos"]) if invalid else None),
                wf=wf_clean(r.get("wf")),
                history_days=r.get("history_days"), med_hourly_usdt_vol=r.get("med_hourly_usdt_vol"),
                liquidity_tier=r.get("liquidity_tier"), max_hold_bars=r.get("max_hold_bars"),
                placebo_p95_max_t=r.get("placebo_p95_max_t"), placebo_pass=r.get("placebo_pass"),
                hypothesis=r.get("hypothesis"), expected_regime=r.get("expected_regime"),
                failure_regime=r.get("failure_regime"), asset_class=r.get("asset_class"))


def _pause_between_phases(cfg):
    if cfg.get("no_pause"):
        print(">>> --no-pause:略過暫停,直接進入回測運算。")
        return
    if not sys.stdin or not sys.stdin.isatty():
        print(">>> (非互動環境:略過暫停,直接進入回測運算。)")
        return
    try:
        input(">>> 資料已抓完;階段 2 為離線運算,可【開回 live bot】。按 Enter 開始回測(Ctrl-C 取消)...")
    except (EOFError, KeyboardInterrupt):
        print("\n>>> (略過暫停,繼續回測運算。)")


def _fmt_dur(sec):
    sec = int(max(0, sec))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if not n:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _progress(tag, done, total, t0, durs=None):
    frac = (done / total) if total else 1.0
    el = time.time() - t0
    w = 22
    fill = min(w, int(round(w * frac)))
    bar = "#" * fill + "-" * (w - fill)
    remaining = total - done
    if remaining <= 0:
        eta = "0s"
    elif durs and len(durs) >= 4:
        eta = _fmt_dur(_median(durs[-12:]) * remaining)
    else:
        eta = "—"
    return f"[{tag}] {bar} {done}/{total} {frac * 100:4.1f}% | 已花 {_fmt_dur(el)} | 估剩 {eta}"


def _fetch_serial(cfg, combos):
    store, ok = {}, 0
    _tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
    t0_fetch = time.time()
    _prev, _durs = t0_fetch, []
    for k, (symbol, interval) in enumerate(combos, 1):
        try:
            kl = fetch_klines(symbol, interval, cfg["lookback_days"], cfg["cache_dir"])
        except Exception as e:
            print(f"\n  [跳過] {symbol} {interval} K線抓取失敗:{e}")
            continue
        ft, fr = (fetch_funding(symbol, cfg["lookback_days"], cfg["cache_dir"])
                  if cfg["use_funding"] else (None, None))
        oi = fetch_oi(symbol, interval, cfg["lookback_days"], cfg["cache_dir"])
        store[(symbol, interval)] = (kl, ft, fr, oi)
        ok += 1
        _t = time.time(); _durs.append(_t - _prev); _prev = _t
        _line = _progress("抓資料", k, len(combos), t0_fetch, _durs) + f" | {symbol} {interval}"
        if _tty:
            sys.stdout.write("\r" + _line + " " * 4)
            sys.stdout.flush()
        elif k % 20 == 0 or k == len(combos):
            print(_line)
    if _tty:
        sys.stdout.write("\n")
        sys.stdout.flush()
    return store, ok


def _fetch_parallel(cfg, combos, workers):
    import threading as _th
    import concurrent.futures as _cf
    import qr_data as _qd
    _qd.set_rate_gate(cfg.get("fetch_rate_per_sec", 20.0), cfg.get("fetch_burst", 40.0))
    _tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
    store, ok = {}, 0
    total = len(combos)
    t0 = time.time()
    lock = _th.Lock()
    st = {"done": 0, "prev": t0, "durs": []}
    try:
        syms = list(dict.fromkeys(s for s, _ in combos))
        if cfg["use_funding"]:
            fund_map = {}
            _fund_fail = set()
            with _cf.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(fetch_funding, s, cfg["lookback_days"], cfg["cache_dir"]): s for s in syms}
                for fut in _cf.as_completed(futs):
                    s = futs[fut]
                    try:
                        fund_map[s] = fut.result()
                    except Exception as e:
                        _fund_fail.add(s)
                        print(f"\n  [跳過] {s} 資金費抓取失敗:{e}")
        else:
            fund_map = {s: (None, None) for s in syms}
            _fund_fail = set()

        def _work(sym, itv):
            if sym in _fund_fail:
                raise RuntimeError(f"funding fetch failed for {sym} (skipped)")
            kl = fetch_klines(sym, itv, cfg["lookback_days"], cfg["cache_dir"])
            oi = fetch_oi(sym, itv, cfg["lookback_days"], cfg["cache_dir"])
            ft, fr = fund_map.get(sym, (None, None))
            return (kl, ft, fr, oi)

        with _cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_work, s, i): (s, i) for (s, i) in combos}
            for fut in _cf.as_completed(futs):
                key = futs[fut]
                try:
                    val = fut.result()
                except Exception as e:
                    print(f"\n  [跳過] {key[0]} {key[1]} K線抓取失敗:{e}")
                    val = None
                with lock:
                    if val is not None:
                        store[key] = val
                        ok += 1
                    st["done"] += 1
                    _t = time.time(); st["durs"].append(_t - st["prev"]); st["prev"] = _t
                    _line = _progress("抓資料(平行%d)" % workers, st["done"], total, t0, st["durs"]) + f" | {key[0]} {key[1]}"
                    if _tty:
                        sys.stdout.write("\r" + _line + " " * 4)
                        sys.stdout.flush()
                    elif st["done"] % 20 == 0 or st["done"] == total:
                        print(_line)
        if _tty:
            sys.stdout.write("\n")
            sys.stdout.flush()
    finally:
        _qd.set_rate_gate(None, None)
    return store, ok


def _load_slippage_table(cfg):
    path = os.path.join(cfg["out_dir"], "tca_cost_table.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            tab = json.load(f)
        base = float(cfg["slippage"])
        out = {}
        for sym, row in (tab.get("symbols") or {}).items():
            v = row.get("slippage")
            if v is not None:
                out[sym] = max(base, float(v))
        if out:
            print(f">>> DD-10 per-symbol 滑點表生效:{len(out)} symbols(tca_cost_table.json;"
                  f"未列 symbol 用全域 {base:g};覆蓋僅向保守方向)。")
        return out
    except Exception as e:
        print(f">>> [警告] tca_cost_table.json 讀取失敗({e})→ 全部退回全域 slippage {cfg['slippage']:g}。")
        return {}


def _thr(cfg, key):
    v = cfg.get(key)
    return None if v is None else float(v)


def universe_gate(df, symbol, interval, cfg):
    min_days = _thr(cfg, "min_history_days")
    min_vol = _thr(cfg, "min_hourly_usdt_vol")
    thin = _thr(cfg, "thin_liquidity_usdt")
    step = INTERVAL_MS.get(interval)
    n = 0 if df is None else len(df)
    history_days = 0.0
    try:
        if n >= 2 and "open_time" in df.columns:
            t = pd.to_numeric(df["open_time"], errors="coerce")
            history_days = float((int(t.iloc[-1]) - int(t.iloc[0])) / 86_400_000.0)
        elif n >= 2 and step:
            history_days = float(n * step / 86_400_000.0)
    except Exception:
        history_days = 0.0
    med_hourly = None
    try:
        if n and step and "volume" in df.columns and "close" in df.columns:
            bars_30d = max(1, int(round(30 * 86_400_000 / step)))
            tail = df.iloc[-bars_30d:]
            notional = (pd.to_numeric(tail["close"], errors="coerce") * pd.to_numeric(tail["volume"], errors="coerce")).dropna()
            if len(notional):
                med_hourly = float(notional.median()) * (3_600_000.0 / step)
    except Exception:
        med_hourly = None
    reasons = []
    if min_days is not None and history_days < min_days:
        reasons.append(f"歷史 {history_days:.1f} 天 < min_history_days {min_days:g}")
    if min_vol is not None:
        if med_hourly is None:
            reasons.append("無法計算近 30 天每小時中位成交額(volume 缺/全 NaN/未知週期)→ fail-closed")
        elif med_hourly < min_vol:
            reasons.append(f"每小時中位成交額 {med_hourly:,.0f} USDT < min_hourly_usdt_vol {min_vol:,.0f}")
    skip = bool(reasons)
    tier = "liquid"
    if thin is not None and med_hourly is not None and med_hourly < thin:
        tier = "thin"
    warn = (tier == "thin") and not skip
    if skip:
        msg = f"{symbol} {interval} " + ";".join(reasons) + "(universe_gate 剔除)"
    elif warn:
        msg = (f"{symbol} {interval} 每小時中位成交額 {med_hourly:,.0f} USDT < thin_liquidity_usdt {thin:,.0f} "
               f"→ liquidity_tier=thin(照跑;上線前必須實測滑價,tca_slippage)")
    else:
        msg = None
    return dict(skip=skip, warn=warn, history_days=history_days, med_hourly_usdt_vol=med_hourly,
                liquidity_tier=tier, msg=msg, reasons=reasons)


def _resolve_max_hold(cfg, interval):
    tab = cfg.get("max_hold_bars_by_interval")
    if isinstance(tab, dict) and interval in tab and tab[interval] is not None:
        return int(tab[interval])
    return cfg["max_hold_bars"]


def lane_cfg(cfg, symbol, interval, slip_table=None):
    out = cfg
    if slip_table and symbol in slip_table:
        out = dict(out, slippage=slip_table[symbol])
    mh = _resolve_max_hold(out, interval)
    if mh != out["max_hold_bars"]:
        out = dict(out, max_hold_bars=mh)
    return out


def eligible_strategies(cfg, symbol, strategies=None):
    strategies = STRATEGIES if strategies is None else strategies
    if cfg.get("all_strategies", False):
        return dict(strategies), []
    out, skipped = {}, []
    for name, spec in strategies.items():
        if applicable(name, symbol, spec):
            out[name] = spec
        else:
            skipped.append(name)
    return out, skipped


def _universe_validate(cfg):
    mode = cfg.get("universe_mode", "dynamic")
    if mode not in ("static", "dynamic"):
        raise ValueError(f"cfg['universe_mode'] 必須是 'static' 或 'dynamic',收到 {mode!r}")
    for k in ("min_history_days", "min_hourly_usdt_vol", "thin_liquidity_usdt"):
        if k in cfg and cfg[k] is not None:
            v = cfg[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"cfg[{k!r}] 須為 ≥0 的數,收到 {v!r}")
    if "max_hold_bars_by_interval" in cfg and cfg["max_hold_bars_by_interval"] is not None:
        tab = cfg["max_hold_bars_by_interval"]
        if not isinstance(tab, dict):
            raise ValueError(f"cfg['max_hold_bars_by_interval'] 須為 dict,收到 {type(tab).__name__}")
        for iv, v in tab.items():
            if v is None:
                continue
            try:
                iv_int = int(v)
            except (TypeError, ValueError):
                raise ValueError(f"cfg['max_hold_bars_by_interval'][{iv!r}] 須為 ≥1 的整數,收到 {v!r}") from None
            if isinstance(v, bool) or iv_int < 1:
                raise ValueError(f"cfg['max_hold_bars_by_interval'][{iv!r}] 須為 ≥1 的整數,收到 {v!r}")


def _universe_describe(cfg):
    gate = cfg.get("universe_gate", True)
    return (f"universe:mode={cfg.get('universe_mode', 'dynamic')} symbols={list(cfg.get('symbols', []))} "
            f"intervals={list(cfg.get('intervals', []))} | universe_gate={'ON' if gate else 'OFF(--no-universe-gate)'}"
            f"(min_history_days={cfg.get('min_history_days')} min_hourly_usdt_vol={cfg.get('min_hourly_usdt_vol')} "
            f"thin<{cfg.get('thin_liquidity_usdt')}) | applicability={'OFF(--all-strategies)' if cfg.get('all_strategies') else 'ON'} "
            f"| max_hold_bars_by_interval={cfg.get('max_hold_bars_by_interval')}(fallback {cfg.get('max_hold_bars')})")


PLACEBO_FP_KEYS = ("wf_mode", "wf_folds", "train_frac", "min_trades_train", "min_trades_oos", "optimize_exit",
                   "taker_fee", "slippage", "max_hold_bars", "conservative_select", "lcb_z")


def _cfg_fingerprint(cfg):
    return {k: cfg.get(k) for k in PLACEBO_FP_KEYS}


def _fp_equal(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-12
    return a == b


def _placebo_check(pl, cfg, strategies=None):
    if not isinstance(pl, dict):
        return False, f"placebo_null.json 不是 JSON 物件({type(pl).__name__})"
    if pl.get("schema") != 1:
        return False, f"schema={pl.get('schema')!r} ≠ 1"
    p95 = pl.get("p95_max_t")
    if p95 is None:
        return False, "p95_max_t=None(placebo 全部 run 都沒有 VALID 列,null 分佈不可用)"
    if isinstance(p95, bool) or not isinstance(p95, (int, float)) or not math.isfinite(p95):
        return False, "p95_max_t 非有限數"
    u = pl.get("universe") or {}
    if set(u.get("symbols") or []) != set(cfg.get("symbols") or []):
        return False, f"universe.symbols 不符(placebo={sorted(u.get('symbols') or [])} cfg={sorted(cfg.get('symbols') or [])})"
    if set(u.get("intervals") or []) != set(cfg.get("intervals") or []):
        return False, f"universe.intervals 不符(placebo={sorted(u.get('intervals') or [])} cfg={sorted(cfg.get('intervals') or [])})"
    fp = pl.get("cfg_fingerprint")
    if not isinstance(fp, dict):
        return False, "cfg_fingerprint 缺"
    mine = _cfg_fingerprint(cfg)
    for k in PLACEBO_FP_KEYS:
        if k not in fp:
            return False, f"cfg_fingerprint 缺 {k}"
        a, b = fp[k], mine[k]
        if k == "wf_mode":
            a, b = (a or "single"), (b or "single")
        if not _fp_equal(a, b):
            return False, f"cfg_fingerprint.{k}:placebo={a!r} ≠ cfg={b!r}"
    if "all_strategies" in pl:
        a, b = bool(pl.get("all_strategies")), bool(cfg.get("all_strategies", False))
        if a != b:
            return False, f"all_strategies:placebo={a} ≠ cfg={b}(null 的檢定家族與本次跑的策略數不同)"
    if "universe_gate" in pl:
        a, b = (pl.get("universe_gate") is not False), (cfg.get("universe_gate") is not False)
        if a != b:
            return False, f"universe_gate:placebo={'ON' if a else 'OFF'} ≠ cfg={'ON' if b else 'OFF'}(進 null 的 lane 集合與本次不同)"
    if "max_hold_bars_by_interval_used" in pl:
        theirs = pl.get("max_hold_bars_by_interval_used")
        if not isinstance(theirs, dict):
            return False, f"max_hold_bars_by_interval_used 非 dict({type(theirs).__name__})"
        try:
            mine = {str(iv): _resolve_max_hold(cfg, iv) for iv in (cfg.get("intervals") or [])}
        except Exception as e:
            return False, f"本次 cfg 無法解析 max_hold_bars_by_interval({type(e).__name__}: {e})"
        for iv, v in mine.items():
            if iv not in theirs:
                return False, f"max_hold_bars_by_interval_used 缺 {iv}(placebo={theirs} cfg={mine})"
            if isinstance(theirs[iv], bool) or not _fp_equal(theirs[iv], v):
                return False, f"max_hold_bars_by_interval_used[{iv}]:placebo={theirs[iv]!r} ≠ cfg={v}(null 的持倉期與本次不同)"
    if "use_funding" in pl:
        a, b = bool(pl.get("use_funding")), bool(cfg.get("use_funding", True))
        if a != b:
            return False, f"use_funding:placebo={a} ≠ cfg={b}(成本模型不同,null 不是被比較統計量的 null)"
    if "strategies" in pl:
        names = pl.get("strategies")
        if not isinstance(names, (list, tuple)):
            return False, f"strategies 非 list({type(names).__name__})"
        mine_s = set(STRATEGIES if strategies is None else strategies)
        if set(map(str, names)) != mine_s:
            return False, (f"strategies 集合不符(placebo 少跑 {sorted(mine_s - set(map(str, names)))} "
                           f"多跑 {sorted(set(map(str, names)) - mine_s)})→ null 的檢定家族 ≠ 本次")
    return True, "ok"


def _placebo_power_warning(pl):
    nv, nr = pl.get("n_runs_valid"), pl.get("n_runs")
    if isinstance(nv, bool) or not isinstance(nv, int):
        return ""
    if nv < 20 or (isinstance(nr, int) and not isinstance(nr, bool) and nr > 0 and nv < 0.5 * nr):
        return (f" ⚠ n_runs_valid={nv}/{nr} 太少(< 20 或 < 50%):p95_max_t 幾乎等於觀察到的最大值,"
                f"閘的統計力不足(仍生效;建議加大 --runs 或檢查 lane_errors)")
    return ""


def _load_placebo(cfg, path=None, strategies=None):
    path = path or os.path.join(cfg["out_dir"], "placebo_null.json")
    try:
        if not os.path.exists(path):
            return None, "⚠ 未跑 placebo_gate.py,無法評估偽發現率(找不到 research_out/placebo_null.json)→ placebo_pass 全列 None", None
        try:
            with open(path, encoding="utf-8") as f:
                pl = json.load(f)
        except Exception as e:
            return None, f"⚠ placebo_null.json 讀取失敗({type(e).__name__}: {e})→ placebo_pass 全列 None", None
        if not isinstance(pl, dict):
            return None, f"⚠ placebo_null.json 不是 JSON 物件({type(pl).__name__})→ placebo_pass 全列 None;請重跑 placebo_gate.py", None
        ok, why = _placebo_check(pl, cfg, strategies)
        if not ok:
            if pl.get("p95_max_t") is None:
                return None, f"⚠ placebo_null.json 無可用 null 分佈({why})→ placebo_pass 全列 None", pl
            return None, f"⚠ placebo_null.json 與本次 run 不符({why})→ placebo_pass 全列 None;請對本 universe/cfg 重跑 placebo_gate.py", pl
        p95 = float(pl["p95_max_t"])
        return p95, (f"placebo_null.json 生效:p95_max_t={p95:.3f} p99_max_t={pl.get('p99_max_t')} n_runs={pl.get('n_runs')} "
                     f"n_runs_valid={pl.get('n_runs_valid')} generated_utc={pl.get('generated_utc')}" + _placebo_power_warning(pl)), pl
    except Exception as e:
        return None, f"⚠ placebo_null.json 處理失敗({type(e).__name__}: {e})→ placebo_pass 全列 None", None


def _placebo_eligible(r):
    return (r.get("validation_status") == "VALID"
            and "INSUFFICIENT_OOS_TRADES" not in (r.get("rejection_reasons") or []))


def _placebo_pass(r, p95):
    if p95 is None:
        return None
    try:
        if r.get("validation_status") != "VALID":
            return False
        if not _placebo_eligible(r):
            return None
        return bool(float(r["oos"]["tstat"]) > float(p95))
    except Exception:
        return False


def _backup_prev_results(out_dir):
    src_p = os.path.join(out_dir, "results.json")
    dst = os.path.join(out_dir, "results_prev.json")
    if not os.path.exists(src_p):
        return False
    tmp = dst + ".tmp.%d" % os.getpid()
    try:
        shutil.copyfile(src_p, tmp)
        os.replace(tmp, dst)
        return True
    except Exception as e:
        print(f">>> [警告] results_prev.json 備份失敗({type(e).__name__}: {e})")
        return False
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _append_run_record(out_dir, rec):
    path = os.path.join(out_dir, "research_runs.jsonl")
    line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
    try:
        need_nl = False
        if os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                need_nl = f.read(1) != b"\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(("\n" if need_nl else "") + line)
            f.flush()
            os.fsync(f.fileno())
        return True
    except Exception as e:
        print(f">>> [警告] research_runs.jsonl 寫入失敗({type(e).__name__}: {e})")
        return False


def prepare_lane_df(kl, ft, fr, oi, symbol, interval, cfg):
    kqa = qr_dataqa.check_klines(kl, interval)
    if kqa["severity"] == "FAIL":
        return None, None, dict(skip=True, warn=False, code="DATA_DEGRADED", universe=None,
                                msg=f"{symbol} {interval} K 線 QA={kqa['code']}:{kqa.get('detail', '')}")
    warn = (kqa["severity"] == "WARN")
    ug = universe_gate(kl, symbol, interval, cfg)
    if ug["skip"] and cfg.get("universe_gate", True):
        return None, None, dict(skip=True, warn=warn, code="UNIVERSE_GATE", universe=ug, msg=ug["msg"])
    if ft is not None and len(ft) > 0 and cfg["use_funding"]:
        fqa = qr_dataqa.check_funding(pd.DataFrame({"fundingTime": ft, "fundingRate": fr}))
        if fqa["severity"] == "FAIL":
            return None, None, dict(skip=True, warn=warn, code="DATA_DEGRADED", universe=ug,
                                    msg=f"{symbol} funding QA={fqa['code']}")
    df = attach_funding_oi(kl, ft, fr, oi)
    fund_lookup = make_fund_lookup(ft, fr) if cfg["use_funding"] else None
    return df, fund_lookup, dict(skip=False, warn=warn, code=None, universe=ug, msg=None)


def run_live(cfg):
    _wf_validate(cfg)
    _universe_validate(cfg)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    slip_table = _load_slippage_table(cfg)
    combos = [(s, i) for s in cfg["symbols"] for i in cfg["intervals"]]
    print(">>> " + _wf_describe(cfg))
    print(">>> " + _universe_describe(cfg))

    print("\n" + "=" * 66)
    print(f"階段 1/2:抓取資料 — {len(combos)} 組(symbol×interval);唯一需連網的階段")
    print("=" * 66)
    if int(cfg.get("fetch_workers", 1) or 1) > 1:
        store, ok = _fetch_parallel(cfg, combos, int(cfg["fetch_workers"]))
    else:
        store, ok = _fetch_serial(cfg, combos)
    print(f"階段 1/2 完成:{ok}/{len(combos)} 組資料就緒(已存快取)。")

    _pause_between_phases(cfg)

    print("\n" + "=" * 66)
    print("階段 2/2:回測運算(離線,不需網路)")
    print("=" * 66)
    all_rows = []
    todo = [(s, i) for (s, i) in combos if store.get((s, i)) is not None]
    t0_compute = time.time()
    _prev2, _durs2 = t0_compute, []
    _qa_skip, _qa_warn = 0, 0
    _ug_skip, _ug_thin, _ug_off_would_skip = 0, 0, 0
    _na_skip = 0
    _gate_on = bool(cfg.get("universe_gate", True))
    _all_strats = bool(cfg.get("all_strategies", False))
    for j, (symbol, interval) in enumerate(todo, 1):
        kl, ft, fr, oi = store[(symbol, interval)]
        df, fund_lookup, _qa = prepare_lane_df(kl, ft, fr, oi, symbol, interval, cfg)
        if _qa["warn"]:
            _qa_warn += 1
        _ug = _qa.get("universe")
        if _qa["skip"]:
            if _qa.get("code") == "UNIVERSE_GATE":
                print(f"\n  [UNIVERSE_GATE] {_qa['msg']} → 跳過回測")
                _ug_skip += 1
            else:
                print(f"\n  [DATA_DEGRADED] {_qa['msg']} → 跳過回測")
                _qa_skip += 1
            continue
        if _ug and _ug.get("skip") and not _gate_on:
            print(f"\n  [UNIVERSE_GATE] (已停用,本應剔除){_ug['msg']} → 照跑")
            _ug_off_would_skip += 1
        elif _ug and _ug.get("warn"):
            print(f"\n  [UNIVERSE_GATE] WARN {_ug['msg']}")
            _ug_thin += 1
        cfg_sym = lane_cfg(cfg, symbol, interval, slip_table)
        _slip_note = (f" | slip={slip_table[symbol]*1e4:.1f}bps(實測)" if symbol in slip_table else "")
        _mh = cfg_sym["max_hold_bars"]
        fcov = float(np.isfinite(df["funding"]).mean()) if "funding" in df else 0.0
        if cfg_sym.get("wf_mode", "single") == "anchored":
            _wf_req, _wf_k = _wf_resolve_folds(cfg_sym, len(df) - int(len(df) * cfg_sym["train_frac"]))
            _wf_note = f" | wf anchored {_wf_k}/{_wf_req}折"
        else:
            _wf_note = " | wf single"
        _acls = asset_class_of(symbol)
        _ug_note = (f" | {_ug['liquidity_tier']} {_ug['history_days']:.0f}d" if _ug else "")
        print("\n" + _progress("回測", j, len(todo), t0_compute, _durs2))
        print(f"###### {symbol} {interval} — K線 {len(df)} 根 | 資金費覆蓋 {fcov*100:.0f}% | "
              f"OI覆蓋 {float(df['oi'].notna().mean())*100:.0f}%{_slip_note}{_wf_note} | max_hold {_mh}根 | {_acls}{_ug_note} ######")
        bh = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
        print(f"  買進持有(Buy&Hold)期間報酬:{bh:+.1f}%")

        rows = []
        _elig, _ = eligible_strategies(cfg_sym, symbol, STRATEGIES)
        for name, spec in STRATEGIES.items():
            if name not in _elig:
                print(f"    [NOT_APPLICABLE] {name}({spec.get('family')}) × {symbol}[{_acls}]:"
                      f"asset_classes={list(spec.get('asset_classes') or [])} → 跳過不跑")
                _na_skip += 1
                continue
            try:
                res = walkforward(df, name, spec, cfg_sym, fund_lookup)
            except Exception as e:
                print(f"    {name} 失敗:{type(e).__name__} {e}")
                res = None
            if res:
                res["symbol"], res["interval"] = symbol, interval
                res["slippage_used"] = cfg_sym["slippage"]
                res["max_hold_bars"] = int(cfg_sym["max_hold_bars"])
                res["asset_class"] = _acls
                for _k in ("hypothesis", "expected_regime", "failure_regime"):
                    res[_k] = spec.get(_k)
                res["history_days"] = (float(_ug["history_days"]) if _ug and _ug.get("history_days") is not None else None)
                res["med_hourly_usdt_vol"] = (float(_ug["med_hourly_usdt_vol"]) if _ug and _ug.get("med_hourly_usdt_vol") is not None else None)
                res["liquidity_tier"] = (_ug.get("liquidity_tier") if _ug else None)
                rows.append(res)
        rows.sort(key=lambda r: (r["oos"]["n"] >= cfg["min_trades_oos"], r["oos"]["total"]),
                  reverse=True)
        print_block(f"{symbol} {interval} — 策略排行(依投報率/OOS累積報酬)", rows, cfg["min_trades_oos"])
        all_rows += rows
        _t2 = time.time(); _durs2.append(_t2 - _prev2); _prev2 = _t2

    if _qa_skip:
        print(f"\n⚠ DD-5 品質閘:剔除 {_qa_skip} 組 FAIL 快取(不以壞資料回測);WARN {_qa_warn} 組(繼續但已計數)。")
    if _ug_skip or _ug_thin or _ug_off_would_skip:
        print(f"\n⚠ universe 閘(2026-09-25):剔除 {_ug_skip} 組(歷史 < {cfg.get('min_history_days')} 天 或 每小時中位成交額 "
              f"< {cfg.get('min_hourly_usdt_vol')} USDT);thin {_ug_thin} 組(< {cfg.get('thin_liquidity_usdt')} USDT,照跑但列標 thin,"
              f"上線前需實測滑價);閘停用時本應剔除 {_ug_off_would_skip} 組。")
    if not _gate_on:
        print("⚠ --no-universe-gate:universe 閘已停用——history_days / 成交額 / tier 仍寫進列,但不剔除任何 (symbol, interval)。")
    if _na_skip:
        print(f"\n⚠ 策略適用性閘(契約 C3):跳過 {_na_skip} 組 (symbol, strategy) 不適用組合(NOT_APPLICABLE;"
              f"research.py --all-strategies 可強制全跑)。")
    if _all_strats:
        print("⚠ --all-strategies:適用性閘已停用——不適用的 (symbol, strategy) 也照跑(只灌多重檢定分母,結果不可當先驗)。")

    _p95, _pl_msg, _pl = _load_placebo(cfg, strategies=STRATEGIES)
    print("\n>>> " + _pl_msg)
    for r in all_rows:
        r["placebo_p95_max_t"] = _p95
        r["placebo_pass"] = _placebo_pass(r, _p95)
    _n_valid = sum(1 for r in all_rows if r.get("validation_status") == "VALID")
    _n_elig = sum(1 for r in all_rows if _placebo_eligible(r))
    _results_md5 = None
    _prev_ok = False

    if all_rows:
        all_rows.sort(key=lambda r: r["oos"]["total"], reverse=True)
        out_csv = os.path.join(cfg["out_dir"], "results.csv")
        _ranks = _assign_ranks(all_rows)
        _res_df = pd.DataFrame([{
            "rank": _rk, "symbol": r["symbol"], "interval": r["interval"], "strategy": r["strategy"],
            "family": r["family"], "exit_mode": r.get("exit", {}).get("exit_mode", "fixed"), "params": fmt_params(r["params"]),
            **({"oos_total_pct": round(r["oos"]["total"] * 100, 2),
                "oos_n": r["oos"]["n"], "oos_winrate": round(r["oos"]["wr"], 4),
                "oos_ev_pct": round(r["oos"]["ev"] * 100, 4), "oos_tstat": round(r["oos"]["tstat"], 3),
                "oos_payoff": round(r["oos"]["payoff"], 3) if math.isfinite(r["oos"]["payoff"]) else None,
                "oos_maxdd_pct": round(r["oos"]["maxdd"] * 100, 2),
                "oos_sharpe": round(r["oos"]["sharpe"], 3),
                "oos_sortino": (round(r["oos"]["sortino"], 3) if math.isfinite(r["oos"]["sortino"]) else None),
                "oos_calmar": (round(r["oos"]["calmar"], 3) if math.isfinite(r["oos"]["calmar"]) else None),
                "oos_ev_lcb_pct": round(r["oos"].get("ev_lcb", 0.0) * 100, 4),
               } if r.get("validation_status") != "INVALID" else {
                "oos_total_pct": None, "oos_n": None, "oos_winrate": None,
                "oos_ev_pct": None, "oos_tstat": None, "oos_payoff": None,
                "oos_maxdd_pct": None, "oos_sharpe": None, "oos_sortino": None,
                "oos_calmar": None, "oos_ev_lcb_pct": None,
               }),
            "slippage_bps": round(r.get("slippage_used", cfg["slippage"]) * 1e4, 2),
            "robust_pct": round(r["robust"] * 100, 1),
            "pick_plateau_frac": (round(r["pick_plateau"]["frac_pos_neighbors"], 3) if r.get("pick_plateau") else None),
            "pick_lone_peak_z": (round(r["pick_plateau"]["lone_peak_z"], 3) if r.get("pick_plateau") else None),
            "n_trials": r.get("n_trials"), "mt_pass": r.get("mt_pass"),
            "mt_pass_universe": r.get("mt_pass_universe"), "mt_t_universe": r.get("mt_t_universe"),
            "oos_ci_excludes_zero": r.get("oos_ci_excludes_zero"), "plateau_ok": r.get("plateau_ok"),
            "validation_status": r.get("validation_status"),
            "rejection_reasons": "|".join(r.get("rejection_reasons", [])),
            "note": r["note"],
            "wf_mode": (r.get("wf") or {}).get("mode", "single"),
            "wf_folds": (r.get("wf") or {}).get("folds", 1),
            "wf_folds_valid": (r.get("wf") or {}).get("folds_valid", 1),
            "param_stability": (r.get("wf") or {}).get("param_stability"),
            "history_days": (round(r["history_days"], 1) if r.get("history_days") is not None else None),
            "med_hourly_usdt_vol": (round(r["med_hourly_usdt_vol"], 2) if r.get("med_hourly_usdt_vol") is not None else None),
            "liquidity_tier": r.get("liquidity_tier"),
            "max_hold_bars": r.get("max_hold_bars"),
            "placebo_p95_max_t": r.get("placebo_p95_max_t"),
            "placebo_pass": r.get("placebo_pass"),
            "hypothesis": r.get("hypothesis"), "expected_regime": r.get("expected_regime"),
            "failure_regime": r.get("failure_regime"), "asset_class": r.get("asset_class"),
        } for _rk, r in zip(_ranks, all_rows)])
        _res_df["rank"] = _res_df["rank"].astype("Int64")
        _tmp_csv = out_csv + ".tmp.%d" % os.getpid()
        _res_df.to_csv(_tmp_csv, index=False, encoding="utf-8-sig")
        os.replace(_tmp_csv, out_csv)
        _out_json = os.path.join(cfg["out_dir"], "results.json")
        _prev_ok = _backup_prev_results(cfg["out_dir"])
        _tmp_json = _out_json + ".tmp.%d" % os.getpid()
        with open(_tmp_json, "w", encoding="utf-8") as f:
            json.dump([_jsonable(r) for r in all_rows], f, ensure_ascii=False, indent=2)
            f.flush(); os.fsync(f.fileno())
        os.replace(_tmp_json, _out_json)
        try:
            with open(_out_json, "rb") as f:
                _results_md5 = hashlib.md5(f.read()).hexdigest()
        except Exception:
            _results_md5 = None

        ranked = [r for r in all_rows if rankable(r)]
        ranked.sort(key=lambda r: r["oos"]["total"], reverse=True)
        top10 = ranked[:10]
        print("\n" + "#" * 90)
        print("最終結論 — 前十投報率(OOS 累積報酬)最高")
        print("#" * 90)
        _pb_mark = {True: "placebo=PASS", False: "placebo=FAIL", None: "placebo=n.a."}
        if top10:
            print(f"樣本外正報酬且樣本足的策略共 {len(ranked)} 個。投報率最高的前 {len(top10)} 名:")
            for i, r in enumerate(top10, 1):
                o = r["oos"]
                print(f"  {i:>2}. {r['symbol']} {r['interval']} | {r['strategy']}({r['family']}) {fmt_params(r['params'])}")
                print(f"      投報率(累積){o['total']*100:+.1f}%  OOS {o['n']}筆 勝率{o['wr']*100:.1f}% "
                      f"每筆EV{o['ev']*100:+.3f}% t={o['tstat']:.2f} 穩健{r['robust']*100:.0f}% MDD{o['maxdd']*100:.1f}% "
                      f"| {_pb_mark.get(r.get('placebo_pass'))} | max_hold {r.get('max_hold_bars')} | {r.get('liquidity_tier')}")
            print("\n⚠️ 投報率高 ≠ 可靠:仍要看 t值>2、穩健%高、MDD 可承受。上線前務必小資金實盤 + 嚴守風控。")
        else:
            print("在『樣本外正報酬且樣本足』門檻下,沒有任何策略過關。")
            print("→ 這些標的/週期在測試期,本策略庫都沒有可靠 edge。")
            print("   建議:換標的、換週期、或延長資料再跑。這結論有價值——它阻止你拿沒edge的東西去燒錢。")
        if _p95 is not None:
            _x10 = sum(1 for r in top10 if r.get("placebo_pass"))
            _xall = sum(1 for r in all_rows if r.get("placebo_pass"))
            print(f"placebo 通過 {_x10}/{len(top10)}(p95_max_t={_p95:.2f};合格列 {_xall}/{_n_elig},"
                  f"合格 = VALID 且 oos.n ≥ min_trades_oos={cfg['min_trades_oos']};"
                  f"VALID 但樣本不足、不可評估(placebo_pass=None)共 {_n_valid - _n_elig} 列)")
        else:
            print("⚠ 未跑 placebo_gate.py,無法評估偽發現率")
        print(f"\n結果已存:{cfg['out_dir']}/results.csv 與 results.json(已依投報率排序)"
              + (";舊 results.json 已備份為 results_prev.json" if _prev_ok else ""))
    else:
        print("\n沒有任何結果(可能全部標的抓取失敗或樣本不足)。")

    _rec = dict(run_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                universe=dict(symbols=list(cfg["symbols"]), intervals=list(cfg["intervals"])),
                cfg_fingerprint=_cfg_fingerprint(cfg), n_rows=len(all_rows), n_valid=_n_valid,
                results_md5=_results_md5,
                universe_mode=cfg.get("universe_mode"), universe_gate=_gate_on, all_strategies=_all_strats,
                max_hold_bars_by_interval={str(iv): _resolve_max_hold(cfg, iv) for iv in cfg["intervals"]},
                strategies=list(STRATEGIES),
                n_lanes_total=len(combos), n_lanes_fetched=len(todo),
                n_universe_gate_skip=_ug_skip, n_thin=_ug_thin, n_data_degraded=_qa_skip, n_not_applicable=_na_skip,
                n_placebo_eligible=_n_elig, placebo_p95_max_t=_p95, results_prev_backed_up=_prev_ok, out_dir=cfg["out_dir"])
    _append_run_record(cfg["out_dir"], _rec)
