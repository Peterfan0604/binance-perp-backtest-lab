# -*- coding: utf-8 -*-
import json
import math
import os
import sys
import time
from itertools import product

import numpy as np
import pandas as pd

from qr_data import (CONFIG, atr, fetch_klines, fetch_funding, fetch_oi, attach_funding_oi)
from qr_strategies import STRATEGIES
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
                wf=wf_clean(r.get("wf")))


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


def prepare_lane_df(kl, ft, fr, oi, symbol, interval, cfg):
    kqa = qr_dataqa.check_klines(kl, interval)
    if kqa["severity"] == "FAIL":
        return None, None, dict(skip=True, warn=False,
                                msg=f"{symbol} {interval} K 線 QA={kqa['code']}:{kqa.get('detail', '')}")
    warn = (kqa["severity"] == "WARN")
    if ft is not None and len(ft) > 0 and cfg["use_funding"]:
        fqa = qr_dataqa.check_funding(pd.DataFrame({"fundingTime": ft, "fundingRate": fr}))
        if fqa["severity"] == "FAIL":
            return None, None, dict(skip=True, warn=warn, msg=f"{symbol} funding QA={fqa['code']}")
    df = attach_funding_oi(kl, ft, fr, oi)
    fund_lookup = make_fund_lookup(ft, fr) if cfg["use_funding"] else None
    return df, fund_lookup, dict(skip=False, warn=warn, msg=None)


def run_live(cfg):
    _wf_validate(cfg)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    slip_table = _load_slippage_table(cfg)
    combos = [(s, i) for s in cfg["symbols"] for i in cfg["intervals"]]
    print(">>> " + _wf_describe(cfg))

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
    for j, (symbol, interval) in enumerate(todo, 1):
        kl, ft, fr, oi = store[(symbol, interval)]
        df, fund_lookup, _qa = prepare_lane_df(kl, ft, fr, oi, symbol, interval, cfg)
        if _qa["warn"]:
            _qa_warn += 1
        if _qa["skip"]:
            print(f"\n  [DATA_DEGRADED] {_qa['msg']} → 跳過回測")
            _qa_skip += 1; continue
        cfg_sym = dict(cfg, slippage=slip_table[symbol]) if symbol in slip_table else cfg
        _slip_note = (f" | slip={slip_table[symbol]*1e4:.1f}bps(實測)" if symbol in slip_table else "")
        fcov = float(np.isfinite(df["funding"]).mean()) if "funding" in df else 0.0
        if cfg_sym.get("wf_mode", "single") == "anchored":
            _wf_req, _wf_k = _wf_resolve_folds(cfg_sym, len(df) - int(len(df) * cfg_sym["train_frac"]))
            _wf_note = f" | wf anchored {_wf_k}/{_wf_req}折"
        else:
            _wf_note = " | wf single"
        print("\n" + _progress("回測", j, len(todo), t0_compute, _durs2))
        print(f"###### {symbol} {interval} — K線 {len(df)} 根 | 資金費覆蓋 {fcov*100:.0f}% | "
              f"OI覆蓋 {float(df['oi'].notna().mean())*100:.0f}%{_slip_note}{_wf_note} ######")
        bh = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
        print(f"  買進持有(Buy&Hold)期間報酬:{bh:+.1f}%")

        rows = []
        for name, spec in STRATEGIES.items():
            try:
                res = walkforward(df, name, spec, cfg_sym, fund_lookup)
            except Exception as e:
                print(f"    {name} 失敗:{type(e).__name__} {e}")
                res = None
            if res:
                res["symbol"], res["interval"] = symbol, interval
                res["slippage_used"] = cfg_sym["slippage"]
                rows.append(res)
        rows.sort(key=lambda r: (r["oos"]["n"] >= cfg["min_trades_oos"], r["oos"]["total"]),
                  reverse=True)
        print_block(f"{symbol} {interval} — 策略排行(依投報率/OOS累積報酬)", rows, cfg["min_trades_oos"])
        all_rows += rows
        _t2 = time.time(); _durs2.append(_t2 - _prev2); _prev2 = _t2

    if _qa_skip:
        print(f"\n⚠ DD-5 品質閘:剔除 {_qa_skip} 組 FAIL 快取(不以壞資料回測);WARN {_qa_warn} 組(繼續但已計數)。")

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
        } for _rk, r in zip(_ranks, all_rows)])
        _res_df["rank"] = _res_df["rank"].astype("Int64")
        _tmp_csv = out_csv + ".tmp.%d" % os.getpid()
        _res_df.to_csv(_tmp_csv, index=False, encoding="utf-8-sig")
        os.replace(_tmp_csv, out_csv)
        _out_json = os.path.join(cfg["out_dir"], "results.json")
        _tmp_json = _out_json + ".tmp.%d" % os.getpid()
        with open(_tmp_json, "w", encoding="utf-8") as f:
            json.dump([_jsonable(r) for r in all_rows], f, ensure_ascii=False, indent=2)
            f.flush(); os.fsync(f.fileno())
        os.replace(_tmp_json, _out_json)

        ranked = [r for r in all_rows if rankable(r)]
        ranked.sort(key=lambda r: r["oos"]["total"], reverse=True)
        top10 = ranked[:10]
        print("\n" + "#" * 90)
        print("最終結論 — 前十投報率(OOS 累積報酬)最高")
        print("#" * 90)
        if top10:
            print(f"樣本外正報酬且樣本足的策略共 {len(ranked)} 個。投報率最高的前 {len(top10)} 名:")
            for i, r in enumerate(top10, 1):
                o = r["oos"]
                print(f"  {i:>2}. {r['symbol']} {r['interval']} | {r['strategy']}({r['family']}) {fmt_params(r['params'])}")
                print(f"      投報率(累積){o['total']*100:+.1f}%  OOS {o['n']}筆 勝率{o['wr']*100:.1f}% "
                      f"每筆EV{o['ev']*100:+.3f}% t={o['tstat']:.2f} 穩健{r['robust']*100:.0f}% MDD{o['maxdd']*100:.1f}%")
            print("\n⚠️ 投報率高 ≠ 可靠:仍要看 t值>2、穩健%高、MDD 可承受。上線前務必小資金實盤 + 嚴守風控。")
        else:
            print("在『樣本外正報酬且樣本足』門檻下,沒有任何策略過關。")
            print("→ 這些標的/週期在測試期,本策略庫都沒有可靠 edge。")
            print("   建議:換標的、換週期、或延長資料再跑。這結論有價值——它阻止你拿沒edge的東西去燒錢。")
        print(f"\n結果已存:{cfg['out_dir']}/results.csv 與 results.json(已依投報率排序)")
    else:
        print("\n沒有任何結果(可能全部標的抓取失敗或樣本不足)。")
