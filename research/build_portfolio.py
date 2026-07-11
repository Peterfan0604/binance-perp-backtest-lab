#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import math
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from itertools import product

import numpy as np
import pandas as pd

from qr_data import (CONFIG, atr, INTERVAL_MS, fetch_klines, fetch_funding,
                     fetch_oi, attach_funding_oi)
from qr_strategies import STRATEGIES, s_donchian, s_bbands
from qr_engine import walkforward, make_fund_lookup, run_backtest, _split_entry_params
from qr_portfolio import (trade_records, strategy_trades, daily_pnl,
                          correlation_matrix, select_portfolio, make_spec, export_portfolio,
                          factor_exposure_overlay)

MAX_CORR = 0.5
MAX_N = 5
MIN_TSTAT = 1.0


def _ohlc(close, seed=0, noise=0.0015):
    rng = np.random.default_rng(seed)
    n = len(close)
    op = np.empty(n); op[0] = close[0]; op[1:] = close[:-1]
    hi = np.maximum(op, close) * (1 + np.abs(rng.normal(0, noise, n)))
    lo = np.minimum(op, close) * (1 - np.abs(rng.normal(0, noise, n)))
    step = INTERVAL_MS["1h"]
    ot = 1_600_000_000_000 + np.arange(n) * step
    return pd.DataFrame(dict(open_time=ot, close_time=ot + step - 1, open=op, high=hi,
                             low=lo, close=close, volume=1.0, funding=np.nan, oi=np.nan))


def _trending(n=9000, seed=3):
    rng = np.random.default_rng(seed)
    ret = np.zeros(n)
    for i in range(1, n):
        ret[i] = 0.5 * ret[i - 1] + rng.normal(0, 0.004)
    return _ohlc(100 * np.exp(np.cumsum(ret)), seed + 9)


def selftest():
    print("=" * 70)
    print(" 組合管線自我驗證(合成數據,無需網路)")
    print("=" * 70)
    cfg = dict(CONFIG); cfg.update(taker_fee=0.0005, slippage=0.0002, use_funding=False,
                                   min_trades_train=15, min_trades_oos=15, max_hold_bars=24)
    passed = []

    df = _trending()
    atr_arr = atr(df, 14).values
    p = dict(dc_n=20, atr_mult=2.0, rr=2.0)
    ls, ss = s_donchian(df, **_split_entry_params(s_donchian, p))
    eng = run_backtest(df, ls, ss, atr_arr, p["atr_mult"], p["rr"], cfg, None)
    recs = trade_records(df, ls, ss, atr_arr, p["atr_mult"], p["rr"], cfg, None)
    nets = [r["net"] for r in recs]
    ok1 = len(nets) == len(eng) and (len(eng) == 0 or np.allclose(nets, eng, atol=1e-12))
    passed.append(ok1)
    print(f"\n[1] trade_records vs run_backtest:{len(nets)} 筆,逐筆一致={'PASS' if ok1 else 'FAIL'}")

    days = pd.date_range("2025-01-01", periods=220, freq="D")
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 220)
    sA = pd.Series(base, index=days)
    sB = pd.Series(base * 0.9 + rng.normal(0, 0.2, 220), index=days)
    sC = pd.Series(rng.normal(0, 1, 220), index=days)
    corr = correlation_matrix({"A": sA, "B": sB, "C": sC})
    ok2a = corr.loc["A", "B"] > 0.8 and abs(corr.loc["A", "C"]) < 0.3
    cands = [dict(id="A", family="f1", score=3.0), dict(id="B", family="f2", score=2.0),
             dict(id="C", family="f3", score=1.0)]
    sel = [c["id"] for c in select_portfolio(cands, corr, max_corr=0.5, max_n=5)]
    ok2b = ("A" in sel) and ("B" not in sel) and ("C" in sel)
    passed.append(ok2a and ok2b)
    print(f"[2] 相關偵測 corr(A,B)={corr.loc['A','B']:.2f} corr(A,C)={corr.loc['A','C']:.2f}；"
          f"選出={sel}(應含A、C,丟B)→ {'PASS' if (ok2a and ok2b) else 'FAIL'}")

    cfg["out_dir"] = "research_out_selftest"
    os.makedirs(cfg["out_dir"], exist_ok=True)
    series_map, cands = {}, []
    for name in ["donchian", "bbands", "ema_cross", "supertrend"]:
        spec = STRATEGIES[name]
        res = walkforward(df, name, spec, cfg, None)
        if not res:
            continue
        recs = strategy_trades(df, spec["fn"], res["params"], cfg, None)
        ser = daily_pnl(recs)
        if ser.empty:
            continue
        cid = f"{name.upper()}_SYN_1h"
        series_map[cid] = ser
        cands.append(dict(id=cid, family=spec["family"], score=res["oos"]["tstat"],
                          symbol="SYN", interval="1h", strategy=name,
                          params=res["params"], oos=res["oos"], side="both"))
    corr = correlation_matrix(series_map)
    chosen = select_portfolio(cands, corr, max_corr=MAX_CORR, max_n=MAX_N)
    specs = [make_spec(c["symbol"], c["interval"], c["strategy"], c["family"],
                       c["params"], c["oos"], side=c["side"], max_hold_bars=cfg["max_hold_bars"])
             for c in chosen]
    path = export_portfolio(specs, os.path.join(cfg["out_dir"], "portfolio.json"),
                            meta=dict(note="selftest"))
    ok3 = os.path.exists(path) and len(specs) >= 1
    passed.append(ok3)
    print(f"[3] 端到端:候選{len(cands)} → 選出{len(specs)} → 匯出 {path} → {'PASS' if ok3 else 'FAIL'}")
    if not corr.empty:
        print("    相關矩陣:")
        print(corr.round(2).to_string().replace("\n", "\n    "))

    print("\n" + "=" * 70)
    print(f" 結果:{sum(passed)}/{len(passed)} 通過")
    print("=" * 70)
    if all(passed):
        print("組合管線正確:撮合一致、相關性辨識正確、會剔除冗餘策略、能輸出 portfolio.json。")
    else:
        print("有測項未過,請把 FAIL 貼回。")
    return all(passed)


def _infer_side(fn, df, params):
    ls, ss = fn(df, **_split_entry_params(fn, params))
    has_l, has_s = bool(np.asarray(ls).any()), bool(np.asarray(ss).any())
    return "both" if (has_l and has_s) else ("long" if has_l else ("short" if has_s else "none"))


def live(cfg):
    os.makedirs(cfg["out_dir"], exist_ok=True)
    from qr_engine import _load_slippage_table
    slip_table = _load_slippage_table(cfg)
    candidates, series_map = [], {}
    for symbol in cfg["symbols"]:
        for interval in cfg["intervals"]:
            print(f"\n###### {symbol} {interval} ######")
            cfg_sym = dict(cfg, slippage=slip_table[symbol]) if symbol in slip_table else cfg
            try:
                kl = fetch_klines(symbol, interval, cfg["lookback_days"], cfg["cache_dir"])
            except Exception as e:
                print(f"  [跳過] {e}"); continue
            ft, fr = (fetch_funding(symbol, cfg["lookback_days"], cfg["cache_dir"])
                      if cfg["use_funding"] else (None, None))
            oi = fetch_oi(symbol, interval, cfg["lookback_days"], cfg["cache_dir"])
            df = attach_funding_oi(kl, ft, fr, oi)
            fund_lookup = make_fund_lookup(ft, fr) if cfg["use_funding"] else None
            for name, spec in STRATEGIES.items():
                try:
                    res = walkforward(df, name, spec, cfg_sym, fund_lookup)
                except Exception as e:
                    print(f"    {name} 失敗:{e}"); continue
                if not res:
                    continue
                o = res["oos"]
                if (o["n"] >= cfg["min_trades_oos"] and o["ev"] > 0 and o["tstat"] >= MIN_TSTAT
                        and o.get("ci_excludes_zero", False)):
                    recs = strategy_trades(df, spec["fn"], res["params"], cfg_sym, fund_lookup)
                    ser = daily_pnl(recs)
                    if ser.empty:
                        continue
                    cid = f"{name.upper()}_{symbol}_{interval}"
                    side = _infer_side(spec["fn"], df, res["params"])
                    series_map[cid] = ser
                    candidates.append(dict(id=cid, family=spec["family"], score=o["tstat"],
                                           symbol=symbol, interval=interval, strategy=name,
                                           params=res["params"], oos=o, side=side, exit=res.get("exit")))
                    print(f"    候選 {cid}: 投報率{o['total']*100:+.1f}% OOS n={o['n']} "
                          f"ev={o['ev']*100:+.3f}% t={o['tstat']:.2f} 穩健{res['robust']*100:.0f}% side={side}")

    if not candidates:
        print("\n沒有任何『樣本外正EV且樣本足』的候選 → 無法組合。先回 research.py 換標的/週期/延長資料。")
        return
    corr = correlation_matrix(series_map,
                              method=cfg.get("corr_method", "fill0"),
                              min_overlap=cfg.get("corr_min_overlap", 10),
                              shrink_k=cfg.get("corr_shrink_k", 3.0))
    corr = factor_exposure_overlay(corr, series_map=series_map, cfg=cfg)
    chosen = select_portfolio(candidates, corr, max_corr=MAX_CORR, max_n=MAX_N)
    specs = [make_spec(c["symbol"], c["interval"], c["strategy"], c["family"], c["params"],
                       c["oos"], side=c["side"], max_hold_bars=cfg["max_hold_bars"], exit=c.get("exit"))
             for c in chosen]
    path = export_portfolio(specs, os.path.join(cfg["out_dir"], "portfolio.json"),
                            meta=dict(max_corr=MAX_CORR, max_n=MAX_N, n_candidates=len(candidates)))

    print("\n" + "=" * 72)
    print(f"候選 {len(candidates)} 條 → 組合選出 {len(specs)} 條(max_corr={MAX_CORR}, 上限{MAX_N})")
    print("=" * 72)
    if not corr.empty:
        print("候選相關矩陣(每日PnL):")
        print(corr.round(2).to_string())
    print("\n入選組合(依投報率排序):")
    for c in sorted(chosen, key=lambda c: c["oos"]["total"], reverse=True):
        o = c["oos"]
        print(f"  * {c['id']} ({c['family']}, side={c['side']}) "
              f"投報率{o['total']*100:+.1f}% OOS n={o['n']} ev={o['ev']*100:+.3f}% t={o['tstat']:.2f}")
    print(f"\n已輸出:{path}")
    print("→ 這份 portfolio.json 就是執行端要讀的單一真相源(見 整合規劃.md 第3節)。")
    print("⚠️ 提醒:每條仍須各自通過 replay 對帳 → 紙上 2–4 週,才可進真錢;且設 portfolio 總風險上限。")


def main():
    ap = argparse.ArgumentParser(description="build low-correlation multi-strategy portfolio")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--symbols", nargs="+")
    ap.add_argument("--intervals", nargs="+")
    ap.add_argument("--days", type=int)
    ap.add_argument("--no-funding", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    cfg = dict(CONFIG)
    if args.symbols:
        cfg["symbols"] = [s.upper() for s in args.symbols]
    if args.intervals:
        cfg["intervals"] = args.intervals
    if args.days:
        cfg["lookback_days"] = args.days
    if args.no_funding:
        cfg["use_funding"] = False
    print("build_portfolio — symbols=%s intervals=%s days=%s exit=%s" %
          (cfg["symbols"], cfg["intervals"], cfg["lookback_days"],
           "TRAIL" if cfg.get("exit_trail") else "fixed"))
    live(cfg)


if __name__ == "__main__":
    main()
