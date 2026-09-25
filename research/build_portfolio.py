#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import math
import os
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from itertools import product

import numpy as np
import pandas as pd

from qr_data import CONFIG, atr, INTERVAL_MS
from qr_strategies import STRATEGIES, s_donchian, s_bbands
from qr_engine import walkforward, make_fund_lookup, run_backtest, _split_entry_params
from qr_engine import lane_cfg, eligible_strategies
from qr_portfolio import (trade_records, strategy_trades, daily_pnl,
                          correlation_matrix, select_portfolio, make_spec, export_portfolio,
                          factor_exposure_overlay, candidate_ok, numeric_gate_ok)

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
        recs = strategy_trades(df, spec["fn"], res["params"], cfg, None, res.get("exit"))
        ser = daily_pnl(recs)
        if ser.empty:
            continue
        cid = f"{name.upper()}_SYN_1h"
        series_map[cid] = ser
        cands.append(dict(id=cid, family=spec["family"], score=res["oos"]["tstat"],
                          symbol="SYN", interval="1h", strategy=name,
                          params=res["params"], oos=res["oos"], side="both", exit=res.get("exit")))
    corr = correlation_matrix(series_map)
    chosen = select_portfolio(cands, corr, max_corr=MAX_CORR, max_n=MAX_N)
    specs = [make_spec(c["symbol"], c["interval"], c["strategy"], c["family"],
                       c["params"], c["oos"], side=c["side"], max_hold_bars=cfg["max_hold_bars"],
                       exit=c.get("exit"))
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
    from qr_engine import (_load_slippage_table, _fetch_serial, _fetch_parallel,
                           _pause_between_phases, prepare_lane_df, _progress)
    slip_table = _load_slippage_table(cfg)
    combos = [(s, i) for s in cfg["symbols"] for i in cfg["intervals"]]

    print("\n" + "=" * 66)
    print(f"階段 1/2:抓取資料 — {len(combos)} 組(symbol×interval);唯一需連網的階段")
    print("=" * 66)
    _workers = int(cfg.get("fetch_workers", 1) or 1)
    if _workers > 1:
        store, ok = _fetch_parallel(cfg, combos, _workers)
    else:
        store, ok = _fetch_serial(cfg, combos)
    print(f"階段 1/2 完成:{ok}/{len(combos)} 組資料就緒(已存快取)。")

    _pause_between_phases(cfg)

    print("\n" + "=" * 66)
    print("階段 2/2:候選評估 + 組合挑選(離線,不需網路)")
    print("=" * 66)
    candidates, series_map = [], {}
    todo = [(s, i) for (s, i) in combos if store.get((s, i)) is not None]
    t0_compute = time.time()
    _prev2, _durs2 = t0_compute, []
    _qa_skip, _qa_warn = 0, 0
    _rej_hard = []

    _tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
    _live_line = [False]

    def _endline():
        if _tty and _live_line[0]:
            sys.stdout.write("\n"); sys.stdout.flush(); _live_line[0] = False

    def _emit(msg):
        _endline(); print(msg)

    def _tick(j, tail):
        line = _progress("候選評估", j, len(todo), t0_compute, _durs2) + f" | {tail}"
        if _tty:
            sys.stdout.write("\r" + line + " " * 4); sys.stdout.flush(); _live_line[0] = True
        elif j % 20 == 0 or j == len(todo):
            print(line)

    for j, (symbol, interval) in enumerate(todo, 1):
        kl, ft, fr, oi = store[(symbol, interval)]
        _tick(j, f"{symbol} {interval}")
        df, fund_lookup, _qa = prepare_lane_df(kl, ft, fr, oi, symbol, interval, cfg)
        if _qa["warn"]:
            _qa_warn += 1
        if _qa["skip"]:
            _tag = "UNIVERSE_GATE" if _qa.get("code") == "UNIVERSE_GATE" else "DATA_DEGRADED"
            _emit(f"  [{_tag}] {_qa['msg']} → 跳過候選評估")
            _qa_skip += 1; continue
        cfg_sym = lane_cfg(cfg, symbol, interval, slip_table)
        _slip_note = (f" | slip={slip_table[symbol]*1e4:.1f}bps(實測)" if symbol in slip_table else "")
        _hdr = False
        _elig, _na = eligible_strategies(cfg_sym, symbol, STRATEGIES)
        if _na:
            _emit(f"  [NOT_APPLICABLE] {symbol} {interval}: {', '.join(_na)}(資產類別不適用,同 run_live;--all-strategies 可關)")
        for name, spec in _elig.items():
            try:
                res = walkforward(df, name, spec, cfg_sym, fund_lookup)
            except Exception as e:
                if not _hdr:
                    _emit(f"###### {symbol} {interval} — K線 {len(df)} 根{_slip_note} ######"); _hdr = True
                _emit(f"    {name} 失敗:{e}"); continue
            if not res:
                continue
            o = res["oos"]
            _ok, _why = candidate_ok(res, cfg, MIN_TSTAT)
            if not _ok:
                if numeric_gate_ok(o, cfg, MIN_TSTAT):
                    if not _hdr:
                        _emit(f"###### {symbol} {interval} — K線 {len(df)} 根{_slip_note} ######"); _hdr = True
                    _emit(f"    [拒絕] {name.upper()}_{symbol}_{interval} — {_why}"
                          f"(數值漂亮但無真正樣本外:n={o['n']} ev={o['ev']*100:+.3f}% "
                          f"t={o['tstat']:.2f} 投報率{o['total']*100:+.1f}%)")
                    _rej_hard.append(f"{name.upper()}_{symbol}_{interval}({_why})")
                continue
            recs = strategy_trades(df, spec["fn"], res["params"], cfg_sym, fund_lookup, res.get("exit"))
            ser = daily_pnl(recs)
            if ser.empty:
                continue
            cid = f"{name.upper()}_{symbol}_{interval}"
            side = _infer_side(spec["fn"], df, res["params"])
            series_map[cid] = ser
            candidates.append(dict(id=cid, family=spec["family"], score=o["tstat"],
                                   symbol=symbol, interval=interval, strategy=name,
                                   params=res["params"], oos=o, side=side, exit=res.get("exit"),
                                   max_hold_bars=int(cfg_sym["max_hold_bars"])))
            if not _hdr:
                _emit(f"###### {symbol} {interval} — K線 {len(df)} 根{_slip_note} ######"); _hdr = True
            _emit(f"    候選 {cid}: 投報率{o['total']*100:+.1f}% OOS n={o['n']} "
                  f"ev={o['ev']*100:+.3f}% t={o['tstat']:.2f} 穩健{res['robust']*100:.0f}% side={side}")
        _t2 = time.time(); _durs2.append(_t2 - _prev2); _prev2 = _t2
    _endline()

    if _qa_skip:
        print(f"\n⚠ DD-5 品質閘:剔除 {_qa_skip} 組 FAIL 快取(不以壞資料挑組合);WARN {_qa_warn} 組(繼續但已計數)。")
    if _rej_hard:
        print(f"\n⚠ C-4 晉升閘:{len(_rej_hard)} 個候選數值門檻本會放行,但**無真正樣本外**(全段擬合等)→ 已擋下:")
        for x in _rej_hard:
            print(f"     - {x}")
        print("   (這些 lane 的 oos_* 是樣本內數字;晉升它們等於把過擬合直接送上真錢。)")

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
                       c["oos"], side=c["side"], max_hold_bars=int(c.get("max_hold_bars", cfg["max_hold_bars"])), exit=c.get("exit"))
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
    ap.add_argument("--workers", type=int, help="抓取階段平行度(預設吃 CONFIG.fetch_workers;1=序列,PF-4)")
    ap.add_argument("--no-funding", action="store_true")
    ap.add_argument("--no-pause", action="store_true",
                    help="階段1抓完資料後不暫停,直接進入候選評估(無人值守/管線用)")
    ap.add_argument("--no-universe-gate", action="store_true", help="關閉資料充足/流動性閘(顯式覆寫,印警告;同 research.py)")
    ap.add_argument("--all-strategies", action="store_true", help="忽略 C3 資產類別適用性,全部策略都跑(顯式覆寫,印警告)")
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
    if args.workers:
        cfg["fetch_workers"] = args.workers
    if args.no_funding:
        cfg["use_funding"] = False
    cfg["no_pause"] = args.no_pause
    if args.no_universe_gate:
        print("⚠ --no-universe-gate:資料充足/流動性閘已關(使用者裁決),候選可能含歷史不足或薄流動性標的")
        cfg["universe_gate"] = False
    if args.all_strategies:
        print("⚠ --all-strategies:忽略 C3 資產類別適用性(使用者裁決),資金費家族會在 TradFi 永續上跑")
        cfg["all_strategies"] = True
    print("build_portfolio — symbols=%s intervals=%s days=%s workers=%s exit=%s" %
          (cfg["symbols"], cfg["intervals"], cfg["lookback_days"],
           cfg.get("fetch_workers", 1), "TRAIL" if cfg.get("exit_trail") else "fixed"))
    live(cfg)


if __name__ == "__main__":
    main()
