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
from qr_options import STRATEGIES_OPT, o_premium_fade, o_straddle_breakout
from qr_engine import (walkforward, make_fund_lookup, run_backtest,
                       _split_entry_params, print_block, fmt_params)
from qr_portfolio import (candidate_ok, strategy_trades, daily_pnl, correlation_matrix,
                          select_portfolio, make_spec, export_portfolio)

US_STOCK = ["TSLAUSDT", "NVDAUSDT", "METAUSDT", "GOOGLUSDT", "AAPLUSDT",
            "MSFTUSDT", "AVGOUSDT", "QQQUSDT", "SPYUSDT", "MUUSDT"]
INTERVALS = ["15m", "1h"]
OUT_DIR = "research_out_options"
MAX_CORR, MAX_N, MIN_TSTAT = 0.5, 5, 1.0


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


def _synth(n=8000, seed=4):
    rng = np.random.default_rng(seed)
    vol = 0.004 + 0.004 * np.abs(np.sin(np.arange(n) / 300.0))
    ret = rng.normal(0, 1, n) * vol
    return _ohlc(100 * np.exp(np.cumsum(ret)), seed + 9)


def selftest():
    print("=" * 64); print(" run_options 自我驗證(合成數據)"); print("=" * 64)
    cfg = dict(CONFIG); cfg.update(use_funding=False, min_trades_train=15, min_trades_oos=15,
                                   max_hold_bars=24)
    df = _synth()
    atr_full = atr(df, 14).values
    ok_sig = True
    for name, spec in STRATEGIES_OPT.items():
        p = {k: v[0] for k, v in spec["grid"].items()}
        ls, ss = spec["fn"](df, **_split_entry_params(spec["fn"], p))
        cnt = int(np.asarray(ls).sum() + np.asarray(ss).sum())
        print(f"  {name:<18} 訊號數={cnt}")
        ok_sig = ok_sig and cnt > 0
    rows, series, cands = [], {}, []
    for name, spec in STRATEGIES_OPT.items():
        res = walkforward(df, name, spec, cfg, None)
        if res:
            rows.append(res)
            recs = strategy_trades(df, spec["fn"], res["params"], cfg, None, res.get("exit"))
            s = daily_pnl(recs)
            if not s.empty:
                cid = f"{name.upper()}_SYN_1h"; series[cid] = s
                cands.append(dict(id=cid, family=spec["family"], score=res["oos"]["tstat"],
                                  symbol="SYN", interval="1h", strategy=name,
                                  params=res["params"], oos=res["oos"], side="both", exit=res.get("exit")))
    corr = correlation_matrix(series)
    chosen = select_portfolio(cands, corr, MAX_CORR, MAX_N)
    os.makedirs(OUT_DIR, exist_ok=True)
    specs = [make_spec(c["symbol"], c["interval"], c["strategy"], c["family"], c["params"],
                       c["oos"], side=c["side"], max_hold_bars=cfg["max_hold_bars"],
                       exit=c.get("exit")) for c in chosen]
    path = export_portfolio(specs, os.path.join(OUT_DIR, "options_portfolio.json"),
                            meta=dict(note="selftest"))
    ok_pipe = len(rows) == len(STRATEGIES_OPT) and os.path.exists(path)
    print(f"  walk-forward 完成 {len(rows)}/{len(STRATEGIES_OPT)};組合選出 {len(specs)};匯出 OK={os.path.exists(path)}")
    allok = ok_sig and ok_pipe
    print("=" * 64); print(" 結果:" + ("PASS — 選擇權策略有訊號、流程可跑、能匯出" if allok else "FAIL"))
    return allok


def _infer_side(fn, df, params):
    ls, ss = fn(df, **_split_entry_params(fn, params))
    has_l, has_s = bool(np.asarray(ls).any()), bool(np.asarray(ss).any())
    return "both" if (has_l and has_s) else ("long" if has_l else ("short" if has_s else "none"))


def live(cfg):
    os.makedirs(cfg["out_dir"], exist_ok=True)
    candidates, series_map, all_rows = [], {}, []
    for symbol in cfg["symbols"]:
        for interval in cfg["intervals"]:
            print(f"\n###### {symbol} {interval} 近{cfg['lookback_days']}天 ######")
            try:
                kl = fetch_klines(symbol, interval, cfg["lookback_days"], cfg["cache_dir"])
            except Exception as e:
                print(f"  [跳過] {e}"); continue
            ft, fr = (fetch_funding(symbol, cfg["lookback_days"], cfg["cache_dir"])
                      if cfg["use_funding"] else (None, None))
            oi = fetch_oi(symbol, interval, cfg["lookback_days"], cfg["cache_dir"])
            df = attach_funding_oi(kl, ft, fr, oi)
            fund_lookup = make_fund_lookup(ft, fr) if cfg["use_funding"] else None
            print(f"  K線 {len(df)} 根 | 買進持有 {(df['close'].iloc[-1]/df['close'].iloc[0]-1)*100:+.1f}%")
            rows = []
            for name, spec in STRATEGIES_OPT.items():
                try:
                    res = walkforward(df, name, spec, cfg, fund_lookup)
                except Exception as e:
                    print(f"    {name} 失敗:{type(e).__name__} {e}"); res = None
                if not res:
                    continue
                res["symbol"], res["interval"] = symbol, interval
                rows.append(res)
                o = res["oos"]
                _ok, _why = candidate_ok(res, cfg, MIN_TSTAT, require_ci=False)
                if not _ok and o["n"] >= cfg["min_trades_oos"] and o["ev"] > 0 and o["tstat"] >= MIN_TSTAT:
                    print(f"    [拒絕] {name.upper()}_{symbol}_{interval} — {_why}(數值漂亮但無真正樣本外)")
                if _ok:
                    recs = strategy_trades(df, spec["fn"], res["params"], cfg, fund_lookup, res.get("exit"))
                    s = daily_pnl(recs)
                    if not s.empty:
                        cid = f"{name.upper()}_{symbol}_{interval}"
                        side = _infer_side(spec["fn"], df, res["params"])
                        series_map[cid] = s
                        candidates.append(dict(id=cid, family=spec["family"], score=o["tstat"],
                                               symbol=symbol, interval=interval, strategy=name,
                                               params=res["params"], oos=o, side=side, exit=res.get("exit")))
            rows.sort(key=lambda r: (r["oos"]["n"] >= cfg["min_trades_oos"], r["oos"]["ev"]), reverse=True)
            print_block(f"{symbol} {interval} — 選擇權策略排行(樣本外EV)", rows, cfg["min_trades_oos"])
            all_rows += rows

    if not candidates:
        print("\n在美股永續上,選擇權角度的策略目前沒有『樣本外正EV且樣本足』的候選。")
        print("→ 多半是美股永續歷史太短(2026才上線)。建議:用更短週期(5m/15m)累積樣本,或等資料變多。")
        return
    corr = correlation_matrix(series_map)
    chosen = select_portfolio(candidates, corr, MAX_CORR, MAX_N)
    specs = [make_spec(c["symbol"], c["interval"], c["strategy"], c["family"], c["params"],
                       c["oos"], side=c["side"], max_hold_bars=cfg["max_hold_bars"],
                       exit=c.get("exit")) for c in chosen]
    path = export_portfolio(specs, os.path.join(cfg["out_dir"], "options_portfolio.json"),
                            meta=dict(approach="options-angle on US-stock perps", max_corr=MAX_CORR))
    print("\n" + "=" * 72)
    print(f"候選 {len(candidates)} → 組合選出 {len(specs)}(只含美股永續,選擇權式建構)")
    print("=" * 72)
    if not corr.empty:
        print("候選相關矩陣(每日PnL):"); print(corr.round(2).to_string())
    print("\n入選組合:")
    for c in chosen:
        o = c["oos"]
        print(f"  ● {c['id']} ({c['family']}, side={c['side']}) n={o['n']} ev={o['ev']*100:+.3f}% t={o['tstat']:.2f}")
    print(f"\n已輸出:{path}")
    print("⚠️ 每筆都是定義風險(ATR 停損=最大損失)。上線前仍須 replay 對帳 → 紙上 2–4 週。")


def main():
    ap = argparse.ArgumentParser(description="options-angle research on US-stock perps")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--symbols", nargs="+")
    ap.add_argument("--intervals", nargs="+")
    ap.add_argument("--days", type=int)
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    cfg = dict(CONFIG)
    cfg["symbols"] = [s.upper() for s in args.symbols] if args.symbols else US_STOCK
    cfg["intervals"] = args.intervals if args.intervals else INTERVALS
    if args.days:
        cfg["lookback_days"] = args.days
    cfg["out_dir"] = OUT_DIR
    print("選擇權角度研究(僅美股永續,無加密)")
    print(f"symbols={cfg['symbols']} intervals={cfg['intervals']} days={cfg['lookback_days']}")
    live(cfg)


if __name__ == "__main__":
    main()
