#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import math
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from itertools import product

import numpy as np
import pandas as pd

from qr_data import CONFIG, atr, INTERVAL_MS
from qr_strategies import STRATEGIES, EMPTY, s_donchian
from qr_engine import evaluate, run_backtest, make_fund_lookup, run_live


def _ohlc_from_close(close, seed=0, noise=0.0015):
    rng = np.random.default_rng(seed)
    n = len(close)
    op = np.empty(n)
    op[0] = close[0]
    op[1:] = close[:-1]
    hi = np.maximum(op, close) * (1 + np.abs(rng.normal(0, noise, n)))
    lo = np.minimum(op, close) * (1 - np.abs(rng.normal(0, noise, n)))
    t0 = 1_600_000_000_000
    step = INTERVAL_MS["1h"]
    ot = t0 + np.arange(n) * step
    return pd.DataFrame(dict(open_time=ot, close_time=ot + step - 1,
                             open=op, high=hi, low=lo, close=close, volume=1.0,
                             funding=np.nan, oi=np.nan))


def _gen_random_walk(n=6000, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    return _ohlc_from_close(close, seed + 99)


def _gen_mean_revert(n=6000, seed=2):
    rng = np.random.default_rng(seed)
    logp = np.zeros(n)
    level = math.log(100)
    phi = 0.92
    logp[0] = level
    for i in range(1, n):
        logp[i] = level + phi * (logp[i - 1] - level) + rng.normal(0, 0.02)
    return _ohlc_from_close(np.exp(logp), seed + 99)


def _gen_trending(n=6000, seed=3):
    rng = np.random.default_rng(seed)
    ret = np.zeros(n)
    for i in range(1, n):
        ret[i] = 0.55 * ret[i - 1] + rng.normal(0, 0.004)
    close = 100 * np.exp(np.cumsum(ret))
    return _ohlc_from_close(close, seed + 99)


def _family_evs(df, cfg):
    atr_full = atr(df, 14).values
    out = {}
    for name, spec in STRATEGIES.items():
        fam = spec["family"]
        for p in [dict(zip(spec["grid"].keys(), v)) for v in product(*spec["grid"].values())]:
            m = evaluate(df, spec["fn"], p, atr_full, cfg, None)
            if m["n"] >= 15:
                out.setdefault(fam, []).append(m["ev"])
    return out


def _best_by_family(df, cfg):
    fe = _family_evs(df, cfg)
    return {f: max(v) for f, v in fe.items() if v}


def selftest():
    print("=" * 72)
    print(" 引擎自我驗證(合成數據,無需網路)")
    print("=" * 72)
    cfg = dict(CONFIG)
    cfg.update(taker_fee=0.0, slippage=0.0, use_funding=False,
               min_trades_train=15, min_trades_oos=15, max_hold_bars=24, train_frac=0.6)
    passed = []

    seeds = [1, 11, 21, 31, 41]
    pool, fam_pool = [], {}
    for sd in seeds:
        fe = _family_evs(_gen_random_walk(n=4000, seed=sd), cfg)
        for fam, evs in fe.items():
            fam_pool.setdefault(fam, []).extend(evs)
            pool.extend(evs)
    grand = float(np.mean(pool))
    ok1 = abs(grand) < 0.001
    passed.append(ok1)
    print(f"\n[1] 隨機漫步x{len(seeds)}條路徑(應無 edge)→ 各家族跨路徑平均每筆EV:")
    for f, v in fam_pool.items():
        print(f"      {f:<6} 平均{np.mean(v)*100:+.3f}%   最大{np.max(v)*100:+.2f}%   ({len(v)}樣本)")
    print(f"    全體彙總平均每筆EV = {grand*100:+.3f}%(期望≈0)  →  {'PASS' if ok1 else 'FAIL'}")

    mr = _best_by_family(_gen_mean_revert(), cfg)
    ok2 = mr["均值回歸"] > 0.003 and mr["均值回歸"] > mr["趨勢"]
    passed.append(ok2)
    print(f"\n[2] 均值回歸數據 → 均值回歸最佳{mr['均值回歸']*100:+.2f}% vs 趨勢最佳{mr['趨勢']*100:+.2f}%")
    print(f"    期望:均值回歸為正且勝過趨勢  →  {'PASS' if ok2 else 'FAIL'}")

    tr = _best_by_family(_gen_trending(), cfg)
    ok3 = tr["趨勢"] > 0.003 and tr["趨勢"] > tr["均值回歸"]
    passed.append(ok3)
    print(f"\n[3] 趨勢數據 → 趨勢最佳{tr['趨勢']*100:+.2f}% vs 均值回歸最佳{tr['均值回歸']*100:+.2f}%")
    print(f"    期望:趨勢為正且勝過均值回歸  →  {'PASS' if ok3 else 'FAIL'}")

    df = _gen_trending()
    atr_full = atr(df, 14).values
    p = dict(dc_n=20, atr_mult=2.0, rr=2.0)
    cfg1 = dict(cfg); cfg1.update(taker_fee=0.0005, slippage=0.0002)
    ev0 = evaluate(df, s_donchian, p, atr_full, cfg, None)["ev"]
    ev1 = evaluate(df, s_donchian, p, atr_full, cfg1, None)["ev"]
    ok4 = ev1 < ev0
    passed.append(ok4)
    print(f"\n[4] 成本扣抵 → 零成本EV{ev0*100:+.3f}% vs 含費EV{ev1*100:+.3f}%  期望:含費較低  →  {'PASS' if ok4 else 'FAIL'}")

    times = np.array([1_600_000_000_000 + i * 8 * 3600 * 1000 for i in range(10)])
    rates = np.full(10, 0.001)
    lk = make_fund_lookup(times, rates)
    s = lk(times[0] - 1, times[3] + 1)
    ok5 = abs(s - 0.004) < 1e-9
    passed.append(ok5)
    print(f"\n[5] 資金費累加 → (t0-1,t3+1] 內4筆0.1% 加總={s*100:.3f}% (期望0.400%)  →  {'PASS' if ok5 else 'FAIL'}")

    df = _gen_random_walk(seed=7)
    atr_full = atr(df, 14).values
    fut_long = pd.Series(df["close"].shift(-1).values > df["close"].values, index=df.index).fillna(False)
    rets = run_backtest(df, fut_long, EMPTY(df), atr_full, 2.0, 1.5, cfg, None)
    ok6 = len(rets) > 0
    passed.append(ok6)
    print(f"\n[6] 引擎健全性 → 產生 {len(rets)} 筆交易、無例外  →  {'PASS' if ok6 else 'FAIL'}")

    print("\n" + "=" * 72)
    print(f" 結果:{sum(passed)}/{len(passed)} 通過")
    print("=" * 72)
    if all(passed):
        print("引擎正確:該有edge時抓得到、不該有時不亂報,成本與資金費確實計入。")
        print("可信任它在你本機跑真實數據的結論。")
    else:
        print("有測項未過,請把上面 FAIL 的項目貼回給我修正。")
    return all(passed)


def main():
    ap = argparse.ArgumentParser(description="binance perp multi-strategy EV research")
    ap.add_argument("--selftest", action="store_true", help="offline self-test (no network)")
    ap.add_argument("--symbols", nargs="+", help="e.g. BTCUSDT ETHUSDT")
    ap.add_argument("--intervals", nargs="+", help="e.g. 1h 4h")
    ap.add_argument("--days", type=int, help="lookback days")
    ap.add_argument("--workers", type=int, help="抓取階段平行度(預設1=序列;>1 啟用平行抓取+權重限流,PF-4)")
    ap.add_argument("--no-funding", action="store_true", help="disable funding cost")
    ap.add_argument("--no-pause", action="store_true",
                    help="階段1抓完資料後不暫停,直接進入回測運算(無人值守/管線用)")
    ap.add_argument("--wf-mode", choices=["single", "anchored"],
                    help="walk-forward 模式覆寫:single=一刀切(舊行為,與舊 results 可比)/anchored=錨定式多折(預設,見 CONFIG.wf_mode)")
    ap.add_argument("--wf-folds", type=int, help="anchored 目標折數覆寫(CONFIG.wf_folds;測試區太短會自動減折)")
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
    if args.wf_mode and args.wf_mode != cfg.get("wf_mode"):
        print(f"⚠ walk-forward 模式覆寫:CONFIG.wf_mode={cfg.get('wf_mode')!r} → {args.wf_mode!r}(輸出與另一模式的 results 不可直接比較)")
        cfg["wf_mode"] = args.wf_mode
    if args.wf_folds:
        if args.wf_folds < 1:
            print("[錯誤] --wf-folds 必須 ≥1"); sys.exit(2)
        print(f"⚠ walk-forward 折數覆寫:CONFIG.wf_folds={cfg.get('wf_folds')} → {args.wf_folds}")
        cfg["wf_folds"] = args.wf_folds

    print("Binance perp multi-strategy EV research")
    print("symbols=%s intervals=%s days=%s taker=%.3f%% slippage=%.3f%% funding=%s exit=%s" % (
        cfg["symbols"], cfg["intervals"], cfg["lookback_days"],
        cfg["taker_fee"] * 100, cfg["slippage"] * 100, "ON" if cfg["use_funding"] else "OFF",
        "TRAIL (trend/mom)" if cfg.get("exit_trail") else "fixed"))
    print("walk-forward=%s folds=%s min_test_bars=%s train_frac=%s" % (
        cfg.get("wf_mode", "single"), cfg.get("wf_folds"), cfg.get("wf_min_test_bars"), cfg.get("train_frac")))
    try:
        run_live(cfg)
    except KeyboardInterrupt:
        print("\nInterrupted. Cached data will speed up next run.")


if __name__ == "__main__":
    main()
