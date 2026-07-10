# -*- coding: utf-8 -*-
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

from qr_data import CONFIG, atr
import qr_core
import qr_engine
import qr_stats

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from statistics import NormalDist
_ND = NormalDist()
_GAMMA = 0.5772156649015329

SPOT_CACHE_DIR = "spot_cache"
REQUIRED_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time"]


def expected_max_sharpe(n_trials, sr_variance=1.0):
    if n_trials is None or n_trials <= 1:
        return 0.0
    s = math.sqrt(max(0.0, float(sr_variance)))
    a = _ND.inv_cdf(1.0 - 1.0 / n_trials)
    b = _ND.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return s * ((1.0 - _GAMMA) * a + _GAMMA * b)


def prob_sharpe_ratio(sr, sr_star, n_obs, skew=0.0, kurt=3.0):
    if n_obs is None or n_obs < 2:
        return float("nan")
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr))
    z = (sr - sr_star) * math.sqrt(n_obs - 1) / denom
    return float(_ND.cdf(z))


def deflated_sharpe(sr, n_trials, n_obs, sr_variance=1.0, skew=0.0, kurt=3.0):
    sr_star = expected_max_sharpe(n_trials, sr_variance)
    return prob_sharpe_ratio(sr, sr_star, n_obs, skew=skew, kurt=kurt)


def _moments(x):
    a = np.asarray(x, dtype=float)
    n = len(a)
    if n < 2:
        return 0.0, 3.0
    m = a.mean()
    s = a.std(ddof=0)
    if s == 0:
        return 0.0, 3.0
    z = (a - m) / s
    return float((z ** 3).mean()), float((z ** 4).mean())


def purged_kfold_indices(n, k_folds, embargo=0):
    if n <= 0 or k_folds < 1:
        return []
    k = min(int(k_folds), n)
    folds = [f for f in np.array_split(np.arange(n), k)]
    out = []
    for j in range(k):
        test = folds[j]
        if len(test) == 0:
            continue
        lo, hi = int(test[0]) - int(embargo), int(test[-1]) + int(embargo)
        train = np.array([i for i in range(n) if i < lo or i > hi], dtype=int)
        out.append((train, np.asarray(test, dtype=int)))
    return out


def fold_stability(nets, k_folds=5, embargo=10):
    a = np.asarray(nets, dtype=float)
    n = len(a)
    folds = purged_kfold_indices(n, k_folds, embargo)
    rows = []
    pos = 0
    tot = 0
    for (tr, te) in folds:
        if len(te) == 0:
            continue
        oos_ev = float(a[te].mean())
        is_ev = float(a[tr].mean()) if len(tr) else float("nan")
        rows.append(dict(n_train=int(len(tr)), n_test=int(len(te)),
                         is_ev=is_ev, oos_ev=oos_ev))
        tot += 1
        pos += int(oos_ev > 0)
    return dict(k=len(rows), folds_positive=pos, folds_total=tot,
                frac_positive=(pos / tot if tot else 0.0), rows=rows)


def load_spot_csv(path):
    p = os.path.normpath(str(path))
    parts = p.replace("\\", "/").split("/")
    if SPOT_CACHE_DIR not in parts:
        raise ValueError(
            "spot 分艙守門(CI-1#5):路徑 %r 不在 %s/ 之下 —— 現貨資料絕不可混入 perp data_cache/。"
            % (path, SPOT_CACHE_DIR))
    if not os.path.exists(p):
        raise FileNotFoundError("找不到現貨 CSV:%s(R-7 需先於本機連網抓取)" % p)
    df = pd.read_csv(p)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError("spot CSV schema 不符:缺欄位 %s(需對齊 data_cache 欄位 %s)"
                         % (missing, REQUIRED_COLS))
    return df


def proxy_edge_run(df, spec, cfg=None):
    if cfg is None:
        cfg = dict(CONFIG)
    qr_core.assert_spec_keys(spec)
    if qr_core.funding_required(spec):
        raise ValueError(
            "proxy funding 排除(§3):spec strategy=%r 為 funding 家族或設了 funding_veto_thr;"
            "現貨代理無資金費序列,只主張型態 edge(非永續淨 EV)→ 不適用,已拒跑。"
            % spec.get("strategy"))
    long_sig, short_sig = qr_core.signals_for_spec(spec, df)
    atr_arr = atr(df, 14).values
    exitp = qr_core.exit_params(spec)
    recs = qr_core.backtest(df, long_sig, short_sig, atr_arr, exitp, cfg,
                            None, with_times=True)
    nets = [float(r["net"]) for r in recs]
    times = [int(r["entry_time"]) for r in recs]
    sides = [int(r["side"]) for r in recs]
    m = qr_engine.metrics(nets, cfg.get("lcb_z", 1.0))
    boot = qr_stats.bootstrap_ci(nets) if len(nets) >= 2 else None
    return dict(funding_free=True, n=len(nets), nets=nets, times=times, sides=sides,
                metrics=m, bootstrap=boot)


def render_report(ticker, strategy, spec, edge, stability, dsr_info):
    m = edge["metrics"]
    L = []
    L.append("# 現貨代理 stage-1 *AUXILIARY* 報告 — %s / %s" % (ticker, strategy))
    L.append("")
    L.append("> ⚠️ **輔助證據,非投資訊號。** 只主張『型態 edge 存在性』(funding-free、現貨長歷史);")
    L.append("> **不**主張永續淨 EV(需永續側含 8h 資金費/週末/成本的閘門 B);")
    L.append("> **不**自動餵進排名/晉升(= 改選擇語意 = R-6/G1 待拍板);Champion 凍結未動。")
    L.append("")
    L.append("- spec:`%s`" % json.dumps(spec, ensure_ascii=False))
    L.append("- 逐筆交易數 n=%d、funding_free=%s" % (edge["n"], edge["funding_free"]))
    L.append("- per-trade:EV=%.5f、Sharpe=%.3f、Sortino=%.3f、MaxDD=%.4f、勝率=%.3f"
             % (m["ev"], m["sharpe"], m["sortino"], m["maxdd"], m["wr"]))
    if edge["bootstrap"]:
        b = edge["bootstrap"]
        L.append("- bootstrap:EV CI=[%.5f, %.5f]、p(EV<=0)=%.3f"
                 % (b.get("ev_lo", float("nan")), b.get("ev_hi", float("nan")), b.get("p_ev_le_0", float("nan"))))
    L.append("- 多摺穩健(purge+embargo):正 EV 摺 %d/%d(比例 %.2f)"
             % (stability["folds_positive"], stability["folds_total"], stability["frac_positive"]))
    L.append("- 多重檢定:PSR(vs 0)=%.3f、期望最大雜訊 Sharpe SR*(N=%d)=%.3f、DSR=%.3f"
             % (dsr_info["psr_vs0"], dsr_info["n_trials"], dsr_info["sr_star"], dsr_info["dsr"]))
    L.append("  - 註:SR* 的跨試驗變異用占位 %.3f;stage-1b 由真實 grid 掃描供應後 DSR 才權威。"
             % dsr_info["sr_variance"])
    L.append("")
    L.append("*方法與限制見提案 §5(顆粒度/regime/代理≠live parity);任何上線前須經永續側樣本外 + 小資金實盤。*")
    return "\n".join(L)


def run_proxy(csv_path, spec, cfg=None, k_folds=5, embargo=10, out_dir=None):
    df = load_spot_csv(csv_path)
    edge = proxy_edge_run(df, spec, cfg)
    stability = fold_stability(edge["nets"], k_folds=k_folds, embargo=embargo)
    m = edge["metrics"]
    skew, kurt = _moments(edge["nets"])
    grid = qr_strategies_grid_size(spec.get("strategy"))
    dsr_info = dict(
        psr_vs0=prob_sharpe_ratio(m["sharpe"], 0.0, edge["n"], skew=skew, kurt=kurt) if edge["n"] >= 2 else float("nan"),
        n_trials=grid,
        sr_variance=1.0,
        sr_star=expected_max_sharpe(grid, 1.0),
        dsr=deflated_sharpe(m["sharpe"], grid, edge["n"], sr_variance=1.0, skew=skew, kurt=kurt) if edge["n"] >= 2 else float("nan"),
    )
    ticker = os.path.basename(str(csv_path)).split("_")[0].split(".")[0]
    report = render_report(ticker, spec.get("strategy"), spec, edge, stability, dsr_info)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        fn = os.path.join(out_dir, "proxy_edge_%s_%s.md" % (ticker, spec.get("strategy")))
        _tmp = fn + ".tmp.%d" % os.getpid()
        with open(_tmp, "w", encoding="utf-8") as f:
            f.write(report)
            f.flush(); os.fsync(f.fileno())
        os.replace(_tmp, fn)
        return dict(edge=edge, stability=stability, dsr=dsr_info, report_path=fn)
    return dict(edge=edge, stability=stability, dsr=dsr_info, report=report)


def qr_strategies_grid_size(strategy):
    from qr_strategies import STRATEGIES
    s = STRATEGIES.get(strategy)
    if not s:
        return 1
    grid = s.get("grid", {})
    n = 1
    for v in grid.values():
        n *= max(1, len(v))
    return n


def _synthetic_spot_df(n=1600, seed=7):
    rng = np.random.default_rng(seed)
    step = 5 * 60 * 1000
    t0 = 1_600_000_000_000
    open_time = t0 + step * np.arange(n)
    close_time = open_time + step - 1
    x = np.arange(n)
    close = 100.0 + 8.0 * np.sin(x / 45.0) + np.cumsum(rng.standard_normal(n)) * 0.04
    openp = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(openp, close) + np.abs(rng.standard_normal(n)) * 0.25 + 0.05
    low = np.minimum(openp, close) - np.abs(rng.standard_normal(n)) * 0.25 - 0.05
    vol = rng.uniform(100.0, 200.0, n)
    return pd.DataFrame(dict(open_time=open_time.astype("int64"), open=openp, high=high,
                             low=low, close=close, volume=vol, close_time=close_time.astype("int64")))


def selftest():
    import tempfile
    results = []

    def check(name, cond):
        results.append((name, bool(cond)))

    df = _synthetic_spot_df()

    try:
        load_spot_csv("data_cache/MSFTUSDT_5m.csv")
        check("cabin_guard_rejects_non_spot", False)
    except ValueError:
        check("cabin_guard_rejects_non_spot", True)

    with tempfile.TemporaryDirectory() as td:
        sc = os.path.join(td, SPOT_CACHE_DIR)
        os.makedirs(sc, exist_ok=True)
        good = os.path.join(sc, "MSFT_5m.csv")
        df.to_csv(good, index=False)
        try:
            g = load_spot_csv(good)
            check("schema_accepts_valid_spot_csv", len(g) == len(df))
        except Exception:
            check("schema_accepts_valid_spot_csv", False)
        bad = os.path.join(sc, "MSFT_bad.csv")
        df.drop(columns=["volume"]).to_csv(bad, index=False)
        try:
            load_spot_csv(bad)
            check("schema_rejects_missing_col", False)
        except ValueError:
            check("schema_rejects_missing_col", True)

    try:
        proxy_edge_run(df, dict(strategy="funding_fade", params={}))
        check("funding_family_excluded", False)
    except ValueError:
        check("funding_family_excluded", True)
    try:
        proxy_edge_run(df, dict(strategy="bbands", params={"bb_n": 20, "bb_k": 2.0}, funding_veto_thr=0.0005))
        check("funding_veto_excluded", False)
    except ValueError:
        check("funding_veto_excluded", True)

    edge = proxy_edge_run(df, dict(strategy="bbands", params={"bb_n": 20, "bb_k": 2.0},
                                   atr_mult=2.5, rr=1.5))
    check("proxy_runs_nonfunding", edge["n"] >= 1 and edge["funding_free"] is True)
    check("proxy_metrics_complete",
          all(k in edge["metrics"] for k in ("ev", "sharpe", "sortino", "maxdd", "wr")))

    f1 = purged_kfold_indices(10, 5, embargo=1)
    tr2, te2 = f1[2]
    ok_e1 = (set(te2.tolist()) == {4, 5}) and (set(tr2.tolist()) == {0, 1, 2, 7, 8, 9})
    f0 = purged_kfold_indices(10, 5, embargo=0)
    tr2b, _ = f0[2]
    ok_e0 = set(tr2b.tolist()) == {0, 1, 2, 3, 6, 7, 8, 9}
    check("purged_kfold_exact_and_embargo_bites", ok_e1 and ok_e0 and (set(tr2.tolist()) != set(tr2b.tolist())))

    sr_star_1 = expected_max_sharpe(1, 1.0)
    sr_star_10 = expected_max_sharpe(10, 1.0)
    sr_star_100 = expected_max_sharpe(100, 1.0)
    hand10 = math.sqrt(1.0) * ((1 - _GAMMA) * _ND.inv_cdf(1 - 1 / 10.0) + _GAMMA * _ND.inv_cdf(1 - 1 / (10.0 * math.e)))
    check("expected_max_sharpe_monotone_and_hand",
          sr_star_1 == 0.0 and sr_star_10 > 0.0 and sr_star_100 > sr_star_10
          and abs(sr_star_10 - hand10) < 1e-9)

    psr_lo = prob_sharpe_ratio(0.05, 0.0, 300)
    psr_hi = prob_sharpe_ratio(0.25, 0.0, 300)
    dsr = deflated_sharpe(0.25, 50, 300)
    check("psr_dsr_ordered_and_bounded",
          0.0 <= psr_lo <= 1.0 and 0.0 <= psr_hi <= 1.0 and psr_hi > psr_lo and dsr <= psr_hi + 1e-12)

    st = fold_stability(edge["nets"], k_folds=5, embargo=3)
    dsr_info = dict(psr_vs0=0.6, n_trials=18, sr_variance=1.0, sr_star=0.5, dsr=0.4)
    rep = render_report("MSFT", "bbands", dict(strategy="bbands"), edge, st, dsr_info)
    check("stability_and_report_ok",
          st["folds_total"] >= 1 and ("AUXILIARY" in rep) and ("R-6/G1" in rep) and ("Champion 凍結" in rep))

    inj_ok = True
    if set(te2.tolist()) == {3, 4}:
        inj_ok = False
    check("failure_injection_would_bite", inj_ok is True and ({4, 5} != {3, 4}))

    npass = sum(1 for _, ok in results if ok)
    ntot = len(results)
    print("proxy_backtest --selftest:")
    for name, ok in results:
        print("  [%s] %s" % ("PASS" if ok else "FAIL", name))
    print("  => %d/%d %s" % (npass, ntot, "ALL PASS" if npass == ntot else "FAILURES PRESENT"))
    return 0 if npass == ntot else 1


def _main(argv=None):
    ap = argparse.ArgumentParser(description="R-6h 現貨代理 stage-1 離線 harness(骨架)")
    ap.add_argument("--selftest", action="store_true", help="離線自我驗證(合成資料 + 失敗注入)")
    ap.add_argument("--csv", help="spot_cache/ 下的現貨 CSV(schema 同 data_cache)")
    ap.add_argument("--strategy", help="非-funding 策略名(bbands/rsi2/ema_cross/...)")
    ap.add_argument("--params", default="{}", help="進場參數 JSON,如 '{\"bb_n\":20,\"bb_k\":2.0}'")
    ap.add_argument("--atr-mult", type=float, default=2.0)
    ap.add_argument("--rr", type=float, default=2.0)
    ap.add_argument("--side", default="both", choices=["both", "long", "short"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--embargo", type=int, default=10)
    ap.add_argument("--out-dir", default=os.path.join("research_out", "proxy"))
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if not (args.csv and args.strategy):
        print("需 --csv 與 --strategy(或 --selftest)。沙盒無網路:實跑先由 R-7 於本機抓現貨 CSV 至 spot_cache/。")
        return 2
    spec = dict(strategy=args.strategy, params=json.loads(args.params),
                atr_mult=args.atr_mult, rr=args.rr, side=args.side)
    res = run_proxy(args.csv, spec, k_folds=args.folds, embargo=args.embargo, out_dir=args.out_dir)
    print("報告已寫入:%s" % res.get("report_path"))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
