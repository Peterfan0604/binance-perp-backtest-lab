# -*- coding: utf-8 -*-
import numpy as np, pandas as pd
import qr_core as C, qr_strategies as S, qr_data as D

CFG0 = dict(taker_fee=0.0, slippage=0.0, max_hold_bars=48)
CFGc = dict(taker_fee=0.0005, slippage=0.0002, max_hold_bars=48)

def _mk_df(close, funding=None):
    close = np.asarray(close, float); n = len(close)
    op = np.r_[close[0], close[:-1]]
    hi = np.maximum(op, close) + 0.25; lo = np.minimum(op, close) - 0.25
    ot = np.arange(n) * 3600000; ct = ot + 3599999
    d = dict(open_time=ot, close_time=ct, open=op, high=hi, low=lo, close=close, volume=1.0)
    d["funding"] = (np.full(n, np.nan) if funding is None else np.asarray(funding, float))
    d["oi"] = np.nan
    return pd.DataFrame(d)

def _rw(n=600, seed=0, vol=0.6):
    rng = np.random.default_rng(seed)
    return 100 + np.cumsum(rng.normal(0, vol, n))

def test_parity_signal_mapping():
    close = _rw(seed=3)
    fund = 0.0005 * np.sin(np.arange(len(close)) / 5.0)
    seen_nonzero = False
    for strat, params, side in [("rsi2", {"rsi_buy": 15, "trend_len": 100}, "both"),
                                ("donchian", {"dc_n": 20}, "both"),
                                ("ema_cross", {"fast": 10, "slow": 50}, "long"),
                                ("funding_trend", {"fund_thr": 0.0002, "ema_len": 50}, "both")]:
        spec = dict(strategy=strat, params=params, side=side)
        for k in range(300, 560, 37):
            df = _mk_df(close[:k + 1], fund[:k + 1])
            d, _, _ = C.signal_latest(spec, df)
            closed = df.iloc[:-1].reset_index(drop=True)
            fn = S.STRATEGIES[strat]["fn"]
            ls, ss = fn(closed, **C.split_entry_params(fn, params))
            i = len(closed) - 1
            L = bool(np.asarray(ls)[i]); Sx = bool(np.asarray(ss)[i])
            if side == "long": Sx = False
            elif side == "short": L = False
            exp = 1 if (L and not Sx) else (-1 if (Sx and not L) else 0)
            assert d == exp, f"parity break {strat}@{k}: live={d} research={exp}"
            seen_nonzero = seen_nonzero or (exp != 0)
    assert seen_nonzero, "test vacuous: no signal ever fired"

def test_parity_exit_params_roundtrip():
    spec = dict(family="trend", atr_mult=2.0, rr=1.5, exit_mode="trail", be_trigger=1.0, trail_k=3.0)
    ep = C.exit_params(spec)
    assert ep["exit_mode"] == "trail" and ep["be_trigger"] == 1.0 and ep["trail_k"] == 3.0
    assert ep["atr_mult"] == 2.0 and ep["rr"] == 1.5
    spec2 = dict(family="mean_reversion", atr_mult=2.5, rr=1.0, exit_mode="fixed", be_trigger=0.0, trail_k=0.0)
    ep2 = C.exit_params(spec2)
    assert ep2["exit_mode"] == "fixed" and ep2["be_trigger"] == 0.0 and ep2["trail_k"] == 0.0

def test_no_lookahead_structural():
    close = _rw(n=600, seed=7); fund = 0.0005 * np.sin(np.arange(600) / 7.0)
    df = _mk_df(close, fund)
    df2 = df.copy()
    df2.loc[560:, "close"] += 40.0; df2.loc[560:, "high"] += 40.0; df2.loc[560:, "low"] += 40.0
    for strat in S.STRATEGIES:
        fn = S.STRATEGIES[strat]["fn"]
        p0 = {k: v[0] for k, v in S.STRATEGIES[strat]["grid"].items()}
        a, _ = fn(df, **C.split_entry_params(fn, p0))
        b, _ = fn(df2, **C.split_entry_params(fn, p0))
        a = np.asarray(a, bool); b = np.asarray(b, bool)
        assert (a[:500] == b[:500]).all(), f"look-ahead in {strat}: past signal moved when future changed"

def test_entry_is_next_bar_open():
    df = _mk_df(np.full(12, 100.0)); n = len(df)
    ls = np.zeros(n, bool); ss = np.zeros(n, bool); ls[3] = True
    atr = np.full(n, 1.0)
    recs = C.backtest(df, ls, ss, atr, dict(atr_mult=2, rr=2, exit_mode="fixed", be_trigger=0, trail_k=0),
                      CFG0, None, with_times=True)
    assert recs, "no trade generated"
    assert recs[0]["entry_time"] == int(df["open_time"].iloc[4]), "entry must be at bar i+1 open"

def test_backtest_ledger_exposes_entry_exit_px():
    df = _mk_df(np.full(12, 100.0)); n = len(df)
    ls = np.zeros(n, bool); ss = np.zeros(n, bool); ls[3] = True
    atr = np.full(n, 1.0)
    ep = dict(atr_mult=2, rr=2, exit_mode="fixed", be_trigger=0, trail_k=0)
    recs = C.backtest(df, ls, ss, atr, ep, CFG0, None, with_times=True)
    assert recs, "no trade generated"
    r0 = recs[0]
    assert "entry_px" in r0 and "exit_px" in r0, "ledger must expose entry_px/exit_px (C-1 d-A)"
    assert abs(r0["entry_px"] - float(df["open"].iloc[4])) < 1e-9, "entry_px must equal bar i+1 open"
    i_sig = 3; e_idx = 4
    h = df["high"].values; l = df["low"].values; c = df["close"].values; o = df["open"].values
    _, xp, _ = C.simulate_exit(1, e_idx, r0["entry_px"], atr[i_sig], h, l, c, o, n,
                               ep["atr_mult"], ep["rr"], CFG0["max_hold_bars"],
                               ep["exit_mode"], ep["be_trigger"], ep["trail_k"])
    assert abs(r0["exit_px"] - float(xp)) < 1e-9, (r0["exit_px"], xp)
    assert r0["entry_px"] > 0 and r0["exit_px"] > 0
    flat = C.backtest(df, ls, ss, atr, ep, CFG0, None)
    assert isinstance(flat[0], float), "with_times=False must stay list[float]"

def test_stop_loss_fixed_hit():
    h = np.array([100.5, 99.0]); l = np.array([99.6, 97.0]); c = np.array([100.0, 98.0]); o = np.array([100.0, 99.0])
    xi, xp, r = C.simulate_exit(1, 0, 100.0, 1.0, h, l, c, o, 2, 2.0, 2.0, 5, "fixed", 0.0, 0.0)
    assert (xi, xp, r) == (1, 98.0, "stop"), (xi, xp, r)

def test_stop_gap_through_fills_at_open():
    h = np.array([100.5, 97.0]); l = np.array([99.6, 95.0]); c = np.array([100.0, 96.0]); o = np.array([100.0, 96.0])
    assert C.simulate_exit(1, 0, 100.0, 1.0, h, l, c, o, 2, 2.0, 2.0, 5, "fixed", 0.0, 0.0) == (1, 96.0, "stop")
    hs = np.array([100.5, 105.0]); ls_ = np.array([99.6, 103.0]); cs = np.array([100.0, 104.0]); os_ = np.array([100.0, 104.0])
    assert C.simulate_exit(-1, 0, 100.0, 1.0, hs, ls_, cs, os_, 2, 2.0, 2.0, 5, "fixed", 0.0, 0.0) == (1, 104.0, "stop")
    h2 = np.array([100.5, 99.0]); l2 = np.array([99.6, 97.0]); c2 = np.array([100.0, 98.0]); o2 = np.array([100.0, 99.0])
    assert C.simulate_exit(1, 0, 100.0, 1.0, h2, l2, c2, o2, 2, 2.0, 2.0, 5, "fixed", 0.0, 0.0) == (1, 98.0, "stop")

def test_trend_trail_no_tp_but_trailing_stop():
    sl, tp = C.initial_sl_tp(1, 100.0, 1.0, 2.0, 2.0, "trail")
    assert tp is None and abs(sl - 98.0) < 1e-9
    nsl = C.updated_stop(1, 98.0, 100.0, 106.0, 1.0, 1.0, 3.0, "trail")
    assert nsl > 98.0

def test_momentum_trail_tp_has_tp_and_trailing_stop():
    sl, tp = C.initial_sl_tp(1, 100.0, 1.0, 2.0, 2.0, "trail_tp")
    assert abs(sl - 98.0) < 1e-9 and tp is not None and abs(tp - 104.0) < 1e-9
    nsl = C.updated_stop(1, 98.0, 100.0, 106.0, 1.0, 1.0, 3.0, "trail_tp")
    assert nsl > 98.0
    h = np.array([100.4, 105.0]); l = np.array([99.7, 99.0]); c = np.array([100.1, 104.0]); o = np.array([100.1, 104.5])
    xi, xp, r = C.simulate_exit(1, 0, 100.0, 1.0, h, l, c, o, 2, 2.0, 2.0, 5, "trail_tp", 1.0, 3.0)
    assert r == "take_profit" and abs(xp - 104.0) < 1e-9

def test_exit_candidates_three_modes():
    cands = C.exit_candidates({"trail_be": 1.0, "trail_k": 3.0})
    modes = [c["exit_mode"] for c in cands]
    assert modes == ["fixed", "trail", "trail_tp"]
    assert cands[0]["be_trigger"] == 0.0 and cands[0]["trail_k"] == 0.0
    assert cands[1]["be_trigger"] == 1.0 and cands[1]["trail_k"] == 3.0
    assert cands[2]["be_trigger"] == 1.0 and cands[2]["trail_k"] == 3.0

def test_momentum_family_maps_to_trail_tp():
    assert C.default_exit("動能", True)["exit_mode"] == "trail_tp"
    assert C.default_exit("momentum", True)["exit_mode"] == "trail_tp"
    assert C.default_exit("趨勢", True)["exit_mode"] == "trail"
    assert C.default_exit("trend", True)["exit_mode"] == "trail"
    assert C.default_exit("mean_reversion", True)["exit_mode"] == "fixed"

def test_time_stop_terminates():
    df = _mk_df(np.full(8, 100.0))
    xi, xp, r = C.simulate_exit(1, 0, 100.0, 1.0, df["high"].values, df["low"].values, df["close"].values,
                                df["open"].values, len(df), 2.0, 2.0, 3, "fixed", 0.0, 0.0)
    assert r == "time_stop" and xi == 3

def test_cost_reduces_return():
    assert C.trade_cost(CFGc) > 0
    ot = np.array([0, 1]); ct = np.array([0, 1])
    n0 = C.net_return(1, 0, 1, 100.0, 101.0, ot, ct, 0.0, None)
    n1 = C.net_return(1, 0, 1, 100.0, 101.0, ot, ct, C.trade_cost(CFGc), None)
    assert n1 < n0 and abs((n0 - n1) - C.trade_cost(CFGc)) < 1e-12

def test_funding_sign_and_8h_accrual():
    ot = np.array([0, 1]); ct = np.array([0, 1])
    def lk(a, b): return 0.004
    assert abs(C.net_return(1, 0, 1, 100.0, 100.0, ot, ct, 0.0, lk) - (-0.004)) < 1e-12
    assert abs(C.net_return(-1, 0, 1, 100.0, 100.0, ot, ct, 0.0, lk) - (0.004)) < 1e-12
    try:
        from qr_engine import make_fund_lookup
    except Exception:
        return
    t = np.array([i * 8 * 3600 * 1000 for i in range(10)], dtype="int64")
    f = make_fund_lookup(t, np.full(10, 0.001))
    assert abs(f(int(t[0]) - 1, int(t[3]) + 1) - 0.004) < 1e-9

def test_funding_attach_no_future_leak():
    close = _rw(n=200, seed=1); df = _mk_df(close)
    ft = np.array([5 * 3600000, 60 * 3600000, 140 * 3600000], dtype="int64")
    fr = np.array([0.001, -0.002, 0.0005])
    out = D.attach_funding_oi(df[["open_time","close_time","open","high","low","close","volume"]].copy(), ft, fr, None)
    for i in [0, 4, 5, 59, 60, 139, 140, 199]:
        ot = out["open_time"].iloc[i]; fv = out["funding"].iloc[i]
        prior = fr[ft <= ot]
        if len(prior) == 0:
            assert pd.isna(fv)
        else:
            assert abs(fv - prior[-1]) < 1e-12, f"future funding leak at bar {i}"

def test_backtest_skips_nonfinite_atr():
    df = _mk_df(np.full(12, 100.0)); n = len(df)
    ls = np.zeros(n, bool); ss = np.zeros(n, bool); ls[3] = True
    e_open = int(df["open_time"].iloc[4])
    for bad in (np.nan, 0.0, -1.0):
        atr = np.full(n, 1.0); atr[3] = bad
        recs = C.backtest(df, ls, ss, atr, dict(atr_mult=2, rr=2, exit_mode="fixed", be_trigger=0, trail_k=0),
                          CFG0, None, with_times=True)
        assert all(r["entry_time"] != e_open for r in recs), f"entered on bad ATR={bad}"
    atr = np.full(n, 1.0)
    recs = C.backtest(df, ls, ss, atr, dict(atr_mult=2, rr=2, exit_mode="fixed", be_trigger=0, trail_k=0),
                      CFG0, None, with_times=True)
    assert any(r["entry_time"] == e_open for r in recs), "finite ATR should allow entry (control)"

def test_atr_is_finite_from_first_bar():
    df = _mk_df(_rw(n=50, seed=9))
    a = D.atr(df, 14).values
    assert np.isfinite(a[0]) and a[0] > 0

def test_make_spec_exit_param_parity():
    try:
        import qr_portfolio as P
    except Exception:
        return
    sp = P.make_spec("AAAUSDT", "1h", "ema_cross", "trend",
                     {"fast": 10, "slow": 100, "atr_mult": 2.0, "rr": 1.5}, {"n": 30},
                     exit=dict(exit_mode="trail", be_trigger=1.0, trail_k=3.0))
    ep = C.exit_params(sp)
    assert ep["exit_mode"] == "trail" and ep["be_trigger"] == 1.0 and ep["trail_k"] == 3.0
    assert ep["atr_mult"] == 2.0 and ep["rr"] == 1.5
    from qr_data import CONFIG as _CFG
    exp = C.default_exit("trend", _CFG.get("exit_trail", False), _CFG.get("trail_be", 1.0), _CFG.get("trail_k", 3.0))
    sp2 = P.make_spec("AAAUSDT", "1h", "ema_cross", "trend",
                      {"fast": 10, "slow": 100, "atr_mult": 2.0, "rr": 1.5}, {"n": 30})
    assert sp2["exit_mode"] == exp["exit_mode"], "G1-1 fix: make_spec fallback must derive exit from CONFIG.exit_trail"
    assert sp2["be_trigger"] == exp["be_trigger"] and sp2["trail_k"] == exp["trail_k"]
    if _CFG.get("exit_trail", False):
        assert sp2["exit_mode"] == "trail", "G1-1 fix: trend lane under exit_trail=True must fall back to trail, not fixed"


def test_funding_veto_logic():
    L = np.array([True, True, True, True]); S = np.array([True, True, True, True])
    f = np.array([0.001, -0.001, 0.0, np.nan]); thr = 0.0005
    L2, S2 = C.apply_funding_veto(L, S, f, thr)
    assert list(L2) == [False, True, True, True]
    assert list(S2) == [True, False, True, True]
    L3, S3 = C.apply_funding_veto(L, S, f, None)
    assert list(L3) == [True]*4 and list(S3) == [True]*4

def test_signals_for_spec_parity_and_veto():
    close = _rw(seed=5); fund = np.where(np.arange(len(close)) % 2 == 0, 0.002, -0.002)
    base = dict(strategy="rsi2", params={"rsi_buy": 15, "trend_len": 100}, side="both")
    veto = dict(base, funding_veto_thr=0.0005); seen = False
    for k in range(300, 560, 41):
        df = _mk_df(close[:k+1], fund[:k+1])
        closed = df.iloc[:-1].reset_index(drop=True); i = len(closed)-1
        for spec in (base, veto):
            d,_,_ = C.signal_latest(spec, df)
            L,Sx = C.signals_for_spec(spec, closed)
            exp = 1 if (bool(L[i]) and not bool(Sx[i])) else (-1 if (bool(Sx[i]) and not bool(L[i])) else 0)
            assert d == exp
        dv,_,_ = C.signal_latest(veto, df); db,_,_ = C.signal_latest(base, df)
        assert dv == 0 or dv == db
        seen = seen or (db != 0)
    assert seen, "test vacuous: base never signalled"

def test_maker_fill_model_nonfill_and_cost_not_optimistic():
    cfg_t = dict(CFG0, fill_model="taker", taker_fee=0.0005, maker_fee=0.0002, slippage=0.0002)
    cfg_m = dict(cfg_t, fill_model="maker")
    assert C.trade_cost(cfg_m) > 0
    assert abs(C.trade_cost(cfg_m) - (0.0002 + 0.0005 + 0.0002)) < 1e-12
    n = 14
    close = np.array([100.0]*4 + [101.0]*(n-4))
    op = np.r_[close[0], close[:-1]]; hi = np.maximum(op, close)+0.2; lo = np.minimum(op, close)-0.0
    lo[4] = 100.5
    ot = np.arange(n)*3600000; ct = ot+3599999
    df = pd.DataFrame(dict(open_time=ot, close_time=ct, open=op, high=hi, low=lo, close=close, volume=1.0, funding=np.nan, oi=np.nan))
    ls = np.zeros(n, bool); ss = np.zeros(n, bool); ls[3] = True; atr = np.full(n, 1.0)
    ep = dict(atr_mult=2, rr=2, exit_mode="fixed", be_trigger=0, trail_k=0)
    rec_t = C.backtest(df, ls, ss, atr, ep, cfg_t, None, with_times=True)
    rec_m = C.backtest(df, ls, ss, atr, ep, cfg_m, None, with_times=True)
    assert len(rec_t) == 1
    assert len(rec_m) == 0

def test_close_only_suppresses_entries():
    close = _rw(seed=11); fund = 0.0005 * np.sin(np.arange(len(close)) / 5.0)
    base = dict(strategy="rsi2", params={"rsi_buy": 15, "trend_len": 100}, side="both")
    co = dict(base, close_only=True)
    fired = False
    for k in range(300, 560, 37):
        df = _mk_df(close[:k + 1], fund[:k + 1]); closed = df.iloc[:-1].reset_index(drop=True)
        Lc, Sc = C.signals_for_spec(co, closed)
        assert not np.asarray(Lc).any() and not np.asarray(Sc).any()
        dco, _, _ = C.signal_latest(co, df); assert dco == 0
        Lb, Sb = C.signals_for_spec(base, closed)
        fired = fired or bool(np.asarray(Lb).any() or np.asarray(Sb).any())
    assert fired, "test vacuous: base spec never produced a signal"

def test_funding_required_and_assert_parity():
    mr = dict(id="X", strategy="rsi2", params={"rsi_buy": 5}, side="both")
    mr_veto = dict(mr, funding_veto_thr=0.0005)
    fund_fam = dict(id="Y", strategy="funding_trend", params={"fund_thr": 0.0003}, side="both")
    assert C.funding_required(mr) is False
    assert C.funding_required(mr_veto) is True and C.funding_required(fund_fam) is True
    df_f = _mk_df(_rw(n=80, seed=1), funding=0.0003 * np.ones(80))
    df_nf = _mk_df(_rw(n=80, seed=1))
    assert C.assert_funding_parity(mr_veto, df_f) is True
    assert C.assert_funding_parity(mr, df_nf) is True
    try:
        C.assert_funding_parity(mr_veto, df_nf); assert False, "should raise on missing funding for veto spec"
    except ValueError:
        pass


def test_maxdd_includes_initial_capital():
    try:
        from qr_engine import metrics, max_drawdown
    except Exception:
        return
    assert max_drawdown([]) == 0.0
    assert abs(max_drawdown([-0.10]) - 0.10) < 1e-12
    assert abs(metrics([-0.10])["maxdd"] - 0.10) < 1e-12
    assert abs(max_drawdown([-0.10, 0.05, 0.03]) - 0.10) < 1e-12
    assert abs(max_drawdown([-0.05, -0.08, 0.20]) - 0.13) < 1e-12
    assert abs(max_drawdown([0.01, 0.02, 0.03]) - 0.0) < 1e-12

def test_sortino_calmar_present_and_sane():
    try:
        from qr_engine import metrics
    except Exception:
        return
    import math
    m0 = metrics([])
    assert "sortino" in m0 and "calmar" in m0
    m = metrics([0.02, -0.01, 0.03, -0.02, 0.01])
    assert math.isfinite(m["sortino"]) and m["maxdd"] > 0
    assert abs(m["calmar"] - (m["total"] / m["maxdd"])) < 1e-9
    mp = metrics([0.01, 0.02])
    assert mp["sortino"] == float("inf") and mp["calmar"] == float("inf")

def test_dataqa_klines_detects_issues():
    try:
        import qr_dataqa as Q
    except Exception:
        return
    n = 120; step = 3600000
    ot = (np.arange(n) * step).astype("int64")
    close = 100 + np.cumsum(np.random.default_rng(0).normal(0, 0.5, n))
    op = np.r_[close[0], close[:-1]]
    hi = np.maximum(op, close) + 0.3; lo = np.minimum(op, close) - 0.3
    good = pd.DataFrame(dict(open_time=ot, open=op, high=hi, low=lo, close=close,
                             volume=1.0, close_time=ot + step - 1))
    now = int(ot[-1]) + step
    assert Q.check_klines(good, "1h", now_ms=now)["code"] == "DATA_OK"
    dup = good.copy(); dup.loc[50, "open_time"] = int(dup.loc[49, "open_time"])
    dup = dup.sort_values("open_time").reset_index(drop=True)
    assert Q.check_klines(dup, "1h", now_ms=now)["code"] == "DUP_TIMESTAMPS"
    bad = good.copy(); bad.loc[10, "high"] = float(bad.loc[10, "low"]) - 1.0
    assert Q.check_klines(bad, "1h", now_ms=now)["code"] == "OHLC_INVALID"
    miss = good.drop(index=60).reset_index(drop=True)
    rr = Q.check_klines(miss, "1h", now_ms=now)
    assert rr["code"] == "MISSING_BARS" and rr["missing_bars"] >= 1
    assert Q.check_klines(good.iloc[0:0], "1h")["code"] == "EMPTY"

def test_dataqa_cache_resolver():
    try:
        import qr_dataqa as Q
    except Exception:
        return
    import tempfile, os as _os
    d = tempfile.mkdtemp()
    for fn in ["kl_MUUSDT_15m_720d.csv", "kl_MUUSDT_15m_1900d.csv",
               "fund_MUUSDT_720d.csv", "kl_AVGOUSDT_1h_720d.csv"]:
        open(_os.path.join(d, fn), "w").write("open_time\n0\n")
    assert _os.path.basename(Q.find_kline_cache(d, "MUUSDT", "15m")) == "kl_MUUSDT_15m_1900d.csv"
    assert _os.path.basename(Q.find_kline_cache(d, "AVGOUSDT", "1h")) == "kl_AVGOUSDT_1h_720d.csv"
    assert Q.find_kline_cache(d, "NOPE", "1h") is None
    assert _os.path.basename(Q.find_funding_cache(d, "MUUSDT")) == "fund_MUUSDT_720d.csv"


def test_walkforward_full_sample_fit_flagged_invalid():
    try:
        from qr_engine import walkforward, rankable
    except Exception:
        return
    df = _mk_df(_rw(n=400, seed=11))
    spec = dict(fn=S.STRATEGIES["donchian"]["fn"], family="趨勢",
                grid=dict(dc_n=[20], atr_mult=[2.0], rr=[2.0]))
    cfg = dict(D.CONFIG, min_trades_train=10**9, min_trades_oos=1, optimize_exit=False,
               exit_trail=False, train_frac=0.6, taker_fee=0.0, slippage=0.0, use_funding=False)
    r = walkforward(df, "donchian", spec, cfg, None)
    assert r is not None
    assert r["validation_status"] == "INVALID"
    assert "FULL_SAMPLE_FIT" in r["rejection_reasons"]
    assert rankable(r) is False

def test_walkforward_valid_when_training_has_trades():
    try:
        from qr_engine import walkforward
    except Exception:
        return
    df = _mk_df(_rw(n=2000, seed=4))
    spec = dict(fn=S.STRATEGIES["donchian"]["fn"], family="趨勢",
                grid=dict(dc_n=[20], atr_mult=[2.0], rr=[2.0]))
    cfg = dict(D.CONFIG, min_trades_train=3, min_trades_oos=1, optimize_exit=False,
               exit_trail=False, train_frac=0.6, taker_fee=0.0, slippage=0.0, use_funding=False)
    r = walkforward(df, "donchian", spec, cfg, None)
    assert r is not None
    assert r["validation_status"] == "VALID"
    assert "FULL_SAMPLE_FIT" not in r["rejection_reasons"]
    assert r["note"].startswith("walk-forward OOS"), r["note"]
    assert r["wf"]["folds_valid"] >= 1 and r["wf"]["folds_valid"] == r["wf"]["folds"]

def test_rankable_hard_vs_soft_rejection_codes():
    try:
        from qr_engine import rankable
    except Exception:
        return
    assert rankable({"rejection_reasons": []}) is True
    assert rankable({"rejection_reasons": ["MT_FAIL"]}) is True
    assert rankable({"rejection_reasons": ["FULL_SAMPLE_FIT"]}) is False
    assert rankable({"rejection_reasons": ["INSUFFICIENT_OOS_TRADES"]}) is False
    assert rankable({"rejection_reasons": ["NEGATIVE_OOS_TOTAL"]}) is False
    assert rankable({"rejection_reasons": ["MT_FAIL", "NEGATIVE_OOS_TOTAL"]}) is False


def test_bootstrap_ci_reproducible_and_sane():
    try:
        import qr_stats as Q
    except Exception:
        return
    rng = np.random.default_rng(0)
    pos = rng.normal(0.01, 0.005, 400)
    a = Q.bootstrap_ci(pos, seed=7); b = Q.bootstrap_ci(pos, seed=7)
    assert a == b, "same input+seed must reproduce exactly"
    assert a["ev_lo"] > 0 and a["ev_ci_excludes_zero"] and a["p_ev_le_0"] < 0.05
    sym = rng.normal(0.0, 0.02, 400)
    c = Q.bootstrap_ci(sym, seed=7)
    assert (c["ev_lo"] <= 0 <= c["ev_hi"]) and not c["ev_ci_excludes_zero"]
    z = Q.bootstrap_ci([], seed=7)
    assert z["n"] == 0 and z["ev_ci_excludes_zero"] is False and z["p_ev_le_0"] == 1.0

def test_pnl_decomposition_adds_up():
    try:
        import qr_stats as Q
    except Exception:
        return
    cost = 0.0014
    without = np.array([0.02 - cost, -0.01 - cost, 0.005 - cost])
    funding = np.array([-0.001, 0.002, 0.0])
    with_f = without + funding
    d = Q.pnl_decomposition(with_f, without, cost)
    assert d["n"] == 3
    assert abs(d["funding"] - funding.sum()) < 1e-12
    assert abs(d["fees"] - (-cost * 3)) < 1e-12
    assert abs(d["direction"] - (0.02 - 0.01 + 0.005)) < 1e-12
    assert abs((d["direction"] + d["funding"] + d["fees"]) - d["net"]) < 1e-12
    try:
        Q.pnl_decomposition([0.1, 0.2], [0.1], cost)
        assert False, "length mismatch must raise"
    except ValueError:
        pass

def test_buy_hold_return():
    try:
        import qr_stats as Q
    except Exception:
        return
    assert abs(Q.buy_hold_return([100.0, 110.0]) - 0.10) < 1e-12
    assert abs(Q.buy_hold_return([100.0, 50.0]) - (-0.50)) < 1e-12
    assert Q.buy_hold_return([100.0]) == 0.0
    assert abs(Q.buy_hold_return([np.nan, 100.0, 0.0, 120.0]) - 0.20) < 1e-12


def test_cost_stress_closed_form_and_monotonic():
    try:
        import qr_stats as Q
    except Exception:
        return
    nets = [0.02, -0.01, 0.015, -0.005, 0.008]; cost = 0.0014
    base = float(np.mean(nets))
    d = {round(c["mult"], 1): c for c in Q.cost_stress(nets, cost, multipliers=(1.0, 1.5, 2.0))}
    assert abs(d[1.0]["ev"] - base) < 1e-12
    assert abs(d[1.5]["ev"] - (base - 0.5 * cost)) < 1e-12
    assert abs(d[2.0]["ev"] - (base - 1.0 * cost)) < 1e-12
    assert d[1.0]["ev"] > d[1.5]["ev"] > d[2.0]["ev"]
    assert abs(d[2.0]["total"] - d[2.0]["ev"] * len(nets)) < 1e-12
    assert Q.cost_stress([], cost)[0]["ev"] == 0.0


def test_breakeven_cost_mult():
    try:
        import qr_stats as Q
    except Exception:
        return
    cost = 0.0014
    arr = [0.01, 0.00, 0.02, -0.005, 0.009]; base = float(np.mean(arr))
    pos = Q.breakeven_cost_mult(arr, cost)
    assert abs(pos["breakeven_mult"] - (1.0 + base / cost)) < 1e-12 and pos["breakeven_mult"] > 1.0
    assert abs(pos["breakeven_cost"] - (cost + base)) < 1e-12
    neg = Q.breakeven_cost_mult([-0.01, 0.002, -0.003], cost)
    assert neg["breakeven_mult"] < 1.0
    assert Q.breakeven_cost_mult([0.01], 0.0)["breakeven_mult"] is None
    assert Q.breakeven_cost_mult([], cost)["n"] == 0


def test_cost_stress_matches_engine_rerun():
    try:
        import qr_stats as Q
    except Exception:
        return
    df = _mk_df(_rw(n=500, seed=2))
    fn = S.STRATEGIES["donchian"]["fn"]
    ls, ss = fn(df, **C.split_entry_params(fn, {"dc_n": 20}))
    atr = D.atr(df, 14).values
    ep = dict(atr_mult=2.0, rr=2.0, exit_mode="fixed", be_trigger=0, trail_k=0)
    cfg1 = dict(taker_fee=0.0005, slippage=0.0002, max_hold_bars=48)
    cfg2 = dict(taker_fee=0.0010, slippage=0.0004, max_hold_bars=48)
    nets1 = C.backtest(df, ls, ss, atr, ep, cfg1, None)
    nets2 = C.backtest(df, ls, ss, atr, ep, cfg2, None)
    assert len(nets1) == len(nets2) and len(nets1) >= 5
    cs = Q.cost_stress(nets1, C.trade_cost(cfg1), multipliers=(2.0,))
    assert abs(cs[0]["ev"] - float(np.mean(nets2))) < 1e-12


def test_long_short_split_identity_and_concentration():
    try:
        import qr_stats as Q
    except Exception:
        return
    nets  = [0.03, 0.02, -0.01, -0.04, 0.01, -0.02]
    sides = [1,    1,    1,     -1,    -1,   -1]
    r = Q.long_short_split(nets, sides)
    assert r["long"]["n"] == 3 and r["short"]["n"] == 3
    assert abs((r["long"]["total"] + r["short"]["total"]) - float(np.sum(nets))) < 1e-12
    assert abs(r["long"]["total"] - 0.04) < 1e-12 and abs(r["short"]["total"] - (-0.05)) < 1e-12
    assert r["short"]["total"] < 0 < r["long"]["total"]
    try:
        Q.long_short_split([0.1, 0.2], [1])
        assert False, "length mismatch must raise"
    except ValueError:
        pass


def test_registry_file_fingerprint_deterministic_and_sensitive():
    try:
        import qr_registry as R
    except Exception:
        return
    import tempfile, os as _os, hashlib
    d = tempfile.mkdtemp(); p = _os.path.join(d, "a.txt")
    open(p, "w").write("hello world\n")
    f1 = R.file_fingerprint(p); f2 = R.file_fingerprint(p)
    assert f1["exists"] and f1["sha256"] == f2["sha256"] and f1["bytes"] == f2["bytes"]
    assert R.sha256_file(p) == hashlib.sha256(open(p, "rb").read()).hexdigest()
    open(p, "w").write("hello world!\n")
    assert R.file_fingerprint(p)["sha256"] != f1["sha256"]
    assert R.file_fingerprint(_os.path.join(d, "nope.txt"))["exists"] is False

def test_registry_data_provenance_on_synthetic_csv():
    try:
        import qr_registry as R
    except Exception:
        return
    import tempfile, os as _os
    d = tempfile.mkdtemp()
    open(_os.path.join(d, "kl_FOOUSDT_1h_720d.csv"), "w").write(
        "open_time,open,high,low,close\n1000,1,2,0,1\n2000,1,2,0,1\n3000,1,2,0,1\n")
    open(_os.path.join(d, "fund_FOOUSDT_720d.csv"), "w").write(
        "fundingTime,fundingRate\n1000,0.0001\n2000,-0.0002\n")
    lanes = [dict(id="X_FOOUSDT_1h", symbol="FOOUSDT", timeframe="1h",
                  strategy="funding_trend", family="funding")]
    prov = R.data_provenance(d, lanes)
    kl = [r for r in prov if r["kind"] == "klines"][0]
    fd = [r for r in prov if r["kind"] == "funding"][0]
    assert kl["rows"] == 3 and kl["first_key"] == "1000" and kl["last_key"] == "3000" and kl["sha256"]
    assert fd["rows"] == 2 and fd["last_key"] == "2000"
    prov2 = R.data_provenance(d, [dict(id="Y", symbol="FOOUSDT", timeframe="1h",
                                       strategy="donchian", family="trend")])
    assert any(r["kind"] == "funding" and r["symbol"] == "FOOUSDT" for r in prov2)

def test_registry_manifest_schema_seeds_and_config():
    try:
        import qr_registry as R
    except Exception:
        return
    import os as _os
    base = _os.path.dirname(_os.path.abspath(__file__))
    man = R.build_manifest(base, config=dict(taker_fee=0.0005, fill_model="taker"),
                           seeds=dict(bootstrap_seed=12345), now_iso="2026-01-01T00:00:00Z",
                           produced=["lane_monitor_latest.json"])
    for k in ("kind", "generated_utc", "env", "git", "seeds", "config", "modules", "produced"):
        assert k in man, f"missing manifest key {k}"
    assert man["generated_utc"] == "2026-01-01T00:00:00Z"
    assert man["seeds"]["bootstrap_seed"] == 12345
    assert man["config"]["taker_fee"] == 0.0005
    assert "python" in man["env"] and isinstance(man["modules"], dict)

def test_registry_git_graceful_and_manifest_roundtrips():
    try:
        import qr_registry as R
    except Exception:
        return
    import tempfile, os as _os, json as _json
    d = tempfile.mkdtemp()
    gc = R.git_commit(d)
    assert gc is None or isinstance(gc, dict)
    man = R.build_manifest(d, config={}, seeds={}, now_iso="2026-01-01T00:00:00Z")
    outp = _os.path.join(d, "run_manifest_latest.json")
    R.write_manifest(outp, man)
    back = _json.load(open(outp, encoding="utf-8"))
    assert back["kind"] == "experiment_registry" and back["generated_utc"] == "2026-01-01T00:00:00Z"


def test_null_pvalue_known_distribution():
    try:
        import qr_stats as Q
    except Exception:
        return
    null = list(range(10))
    r = Q.null_pvalue(8, null, "upper")
    assert abs(r["p_value"] - 3/11) < 1e-12 and r["n_null"] == 10
    rl = Q.null_pvalue(1, null, "lower")
    assert abs(rl["p_value"] - 3/11) < 1e-12
    re = Q.null_pvalue(9, null, "upper")
    assert abs(re["p_value"] - 2/11) < 1e-12

def test_null_pvalue_tail_and_extremes():
    try:
        import qr_stats as Q
    except Exception:
        return
    null = np.linspace(-0.1, 0.1, 201)
    hi = Q.null_pvalue(0.5, null, "upper")
    assert hi["p_value"] < 0.01 and hi["percentile"] == 100.0 and hi["z"] > 3 and hi["beats_null_frac"] == 1.0
    lo = Q.null_pvalue(-0.5, null, "upper")
    assert lo["p_value"] == 1.0 and lo["percentile"] == 0.0
    z = Q.null_pvalue(0.1, [], "upper")
    assert z["p_value"] == 1.0 and z["percentile"] is None and z["n_null"] == 0
    f = Q.null_pvalue(0.0, [float("nan"), -1.0, 1.0, float("inf")], "upper")
    assert f["n_null"] == 2

def test_null_pvalue_reproducible_and_matches_count():
    try:
        import qr_stats as Q
    except Exception:
        return
    rng = np.random.default_rng(0)
    null = rng.normal(0, 1, 500); actual = 1.234
    a = Q.null_pvalue(actual, null, "upper"); b = Q.null_pvalue(actual, null, "upper")
    assert a == b
    cnt = int(np.count_nonzero(null >= actual))
    assert abs(a["p_value"] - (1 + cnt) / (1 + null.size)) < 1e-12
    assert abs(a["null_mean"] - float(null.mean())) < 1e-12


def _utc_ms(y, mo, d, h, mi):
    from datetime import datetime, timezone
    return int(datetime(y, mo, d, h, mi, tzinfo=timezone.utc).timestamp() * 1000)

def test_session_of_timestamp_known_instants():
    try:
        import qr_stats as Q
    except Exception:
        return
    assert Q.session_of_timestamp(_utc_ms(2026, 7, 6, 14, 0)) == "RTH"
    assert Q.session_of_timestamp(_utc_ms(2026, 7, 6, 12, 0)) == "OUT"
    assert Q.session_of_timestamp(_utc_ms(2026, 7, 6, 21, 0)) == "OUT"
    assert Q.session_of_timestamp(_utc_ms(2026, 7, 6, 2, 0)) == "WEEKEND"
    assert Q.session_of_timestamp(_utc_ms(2026, 7, 4, 17, 0)) == "WEEKEND"
    assert Q.session_of_timestamp(_utc_ms(2026, 1, 5, 14, 0)) == "OUT"
    assert Q.session_of_timestamp(_utc_ms(2026, 1, 5, 14, 30)) == "RTH"
    assert Q.session_of_timestamp(_utc_ms(2026, 1, 5, 21, 0)) == "OUT"

def test_session_split_identity_and_buckets():
    try:
        import qr_stats as Q
    except Exception:
        return
    times = [_utc_ms(2026, 7, 6, 14, 0),
             _utc_ms(2026, 7, 6, 15, 0),
             _utc_ms(2026, 7, 6, 12, 0),
             _utc_ms(2026, 7, 4, 17, 0)]
    nets = [0.05, -0.02, 0.03, -0.10]
    r = Q.session_split(nets, times)
    assert r["RTH"]["n"] == 2 and r["OUT"]["n"] == 1 and r["WEEKEND"]["n"] == 1
    assert r["RTH"]["n"] + r["OUT"]["n"] + r["WEEKEND"]["n"] == r["n"] == 4
    tot = r["RTH"]["total"] + r["OUT"]["total"] + r["WEEKEND"]["total"]
    assert abs(tot - r["total_net"]) < 1e-12 and abs(r["total_net"] - sum(nets)) < 1e-12
    assert abs(r["RTH"]["total"] - (0.05 - 0.02)) < 1e-12
    assert abs(r["non_rth_total"] - (0.03 - 0.10)) < 1e-12
    assert abs(r["RTH"]["ev"] - (0.05 - 0.02) / 2) < 1e-12
    try:
        Q.session_split([0.1, 0.2], [1]); assert False, "length mismatch should raise"
    except ValueError:
        pass

def test_session_split_reproducible_and_empty_safe():
    try:
        import qr_stats as Q
    except Exception:
        return
    t = [_utc_ms(2026, 3, 9, 14, 30)]
    a = Q.session_split([0.01], t); b = Q.session_split([0.01], t)
    assert a == b and a["RTH"]["n"] == 1
    z = Q.session_split([], [])
    assert z["n"] == 0 and z["total_net"] == 0.0 and z["RTH"]["n"] == 0 and z["non_rth_total"] == 0.0

def test_btc_beta_known_ols_and_identity():
    try:
        import qr_stats as Q
    except Exception:
        return
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = 0.5 + 2.0 * x
    r = Q.btc_beta(y, x)
    assert r["n"] == 4
    assert abs(r["beta"] - 2.0) < 1e-9 and abs(r["alpha"] - 0.5) < 1e-9
    assert abs(r["r2"] - 1.0) < 1e-9 and abs(r["corr"] - 1.0) < 1e-9
    assert r["alpha_t"] == 0.0
    assert abs(r["strat_total"] - (r["alpha_total"] + r["beta_total"])) < 1e-9

def test_btc_beta_pure_beta_is_all_beta():
    try:
        import qr_stats as Q
    except Exception:
        return
    x = np.array([1.0, 2.0, 3.0, 4.0])
    r = Q.btc_beta(1.5 * x, x)
    assert abs(r["beta"] - 1.5) < 1e-9 and abs(r["alpha"]) < 1e-9
    assert abs(r["alpha_total"]) < 1e-9
    assert abs(r["beta_share"] - 1.0) < 1e-9 and abs(r["alpha_share"]) < 1e-9

def test_btc_beta_dependent_flag_condition():
    try:
        import qr_stats as Q
    except Exception:
        return
    x = np.array([1.0, 2.0, 3.0, 4.0])
    r = Q.btc_beta(1.2 * x - 0.5, x)
    assert r["strat_total"] > 0 and r["alpha_total"] <= 0
    assert abs(r["strat_total"] - (r["alpha_total"] + r["beta_total"])) < 1e-9
    assert abs((r["beta_share"] + r["alpha_share"]) - 1.0) < 1e-9

def test_btc_beta_identity_random_and_matches_polyfit():
    try:
        import qr_stats as Q
    except Exception:
        return
    rng = np.random.default_rng(7)
    x = rng.normal(0, 0.02, 40)
    y = -0.001 + 0.8 * x + rng.normal(0, 0.01, 40)
    r = Q.btc_beta(y, x)
    b_pf, a_pf = np.polyfit(x, y, 1)
    assert abs(r["beta"] - b_pf) < 1e-9 and abs(r["alpha"] - a_pf) < 1e-9
    yhat = a_pf + b_pf * x; sse = float(np.sum((y - yhat) ** 2)); n = x.size
    xm = float(x.mean()); sxx = float(np.sum((x - xm) ** 2)); s2 = sse / (n - 2)
    se_a = np.sqrt(s2 * (1.0 / n + xm * xm / sxx)); at = a_pf / se_a
    assert abs(r["alpha_t"] - at) < 1e-6
    assert abs(r["strat_total"] - (r["alpha_total"] + r["beta_total"])) < 1e-9

def test_btc_beta_empty_mismatch_and_degenerate():
    try:
        import qr_stats as Q
    except Exception:
        return
    z = Q.btc_beta([], [])
    assert z["n"] == 0 and z["beta"] == 0.0 and z["strat_total"] == 0.0
    one = Q.btc_beta([0.03], [0.01])
    assert one["n"] == 1 and one["beta"] == 0.0 and abs(one["alpha"] - 0.03) < 1e-12
    assert abs(one["strat_total"] - (one["alpha_total"] + one["beta_total"])) < 1e-12
    f = Q.btc_beta([0.1, float("nan"), 0.2, 0.3], [0.01, 0.02, float("inf"), 0.03])
    assert f["n"] == 2
    try:
        Q.btc_beta([0.1, 0.2], [0.1]); assert False, "length mismatch should raise"
    except ValueError:
        pass


def test_collect_parse_derived_fields():
    try:
        import qr_collect as QC
    except Exception:
        return
    pr = QC.parse_premium({"time": 1000, "markPrice": "101.0", "indexPrice": "100.0",
                           "lastFundingRate": "0.0001", "nextFundingTime": 2000, "estimatedSettlePrice": "100.5"})
    assert pr["basis"] == 1.0 and abs(pr["basis_bps"] - 100.0) < 1e-9 and pr["funding"] == 0.0001
    bk = QC.parse_book({"time": 1000, "bidPrice": "99.0", "bidQty": "5", "askPrice": "101.0", "askQty": "7"})
    assert bk["mid"] == 100.0 and bk["spread"] == 2.0 and abs(bk["spread_bps"] - 200.0) < 1e-9
    assert QC.parse_oi({"time": 1000, "openInterest": "1234.5"})["oi"] == 1234.5
    pr0 = QC.parse_premium({"time": 1, "markPrice": "1", "indexPrice": "0", "lastFundingRate": "0",
                            "nextFundingTime": 0, "estimatedSettlePrice": "0"})
    assert pr0["basis_bps"] != pr0["basis_bps"]

def test_collect_append_monotonic_dedup():
    try:
        import qr_collect as QC
    except Exception:
        return
    import tempfile, os as _os
    p = _os.path.join(tempfile.mkdtemp(), "raw", "premium_X.csv")
    r = lambda ts: dict(ts=ts, mark=1, index=1, basis=0, basis_bps=0, funding=0, next_funding=0, est_settle=0)
    assert QC.append_row(p, r(1000), QC.PREMIUM_COLS) is True
    assert QC.append_row(p, r(2000), QC.PREMIUM_COLS) is True
    assert QC.append_row(p, r(2000), QC.PREMIUM_COLS) is False
    assert QC.append_row(p, r(1500), QC.PREMIUM_COLS) is False
    assert QC.append_row(p, r(3000), QC.PREMIUM_COLS) is True
    df = pd.read_csv(p)
    assert list(df["ts"]) == [1000, 2000, 3000] and df["ts"].is_monotonic_increasing and bool(df["ts"].is_unique)
    assert list(df.columns) == QC.PREMIUM_COLS

def test_collect_qa_raw_detects_issues():
    try:
        import qr_collect as QC
    except Exception:
        return
    import tempfile, os as _os
    d = tempfile.mkdtemp(); raw = _os.path.join(d, "raw"); _os.makedirs(raw)
    open(_os.path.join(raw, "premium_OK.csv"), "w").write("ts,mark\n1000,1\n2000,2\n")
    open(_os.path.join(raw, "premium_BAD.csv"), "w").write("ts,mark\n2000,1\n1000,2\n")
    open(_os.path.join(raw, "book_NEG.csv"), "w").write("ts,spread_bps\n1000,-5\n2000,3\n")
    res, nf = QC.qa_raw(d)
    status = {name: st for name, st, _ in res}
    assert status["premium_OK.csv"] == "OK"
    assert status["premium_BAD.csv"] == "FAIL" and status["book_NEG.csv"] == "FAIL"
    assert nf == 2

def test_ledger_identity_and_excursion_band():
    try:
        import qr_stats as Q
    except Exception:
        return
    cfg = dict(taker_fee=0.0005, slippage=0.0002, max_hold_bars=48, fill_model="taker")
    df = _mk_df(_rw(n=700, seed=2))
    fn = S.STRATEGIES["donchian"]["fn"]
    ls, ss = fn(df, **C.split_entry_params(fn, {"dc_n": 20}))
    atr = D.atr(df, 14).values
    ep = dict(atr_mult=2.0, rr=1.5, exit_mode="fixed", be_trigger=0.0, trail_k=0.0)
    fl = lambda t0, t1: 0.0008
    recs = C.backtest(df, ls, ss, atr, ep, cfg, fl, with_times=True)
    recs_g = C.backtest(df, ls, ss, atr, ep, cfg, None, with_times=True)
    assert len(recs) >= 5 and len(recs) == len(recs_g)
    cost = C.trade_cost(cfg)
    rows = Q.trade_ledger(recs, recs_g, df["open"].values, df["high"].values, df["low"].values,
                          df["close"].values, df["open_time"].values, df["close_time"].values, cost, "taker")
    assert len(rows) == len(recs)
    eps = 1e-9
    for row, rec in zip(rows, recs):
        assert abs((row["gross"] + row["fee"] + row["funding"]) - row["net"]) < eps
        assert abs(row["net"] - rec["net"]) < eps
        assert row["mae"] - eps <= row["gross"] <= row["mfe"] + eps
        assert row["hold_bars"] >= 0
        assert row["reason"] in Q.VALID_EXIT_REASONS
        assert abs(row["fee"] - (-cost)) < eps
        assert abs(row["funding"] - (-0.0008 if row["side"] == 1 else 0.0008)) < eps
    assert abs(sum(r["net"] for r in rows) - sum(r["net"] for r in recs)) < 1e-9

def test_ledger_entry_exit_prices_taker():
    try:
        import qr_stats as Q
    except Exception:
        return
    cfg = dict(taker_fee=0.0005, slippage=0.0002, max_hold_bars=48, fill_model="taker")
    df = _mk_df(_rw(n=600, seed=5))
    fn = S.STRATEGIES["donchian"]["fn"]
    ls, ss = fn(df, **C.split_entry_params(fn, {"dc_n": 20}))
    atr = D.atr(df, 14).values
    ep = dict(atr_mult=2.0, rr=1.5, exit_mode="fixed", be_trigger=0.0, trail_k=0.0)
    recs = C.backtest(df, ls, ss, atr, ep, cfg, None, with_times=True)
    assert len(recs) >= 3
    o = df["open"].values; ot = df["open_time"].values.astype("int64"); ct = df["close_time"].values.astype("int64")
    rows = Q.trade_ledger(recs, recs, o, df["high"].values, df["low"].values, df["close"].values,
                          ot, ct, C.trade_cost(cfg), "taker")
    for row in rows:
        e_idx = int(np.searchsorted(ot, row["entry_time"]))
        x_idx = int(np.searchsorted(ct, row["exit_time"]))
        assert abs(row["entry_px"] - float(o[e_idx])) < 1e-9
        assert row["hold_bars"] == x_idx - e_idx
        g = row["side"] * (row["exit_px"] - row["entry_px"]) / row["entry_px"]
        assert abs(g - row["gross"]) < 1e-9

def test_ledger_maker_fill_entry_price():
    try:
        import qr_stats as Q
    except Exception:
        return
    cfg = dict(taker_fee=0.0005, slippage=0.0002, maker_fee=0.0002, max_hold_bars=48, fill_model="maker")
    df = _mk_df(_rw(n=600, seed=8))
    fn = S.STRATEGIES["donchian"]["fn"]
    ls, ss = fn(df, **C.split_entry_params(fn, {"dc_n": 20}))
    atr = D.atr(df, 14).values
    ep = dict(atr_mult=2.0, rr=1.5, exit_mode="fixed", be_trigger=0.0, trail_k=0.0)
    recs = C.backtest(df, ls, ss, atr, ep, cfg, None, with_times=True)
    if len(recs) < 3:
        return
    c = df["close"].values; ot = df["open_time"].values.astype("int64"); ct = df["close_time"].values.astype("int64")
    rows = Q.trade_ledger(recs, recs, df["open"].values, df["high"].values, df["low"].values, c,
                          ot, ct, C.trade_cost(cfg), "maker")
    for row in rows:
        e_idx = int(np.searchsorted(ot, row["entry_time"]))
        assert e_idx >= 1 and abs(row["entry_px"] - float(c[e_idx - 1])) < 1e-9
        assert abs((row["gross"] + row["fee"] + row["funding"]) - row["net"]) < 1e-9
        assert row["mae"] - 1e-9 <= row["gross"] <= row["mfe"] + 1e-9

def test_ledger_summary_reconciles_and_empty_safe():
    try:
        import qr_stats as Q
    except Exception:
        return
    cfg = dict(taker_fee=0.0005, slippage=0.0002, max_hold_bars=48, fill_model="taker")
    df = _mk_df(_rw(n=700, seed=3))
    fn = S.STRATEGIES["donchian"]["fn"]
    ls, ss = fn(df, **C.split_entry_params(fn, {"dc_n": 20}))
    atr = D.atr(df, 14).values
    ep = dict(atr_mult=2.0, rr=1.5, exit_mode="fixed", be_trigger=0.0, trail_k=0.0)
    recs = C.backtest(df, ls, ss, atr, ep, cfg, None, with_times=True)
    assert len(recs) >= 5
    rows = Q.trade_ledger(recs, recs, df["open"].values, df["high"].values, df["low"].values,
                          df["close"].values, df["open_time"].values, df["close_time"].values, C.trade_cost(cfg), "taker")
    s = Q.ledger_summary(rows)
    assert s["n"] == len(rows)
    assert sum(s["reason_counts"].values()) == len(rows)
    assert abs(s["total_net"] - sum(r["net"] for r in rows)) < 1e-9
    assert abs(s["total_gross"] - sum(r["gross"] for r in rows)) < 1e-9
    assert abs(s["total_funding"] - sum(r["funding"] for r in rows)) < 1e-9
    assert abs(s["total_fees"] - sum(r["fee"] for r in rows)) < 1e-9
    assert abs(s["mean_mfe"] - float(np.mean([r["mfe"] for r in rows]))) < 1e-12
    assert s["mean_mfe"] >= s["mean_mae"]
    if s["capture"] is not None:
        assert abs(s["capture"] - s["mean_gross"] / s["mean_mfe"]) < 1e-9
    z = Q.ledger_summary([])
    assert z["n"] == 0 and z["capture"] is None and z["total_net"] == 0.0
    assert sum(z["reason_counts"].values()) == 0

def test_ledger_length_mismatch_and_bad_times_raise():
    try:
        import qr_stats as Q
    except Exception:
        return
    df = _mk_df(_rw(n=300, seed=1))
    o = df["open"].values; h = df["high"].values; l = df["low"].values; c = df["close"].values
    ot = df["open_time"].values; ct = df["close_time"].values
    assert Q.trade_ledger([], [], o, h, l, c, ot, ct, 0.0014, "taker") == []
    a = [dict(entry_time=int(ot[10]), exit_time=int(ct[12]), side=1, net=0.01, reason="stop")]
    try:
        Q.trade_ledger(a, a + a, o, h, l, c, ot, ct, 0.0014, "taker"); assert False, "length mismatch must raise"
    except ValueError:
        pass
    bad = [dict(entry_time=999999999999999, exit_time=int(ct[12]), side=1, net=0.01, reason="stop")]
    try:
        Q.trade_ledger(bad, bad, o, h, l, c, ot, ct, 0.0014, "taker"); assert False, "bad times must raise"
    except ValueError:
        pass

def test_lcb_mean_identity_and_low_n_penalty():
    try:
        from qr_stats import lcb_mean
    except Exception:
        return
    r = [0.02, 0.04, 0.0, 0.06, -0.02]
    d = lcb_mean(r, 1.0)
    ev = float(np.mean(r)); sd = float(np.std(r, ddof=1)); se = sd / np.sqrt(len(r))
    assert abs(d["ev"] - ev) < 1e-12 and abs(d["sd"] - sd) < 1e-12 and abs(d["se"] - se) < 1e-12
    assert abs(d["lcb"] - (ev - 1.0 * se)) < 1e-12
    small = lcb_mean([0.05, -0.01], 1.0)
    big = lcb_mean([0.05, -0.01] * 10, 1.0)
    assert abs(small["ev"] - big["ev"]) < 1e-12
    assert small["se"] > big["se"] and small["lcb"] < big["lcb"]
    assert lcb_mean(r, 2.0)["lcb"] < lcb_mean(r, 1.0)["lcb"]
    assert lcb_mean([])["n"] == 0 and lcb_mean([])["lcb"] == 0.0
    one = lcb_mean([0.03], 1.0)
    assert one["se"] == 0.0 and abs(one["lcb"] - 0.03) < 1e-12

def test_neighborhood_robustness_plateau_vs_peak():
    try:
        from qr_stats import neighborhood_robustness
    except Exception:
        return
    combos = [{"a": v} for v in (1, 2, 3, 4, 5)]
    plateau = neighborhood_robustness(combos, [0.10, 0.20, 0.25, 0.20, 0.10], 2)
    assert plateau["n_neighbors"] == 2 and plateau["plateau_score"] == 1.0
    peak = neighborhood_robustness(combos, [-0.10, -0.10, 0.50, -0.10, -0.10], 2)
    assert peak["plateau_score"] == 0.0
    assert peak["lone_peak_z"] > plateau["lone_peak_z"]
    assert peak["grid_pos_frac"] < plateau["grid_pos_frac"]
    auto = neighborhood_robustness(combos, [0.1, 0.2, 0.25, 0.2, 0.1])
    bydict = neighborhood_robustness(combos, [0.1, 0.2, 0.25, 0.2, 0.1], {"a": 3})
    assert auto["chosen_index"] == 2 and bydict["chosen_index"] == 2
    g2 = [{"a": a, "b": b} for a in (1, 2) for b in (1, 2)]
    assert neighborhood_robustness(g2, [0.5, 0.1, 0.1, 0.1], 0)["n_neighbors"] == 2
    assert neighborhood_robustness([], [])["n_combos"] == 0
    assert neighborhood_robustness(combos, [0.1, 0.2])["n_neighbors"] == 0

def test_metrics_ev_lcb_and_sd_additive():
    try:
        from qr_engine import metrics
    except Exception:
        return
    import math
    r = [0.02, -0.01, 0.03, -0.02, 0.01]
    m = metrics(r, 1.0)
    for k in ("n", "wr", "ev", "total", "tstat", "maxdd", "pf", "sharpe", "sortino", "calmar", "sd", "ev_lcb"):
        assert k in m
    se = m["sd"] / math.sqrt(m["n"])
    assert abs(m["ev_lcb"] - (m["ev"] - 1.0 * se)) < 1e-12
    assert metrics(r, 2.0)["ev_lcb"] < metrics(r, 1.0)["ev_lcb"]
    m0 = metrics([])
    assert m0["sd"] == 0.0 and m0["ev_lcb"] == 0.0 and "sortino" in m0 and "calmar" in m0

def test_walkforward_default_select_byte_identical_and_plateau_present():
    try:
        from qr_engine import walkforward
    except Exception:
        return
    df = _mk_df(_rw(n=2000, seed=7))
    spec = dict(fn=S.STRATEGIES["donchian"]["fn"], family="趨勢",
                grid=dict(dc_n=[10, 20, 30], atr_mult=[1.5, 2.0], rr=[2.0]))
    base = dict(D.CONFIG, min_trades_train=3, min_trades_oos=1, optimize_exit=False,
                exit_trail=False, train_frac=0.6, taker_fee=0.0, slippage=0.0, use_funding=False)
    r1 = walkforward(df, "donchian", spec, dict(base, conservative_select=False, lcb_z=1.0), None)
    r2 = walkforward(df, "donchian", spec, dict(base, conservative_select=False, lcb_z=3.0), None)
    assert r1 is not None and r2 is not None
    assert r1["params"] == r2["params"] and r1["exit"] == r2["exit"]
    assert abs(r1["oos"]["total"] - r2["oos"]["total"]) < 1e-15
    assert "ev_lcb" in r1["oos"] and "sd" in r1["oos"] and "pick_plateau" in r1
    if r1["pick_plateau"] is not None:
        pp = r1["pick_plateau"]
        assert 0.0 <= pp["plateau_score"] <= 1.0 and "lone_peak_z" in pp and pp["n_combos"] == 6
    rc = walkforward(df, "donchian", spec, dict(base, conservative_select=True, lcb_z=1.0), None)
    assert rc is not None and "pick_plateau" in rc

def test_r2_selection_fields_and_universe_mt():
    try:
        from qr_engine import walkforward
        import qr_data as _D
    except Exception:
        return
    assert _D.CONFIG.get("conservative_select") is True
    df = _mk_df(_rw(n=2000, seed=11))
    spec = dict(fn=S.STRATEGIES["donchian"]["fn"], family="趨勢",
                grid=dict(dc_n=[10, 20, 30], atr_mult=[1.5, 2.0], rr=[2.0]))
    base = dict(_D.CONFIG, min_trades_train=3, min_trades_oos=1, optimize_exit=False,
                exit_trail=False, train_frac=0.6, taker_fee=0.0, slippage=0.0, use_funding=False)
    r = walkforward(df, "donchian", spec, base, None)
    assert r is not None
    for k in ("mt_pass_universe", "mt_t_universe", "plateau_ok", "oos_ci_excludes_zero"):
        assert k in r, k
    assert "ci_excludes_zero" in r["oos"]
    assert r["mt_t_universe"] >= r["mt_t_threshold"]
    assert isinstance(r["mt_pass_universe"], bool) and isinstance(r["oos_ci_excludes_zero"], bool)

def test_r2_ci_excludes_zero_admission_logic():
    try:
        import qr_stats as _QS
    except Exception:
        return
    import numpy as _np
    edge = [0.02] * 40 + [-0.005] * 10
    noise = list(_np.linspace(-0.05, 0.05, 50))
    assert _QS.bootstrap_ci(edge)["ev_ci_excludes_zero"] is True
    assert _QS.bootstrap_ci(noise)["ev_ci_excludes_zero"] is False

def test_ma_revert_exit_on_mean_touch():
    h = np.array([100., 100.5, 101., 102.]); l = np.array([99.2, 99.0, 99.5, 100.])
    c = np.array([99.5, 99.0, 100.5, 101.]); ma = np.array([100., 100., 100., 100.]); o = np.array([100., 99.5, 99.0, 100.5])
    assert C.simulate_exit(1, 0, 100.0, 1.0, h, l, c, o, 4, 2.0, 2.0, 10, "ma_revert", 0.0, 0.0, ma) == (2, 100.5, "ma_revert")
    hs = np.array([101., 100.5, 100., 99.]); ls_ = np.array([100.2, 100.0, 99.0, 98.])
    cs = np.array([100.6, 100.4, 99.5, 99.]); mas = np.array([100., 100., 100., 100.]); os_ = np.array([100., 100.6, 100.4, 99.5])
    xi, xp, r = C.simulate_exit(-1, 0, 100.0, 1.0, hs, ls_, cs, os_, 4, 2.0, 2.0, 10, "ma_revert", 0.0, 0.0, mas)
    assert r == "ma_revert" and xi == 2 and abs(xp - 99.5) < 1e-9, (xi, xp, r)

def test_ma_revert_keeps_atr_stop():
    h = np.array([100., 100.]); l = np.array([99.6, 97.]); c = np.array([100., 98.]); ma = np.array([101., 101.]); o = np.array([100., 99.])
    assert C.simulate_exit(1, 0, 100.0, 1.0, h, l, c, o, 2, 2.0, 2.0, 10, "ma_revert", 0.0, 0.0, ma) == (1, 98.0, "stop")

def test_ma_revert_no_lookahead():
    h = np.array([100., 100.5, 101., 102., 103.]); l = np.array([99.2, 99.0, 99.5, 100., 101.])
    c = np.array([99.5, 99.0, 100.5, 101., 102.]); ma = np.array([100., 100., 100., 100., 100.]); o = np.array([100., 99.5, 99.0, 100.5, 101.])
    a = C.simulate_exit(1, 0, 100.0, 1.0, h.copy(), l.copy(), c.copy(), o.copy(), 5, 2.0, 2.0, 10, "ma_revert", 0.0, 0.0, ma.copy())
    h2, l2, c2 = h.copy(), l.copy(), c.copy()
    h2[3:] += 50.0; l2[3:] += 50.0; c2[3:] += 50.0; o2 = o.copy(); o2[3:] += 50.0
    b = C.simulate_exit(1, 0, 100.0, 1.0, h2, l2, c2, o2, 5, 2.0, 2.0, 10, "ma_revert", 0.0, 0.0, ma.copy())
    assert a == b == (2, 100.5, "ma_revert"), (a, b)

def test_ma_revert_default_off_additive():
    assert C.exit_params(dict(family="mean_reversion"))["exit_mode"] == "fixed"
    df = _mk_df(_rw(n=300, seed=11))
    ls = np.zeros(len(df), bool); ss = np.zeros(len(df), bool); ls[np.arange(20, 280, 30)] = True
    atr = np.full(len(df), 1.5)
    base = dict(atr_mult=2.0, rr=2.0, exit_mode="fixed", be_trigger=0.0, trail_k=0.0)
    r1 = C.backtest(df, ls, ss, atr, base, CFG0, None)
    r2 = C.backtest(df, ls, ss, atr, dict(base, ma_len=20, ma_kind="sma"), CFG0, None)
    assert r1 == r2, "extra ma keys must not affect the fixed path (default-OFF)"

def test_ma_revert_live_parity_guard():
    sp = dict(id="MR_MA", strategy="rsi2", family="mean_reversion", exit_mode="ma_revert")
    assert C.exit_live_executable(sp) is False
    assert C.exit_live_executable(dict(family="mean_reversion")) is True
    raised = False
    try:
        C.assert_exit_parity(sp)
    except ValueError:
        raised = True
    assert raised, "assert_exit_parity must raise for ma_revert"
    assert C.assert_exit_parity(dict(family="trend", exit_mode="trail")) is True


def test_annualized_identity_daily_sum_and_buckets():
    try:
        import qr_stats as Q
    except Exception:
        return
    nets = [0.02, 0.02, -0.01, 0.03]
    times = [_utc_ms(2026, 7, 6, 14, 0), _utc_ms(2026, 7, 6, 20, 0),
             _utc_ms(2026, 7, 7, 20, 0), _utc_ms(2026, 7, 8, 20, 0)]
    a = Q.annualized_performance(nets, times)
    assert a["n"] == 4 and a["span_days"] == 3.0 and a["n_active_days"] == 3
    assert abs(a["sum_roi"] - 0.06) < 1e-12
    assert abs(a["compound_roi"] - (1.02 * 1.02 * 0.99 * 1.03 - 1.0)) < 1e-12
    assert abs(a["trades_per_year"] - (4 / 3 * 365.0)) < 1e-9
    daily = np.array([0.04, -0.01, 0.03])
    exp_sh = daily.mean() / daily.std(ddof=1) * np.sqrt(365.0)
    assert abs(a["ann_sharpe"] - exp_sh) < 1e-9
    assert abs(a["mean_daily"] - 0.02) < 1e-12
    assert abs((0.04 - 0.01 + 0.03) - a["sum_roi"]) < 1e-12

def test_annualized_cagr_closedform():
    try:
        import qr_stats as Q
    except Exception:
        return
    nets = [0.10, 0.10]
    times = [_utc_ms(2026, 1, 1, 12, 0), _utc_ms(2026, 1, 31, 12, 0)]
    a = Q.annualized_performance(nets, times)
    assert a["span_days"] == 31.0
    croi = 1.10 * 1.10 - 1.0
    assert abs(a["compound_roi"] - croi) < 1e-12
    assert abs(a["cagr"] - ((1.0 + croi) ** (365.0 / 31.0) - 1.0)) < 1e-9

def test_annualized_empty_mismatch_single_day():
    try:
        import qr_stats as Q
    except Exception:
        return
    z = Q.annualized_performance([], [])
    assert z["n"] == 0 and z["ann_sharpe"] == 0.0 and z["cagr"] is None and z["compound_roi"] == 0.0
    raised = False
    try:
        Q.annualized_performance([0.1, 0.2], [_utc_ms(2026, 7, 6, 14, 0)])
    except ValueError:
        raised = True
    assert raised, "length mismatch must raise"
    one = Q.annualized_performance([0.05], [_utc_ms(2026, 7, 6, 14, 0)])
    assert one["n"] == 1 and one["span_days"] == 1.0 and one["ann_sharpe"] == 0.0
    assert abs(one["compound_roi"] - 0.05) < 1e-12 and one["cagr"] is not None

def test_annualized_blowup_cagr_none_and_reproducible():
    try:
        import qr_stats as Q
    except Exception:
        return
    nets = [-1.0, 0.2]
    times = [_utc_ms(2026, 5, 1, 12, 0), _utc_ms(2026, 5, 2, 12, 0)]
    a = Q.annualized_performance(nets, times)
    assert abs(a["compound_roi"] - (-1.0)) < 1e-12 and a["cagr"] is None
    b = Q.annualized_performance(nets, times)
    assert a == b

def test_annualized_span_and_frequency():
    try:
        import qr_stats as Q
    except Exception:
        return
    dense_t = [_utc_ms(2026, 2, 1 + i, 12, 0) for i in range(10)]
    dense = Q.annualized_performance([0.01] * 10, dense_t)
    sparse_t = [_utc_ms(2026, 2, 1, 12, 0) + i * 10 * 86400000 for i in range(10)]
    sparse = Q.annualized_performance([0.01] * 10, sparse_t)
    assert dense["span_days"] == 10.0 and sparse["span_days"] == 91.0
    assert dense["trades_per_year"] > sparse["trades_per_year"]
    assert abs(dense["sum_roi"] - sparse["sum_roi"]) < 1e-12
    assert abs(dense["compound_roi"] - sparse["compound_roi"]) < 1e-12


def test_size_qty_risk_based_and_step_floor():
    q, reason = C.size_qty(1000.0, 100.0, 90.0, 0.05, 2.0, 0.0, 0.0, 10.0)
    assert reason == "ok"
    assert abs(q - 4.0) < 1e-9
    assert q * abs(100.0 - 90.0) <= 1000.0 * 0.05 + 1e-9

def test_size_qty_bad_input():
    assert C.size_qty(1000.0, 100.0, 100.0, 0.01, 0.1, 0.0, 0.0, 10.0) == (0.0, "bad_input")
    assert C.size_qty(1000.0, 0.0, -1.0, 0.01, 0.1, 0.0, 0.0, 10.0) == (0.0, "bad_input")
    assert C.size_qty(1000.0, 100.0, 98.0, 0.01, 0.0, 0.0, 0.0, 10.0) == (0.0, "bad_input")

def test_size_qty_min_notional_floor():
    q, reason = C.size_qty(100.0, 100.0, 99.0, 0.001, 0.001, 0.001, 50.0, 10.0)
    assert reason == "ok"
    assert abs(q - 0.5) < 1e-9
    assert q * 100.0 + 1e-9 >= 50.0

def test_size_qty_insufficient_margin():
    assert C.size_qty(100.0, 100.0, 50.0, 0.5, 1.0, 0.0, 0.0, 1.0) == (0.0, "insufficient_margin")

def test_size_qty_no_min_size():
    assert C.size_qty(100.0, 100.0, 99.0, 0.0001, 0.1, 0.0, 0.0, 10.0) == (0.0, "no_min_size")

def test_size_qty_leverage_zero_guard():
    q, reason = C.size_qty(10000.0, 100.0, 98.0, 0.001, 0.5, 0.0, 0.0, 0.0)
    assert reason == "ok"
    assert abs(q - 5.0) < 1e-9


def test_updated_stop_breakeven_boundary_long():
    assert abs(C.updated_stop(1, 98.0, 100.0, 103.0, 2.0, 1.5, 0.0, "fixed") - 100.0) < 1e-12
    assert abs(C.updated_stop(1, 98.0, 100.0, 102.999, 2.0, 1.5, 0.0, "fixed") - 98.0) < 1e-12
    assert abs(C.updated_stop(1, 98.0, 100.0, 110.0, 2.0, 0.0, 0.0, "fixed") - 98.0) < 1e-12

def test_updated_stop_mode_gate():
    assert abs(C.updated_stop(1, 98.0, 100.0, 120.0, 1.0, 0.0, 3.0, "fixed") - 98.0) < 1e-12
    assert abs(C.updated_stop(1, 98.0, 100.0, 120.0, 1.0, 0.0, 0.0, "trail") - 98.0) < 1e-12
    assert abs(C.updated_stop(1, 98.0, 100.0, 120.0, 1.0, 0.0, 3.0, "trail") - 117.0) < 1e-12
    assert abs(C.updated_stop(1, 98.0, 100.0, 120.0, 1.0, 0.0, 3.0, "trail_tp") - 117.0) < 1e-12

def test_updated_stop_monotone_no_retreat_long():
    assert abs(C.updated_stop(1, 99.5, 100.0, 101.0, 1.0, 0.0, 3.0, "trail") - 99.5) < 1e-12
    assert abs(C.updated_stop(1, 100.8, 100.0, 105.0, 1.0, 1.0, 0.0, "trail") - 100.8) < 1e-12
    assert abs(C.updated_stop(1, 98.0, 100.0, 104.0, 1.0, 1.0, 3.0, "trail") - 101.0) < 1e-12

def test_updated_stop_short_mirror():
    assert abs(C.updated_stop(-1, 102.0, 100.0, 99.0, 1.0, 1.0, 3.0, "trail") - 100.0) < 1e-12
    assert abs(C.updated_stop(-1, 102.0, 100.0, 94.0, 1.0, 1.0, 3.0, "trail") - 97.0) < 1e-12
    assert abs(C.updated_stop(-1, 96.5, 100.0, 99.0, 1.0, 0.0, 3.0, "trail") - 96.5) < 1e-12
    assert abs(C.updated_stop(-1, 102.0, 100.0, 99.001, 1.0, 1.0, 0.0, "fixed") - 102.0) < 1e-12

def test_net_return_funding_sign_side_matrix():
    ot = np.array([0, 1000], dtype=np.int64); ct = np.array([999, 1999], dtype=np.int64)
    pos = lambda a, b: 0.004
    neg = lambda a, b: -0.004
    assert abs(C.net_return(1, 0, 1, 100.0, 101.0, ot, ct, 0.002, pos) - 0.004) < 1e-12
    assert abs(C.net_return(1, 0, 1, 100.0, 101.0, ot, ct, 0.002, neg) - 0.012) < 1e-12
    assert abs(C.net_return(-1, 0, 1, 100.0, 99.0, ot, ct, 0.002, pos) - 0.012) < 1e-12
    assert abs(C.net_return(-1, 0, 1, 100.0, 99.0, ot, ct, 0.002, neg) - 0.004) < 1e-12
    assert abs(C.net_return(-1, 0, 1, 100.0, 99.0, ot, ct, 0.002, None) - 0.008) < 1e-12

def test_net_return_fund_lookup_window_args():
    calls = []
    def lk(a, b):
        calls.append((a, b)); return 0.0
    ot = np.array([111, 222, 333], dtype=np.int64); ct = np.array([444, 555, 666], dtype=np.int64)
    C.net_return(1, 1, 2, 100.0, 100.0, ot, ct, 0.0, lk)
    assert calls == [(222, 666)]
    assert type(calls[0][0]) is int and type(calls[0][1]) is int


def test_assert_spec_keys_whitelist():
    import json, os
    champ_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "research_out", "stock_portfolio.json")
    champ = json.load(open(champ_path, encoding="utf-8"))["portfolio"]
    for ln in champ:
        assert C.assert_spec_keys(ln) is True
    assert C.assert_spec_keys({"strategy": "rsi2", "params": {"rsi_buy": 5}}) is True
    assert C.assert_spec_keys({"strategy": "rsi2", "hypothesis": "mean reversion after oversold",
                               "expected_regime": "range", "failure_regime": "strong-trend"}) is True
    assert {"hypothesis", "expected_regime", "failure_regime"} <= C.SPEC_KEYS_WHITELIST
    for bad in ({"strategy": "rsi2", "atr_mul": 2.0},
                {"strategy": "rsi2", "sizee": 0.01},
                {"strategy": "rsi2", "exit_modee": "fixed"}):
        try:
            C.assert_spec_keys(bad); raise AssertionError("unknown key should raise")
        except ValueError:
            pass
    try:
        C.assert_spec_keys({"atr_mult": 2.0}); raise AssertionError("missing strategy should raise")
    except ValueError:
        pass
    assert C.assert_spec_keys({"strategy": "rsi2", "note": "x"}, extra_allowed=["note"]) is True
    champ_keys = set()
    for ln in champ:
        champ_keys |= set(ln.keys())
    assert champ_keys <= C.SPEC_KEYS_WHITELIST


def _st_df(prices):
    t0, step = 1_700_000_000_000, 3_600_000
    rows = [[t0 + i * step, float(p), float(p) + 0.5, max(float(p) - 0.5, 0.01),
             float(p), 100.0, t0 + i * step + step - 1] for i, p in enumerate(prices)]
    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "close_time"])
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    return df


def test_supertrend_window_parity():
    from qr_data import supertrend_dir
    N, MULT = 10, 3.0
    SPEC = {"strategy": "supertrend", "family": "trend", "side": "both",
            "params": {"st_n": N, "st_mult": MULT}, "atr_mult": 2.0, "rr": 2.0}
    down = 800 - np.arange(1750) * 0.3
    up = down[-1] + np.arange(1, 251) * 0.5
    df_a = _st_df(np.concatenate([down, up]))
    tail_a = df_a.iloc[-400:].reset_index(drop=True)
    d_full_a = supertrend_dir(df_a, N, MULT).values
    d_tail_a = supertrend_dir(tail_a, N, MULT).values
    assert d_full_a[-1] == d_tail_a[-1] == 1, (
        f"收斂案失敗:全史末根 dirn={d_full_a[-1]}, 尾 400 根={d_tail_a[-1]}(預期同為 +1)")
    assert C.signal_latest(SPEC, df_a)[0] == C.signal_latest(SPEC, tail_a)[0], "收斂案 signal_latest 分歧"
    down_b = 800 - np.arange(1550) * 0.3
    flat_b = np.full(450, down_b[-1])
    df_b = _st_df(np.concatenate([down_b, flat_b]))
    tail_b = df_b.iloc[-400:].reset_index(drop=True)
    d_full_b = supertrend_dir(df_b, N, MULT).values
    d_tail_b = supertrend_dir(tail_b, N, MULT).values
    assert d_full_b[-1] == -1 and d_tail_b[-1] == 1, (
        f"失敗注入未生效(全史={d_full_b[-1]}, 尾窗={d_tail_b[-1]};預期 -1 vs +1)——"
        f"若此斷言紅,代表視窗語意已改變,請重審 DD-13 殘餘風險敘述")
    assert C.signal_latest(SPEC, df_b)[0] == C.signal_latest(SPEC, tail_b)[0] == 0


_DZ_H = 3_600_000
_DZ_MON = 1784538000000


def _dz_epoch(y, mo, d, hh, mm=0, ss=0, us=0):
    import datetime
    return int(datetime.datetime(y, mo, d, hh, mm, ss, us,
                                 tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _dz_df(n, t0_ms, price=100.0, step=_DZ_H):
    rows = [[t0_ms + i * step, price, price + 0.5, price - 0.5, price, 100.0,
             t0_ms + i * step + step - 1] for i in range(n)]
    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "close_time"])
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    return df


def test_deadzone_boundary():
    import datetime
    for label, args, exp in [
            ("fri_19:59:59.999", (2026, 7, 24, 19, 59, 59, 999000), False),
            ("fri_20:00:00.000", (2026, 7, 24, 20, 0, 0, 0), True),
            ("sat_noon", (2026, 7, 25, 12, 0, 0, 0), True),
            ("sun_23:59:59.999", (2026, 7, 26, 23, 59, 59, 999000), True),
            ("mon_00:00:00.000", (2026, 7, 27, 0, 0, 0, 0), False)]:
        got = C.is_weekend_dead_zone_ms(_dz_epoch(*args))
        assert got == exp, f"{label}: got {got} != {exp}"
    for y, mo, d, hh in [(2024, 2, 29, 3), (2025, 12, 31, 23), (2026, 1, 1, 0), (2026, 3, 8, 12),
                         (2026, 11, 1, 12), (2026, 7, 24, 20), (2020, 9, 13, 12)]:
        ms = _dz_epoch(y, mo, d, hh)
        dt = datetime.datetime.fromtimestamp(ms / 1000, datetime.timezone.utc)
        exp = (dt.weekday() == 4 and dt.hour >= 20) or dt.weekday() >= 5
        assert C.is_weekend_dead_zone_ms(ms) == exp, f"{y}-{mo}-{d} {hh}h"
    ts = np.arange(_DZ_MON, _DZ_MON + 400 * _DZ_H, _DZ_H, dtype=np.int64)
    mask = C.weekend_dead_mask(ts)
    assert (mask == np.array([C.is_weekend_dead_zone_ms(int(t)) for t in ts])).all()
    assert mask.any() and not mask.all()


def test_deadzone_held_live_bars():
    e = _DZ_MON + _DZ_H - 1
    assert C.held_live_bars(e, e + 10 * _DZ_H, _DZ_H) == 10
    fri = _dz_epoch(2026, 7, 24, 19) - 1
    mon3 = _dz_epoch(2026, 7, 27, 3) - 1
    assert C.held_live_bars(fri, mon3, _DZ_H) == 4
    day = 86_400_000
    thu = _dz_epoch(2026, 7, 24, 0) - 1
    assert C.held_live_bars(thu, thu + 6 * day, day) == 3
    assert C.held_live_bars(None, 1, _DZ_H) == 0
    assert C.held_live_bars(100, 100, _DZ_H) == 0
    assert C.held_live_bars(100, 200, 0) == 0
    assert C.held_live_bars("x", 200, _DZ_H) == 0


def test_deadzone_simulate_exit():
    n, e_idx, mh = 200, 5, 10
    h = np.full(n, 100.5); l = np.full(n, 99.5)
    c = np.full(n, 100.0); o = np.full(n, 100.0)
    args = (1, e_idx, 100.0, 10.0, h, l, c, o, n, 2.0, 2.0, mh, "fixed", 0.0, 0.0)
    xi_leg, xp_leg, r_leg = C.simulate_exit(*args)
    assert (xi_leg, r_leg) == (e_idx + mh, "time_stop")
    dead0 = np.zeros(n, dtype=bool)
    xi_dz, xp_dz, r_dz = C.simulate_exit(*args, None, dead0)
    assert (xi_dz, r_dz) == (e_idx + mh - 1, "time_stop")
    assert xi_leg - xi_dz == 1
    dead3 = np.zeros(n, dtype=bool); dead3[7:10] = True
    xi3, _, r3 = C.simulate_exit(*args, None, dead3)
    assert (xi3, r3) == (e_idx + mh - 1 + 3, "time_stop")
    deadW = np.zeros(n, dtype=bool); deadW[10:21] = True
    xiW, _, rW = C.simulate_exit(*args, None, deadW)
    assert rW == "time_stop" and not deadW[xiW] and xiW == 25
    lS = l.copy(); lS[8] = 70.0
    xiS, xpS, rS = C.simulate_exit(1, e_idx, 100.0, 10.0, h, lS, c, o, n,
                                   2.0, 2.0, mh, "fixed", 0.0, 0.0, None, dead3)
    assert (xiS, rS) == (8, "stop") and dead3[8]
    xiT, _, rT = C.simulate_exit(1, e_idx, 100.0, 10.0, h, l, c, o, n,
                                 2.0, 2.0, 10_000, "fixed", 0.0, 0.0, None, dead0)
    assert (xiT, rT) == (n - 1, "time_stop")


def test_deadzone_parity_property():
    t0 = _dz_epoch(2026, 7, 23, 0)
    df = _dz_df(200, t0)
    ct = df["close_time"].values
    dead = C.weekend_dead_mask(ct)
    assert dead.any() and not dead.all()
    n = len(df)
    h = df["high"].values; l = df["low"].values; c = df["close"].values; o = df["open"].values
    for e_idx, mh in [(10, 20), (30, 48), (44, 6), (60, 12)]:
        xi, _, rsn = C.simulate_exit(1, e_idx, 100.0, 10.0, h, l, c, o, n,
                                     2.0, 2.0, mh, "fixed", 0.0, 0.0, None, dead)
        assert rsn == "time_stop" and not dead[xi], (e_idx, mh, xi)
        held = C.held_live_bars(int(ct[e_idx - 1]), int(ct[xi]), _DZ_H)
        assert held == mh, f"e_idx={e_idx} mh={mh} xi={xi}: held={held}"
        prev_live = max(j for j in range(e_idx, xi) if not dead[j])
        assert C.held_live_bars(int(ct[e_idx - 1]), int(ct[prev_live]), _DZ_H) == mh - 1


def test_deadzone_backtest_entry_gate():
    t0 = _dz_epoch(2026, 7, 23, 0)
    df = _dz_df(300, t0)
    n = len(df)
    ls = np.ones(n, dtype=bool); ss = np.zeros(n, dtype=bool)
    atr_arr = np.full(n, 1.0)
    ep = dict(atr_mult=100.0, rr=1000.0, exit_mode="fixed", be_trigger=0.0, trail_k=0.0)
    base_cfg = dict(taker_fee=0.0, slippage=0.0, max_hold_bars=3, fill_model="taker")
    out_off = C.backtest(df, ls, ss, atr_arr, ep, base_cfg, None, with_times=True)
    assert any(C.is_weekend_dead_zone_ms(r["entry_time"]) for r in out_off)
    out_on = C.backtest(df, ls, ss, atr_arr, ep, dict(base_cfg, dead_zone_calendar="us_weekend"),
                        None, with_times=True)
    assert len(out_on) > 0
    assert not any(C.is_weekend_dead_zone_ms(r["entry_time"]) for r in out_on)
    assert not any(C.is_weekend_dead_zone_ms(r["exit_time"]) for r in out_on
                   if r["reason"] == "time_stop")
    try:
        C.backtest(df, ls, ss, atr_arr, ep, dict(base_cfg, dead_zone_calendar="martian"), None)
        raise AssertionError("unknown dead_zone_calendar should raise")
    except ValueError:
        pass


def test_deadzone_spec_key_whitelist():
    assert "dead_zone_calendar" in C.SPEC_KEYS_WHITELIST
    assert C.assert_spec_keys({"strategy": "rsi2", "dead_zone_calendar": "us_weekend"}) is True


def _run():
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    p = f = 0
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}"); p += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}"); traceback.print_exc(); f += 1
    print(f"\nCI-1 結果:{p}/{p+f} 通過")
    return f == 0

if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
