#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import ast
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import pandas as pd

import qr_data as D
import qr_engine as E
import qr_strategies as S

HERE = os.path.dirname(os.path.abspath(__file__))
C1_COLS = ["history_days", "med_hourly_usdt_vol", "liquidity_tier", "max_hold_bars",
           "placebo_p95_max_t", "placebo_pass", "hypothesis", "expected_regime", "failure_regime", "asset_class"]
STEP = {"15m": 900_000, "1h": 3_600_000, "1d": 86_400_000}


def _kl(n, seed, step=3_600_000, vol=1.0, close0=100.0, walk=0.6):
    rng = np.random.default_rng(seed)
    close = close0 + np.cumsum(rng.normal(0, walk, n))
    op = np.r_[close[0], close[:-1]]
    hi = np.maximum(op, close) + 0.25
    lo = np.minimum(op, close) - 0.25
    ot = 1_600_000_000_000 + np.arange(n) * step
    return pd.DataFrame(dict(open_time=ot, open=op, high=hi, low=lo, close=close, volume=float(vol),
                             close_time=ot + step - 1))


def _flat(n, step, vol, close=100.0):
    ot = 1_600_000_000_000 + np.arange(n) * step
    return pd.DataFrame(dict(open_time=ot, open=close, high=close + 1, low=close - 1, close=close,
                             volume=float(vol), close_time=ot + step - 1))


def _gate_cfg(**kw):
    cfg = dict(min_history_days=150, min_hourly_usdt_vol=50_000, thin_liquidity_usdt=1_000_000)
    cfg.update(kw)
    return cfg


def _check_gate_table(gate):
    cfg = _gate_cfg()
    g = gate(_flat(24 * 200, STEP["1h"], 20_000), "X", "1h", cfg)
    assert g["skip"] is False and g["warn"] is False and g["liquidity_tier"] == "liquid", g
    assert abs(g["med_hourly_usdt_vol"] - 2_000_000) < 1e-6 and abs(g["history_days"] - (24 * 200 - 1) / 24) < 1e-9, g
    g = gate(_flat(24 * 200, STEP["1h"], 2_000), "X", "1h", cfg)
    assert g["skip"] is False and g["warn"] is True and g["liquidity_tier"] == "thin" and g["msg"], g
    g = gate(_flat(24 * 200, STEP["1h"], 100), "X", "1h", cfg)
    assert g["skip"] is True and "min_hourly_usdt_vol" in g["msg"], g
    g = gate(_flat(24 * 100, STEP["1h"], 20_000), "X", "1h", cfg)
    assert g["skip"] is True and "min_history_days" in g["msg"], g
    g15 = gate(_flat(96 * 200, STEP["15m"], 5_000), "X", "15m", cfg)
    g1h = gate(_flat(24 * 200, STEP["1h"], 5_000), "X", "1h", cfg)
    assert abs(g15["med_hourly_usdt_vol"] - 2_000_000) < 1e-6 and g15["liquidity_tier"] == "liquid", g15
    assert abs(g1h["med_hourly_usdt_vol"] - 500_000) < 1e-6 and g1h["liquidity_tier"] == "thin", g1h
    assert abs(g15["med_hourly_usdt_vol"] / g1h["med_hourly_usdt_vol"] - 4.0) < 1e-9
    g = gate(_flat(200, STEP["1d"], 2_400), "X", "1d", cfg)
    assert abs(g["med_hourly_usdt_vol"] - 10_000) < 1e-6 and g["skip"] is True, g
    df = _flat(24 * 200, STEP["1h"], 1_000_000)
    df.loc[df.index[-24 * 30:], "volume"] = 100.0
    g = gate(df, "X", "1h", cfg)
    assert g["skip"] is True and abs(g["med_hourly_usdt_vol"] - 10_000) < 1e-6, g
    g = gate(_flat(24 * 10, STEP["1h"], 1.0), "X", "1h", {})
    assert g["skip"] is False and g["warn"] is False and g["liquidity_tier"] == "liquid" and g["med_hourly_usdt_vol"] == 100.0, g
    g = gate(_flat(24 * 200, STEP["1h"], 2_000), "X", "1h", _gate_cfg(thin_liquidity_usdt=None))
    assert g["skip"] is False and g["warn"] is False and g["liquidity_tier"] == "liquid", g
    g = gate(_flat(24 * 10, STEP["1h"], 20_000), "X", "1h", _gate_cfg(min_history_days=None))
    assert g["skip"] is False, g
    nov = _flat(24 * 200, STEP["1h"], 20_000).drop(columns=["volume"])
    assert gate(nov, "X", "1h", cfg)["skip"] is True
    assert gate(nov, "X", "1h", _gate_cfg(min_hourly_usdt_vol=None))["skip"] is False
    assert gate(_flat(0, STEP["1h"], 1.0), "X", "1h", cfg)["skip"] is True
    assert set(g15) >= {"skip", "warn", "history_days", "med_hourly_usdt_vol", "liquidity_tier", "msg"}


def test_universe_gate_decision_table_and_failure_injection():
    _check_gate_table(E.universe_gate)
    assert D.CONFIG["min_history_days"] == 150 and D.CONFIG["min_hourly_usdt_vol"] == 50_000 \
        and D.CONFIG["thin_liquidity_usdt"] == 1_000_000, "CONFIG 閘門門檻與任務規格不符"
    p = os.path.join(HERE, "data_cache", "kl_XPTUSDT_1h_720d.csv")
    if os.path.exists(p):
        g = E.universe_gate(pd.read_csv(p), "XPTUSDT", "1h", D.CONFIG)
        assert g["skip"] is False and g["liquidity_tier"] == "thin", g

    def bad_gate_inverted_thin(df, symbol, interval, cfg):
        g = dict(E.universe_gate(df, symbol, interval, cfg))
        thin = cfg.get("thin_liquidity_usdt")
        if not g["skip"] and thin is not None and g["med_hourly_usdt_vol"] is not None:
            is_thin = g["med_hourly_usdt_vol"] >= thin
            g["liquidity_tier"], g["warn"] = ("thin" if is_thin else "liquid"), bool(is_thin)
        return g
    try:
        _check_gate_table(bad_gate_inverted_thin)
        raise RuntimeError("thin 門檻反轉的 gate 通過了決策表 — 橡皮章")
    except AssertionError:
        pass

    def bad_gate_no_hourly_scale(df, symbol, interval, cfg):
        g = dict(E.universe_gate(df, symbol, interval, cfg))
        if g["med_hourly_usdt_vol"] is not None and interval == "15m":
            g["med_hourly_usdt_vol"] /= 4.0
        return g
    try:
        _check_gate_table(bad_gate_no_hourly_scale)
        raise RuntimeError("15m 未換算每小時的 gate 通過了決策表 — 橡皮章")
    except AssertionError:
        pass


def test_universe_mode_static_dynamic():
    calls = []

    def fetch_ok():
        calls.append(1)
        return ["ZZ1USDT", "ZZ2USDT"]
    logs = []
    log = logs.append
    c = dict(universe_mode="static", symbols=["A"])
    assert D._apply_universe_mode(c, fetch=fetch_ok, log=log) == ("static", False) and c["symbols"] == ["A"] and not calls
    c = dict(universe_mode="dynamic", symbols=["A"])
    assert D._apply_universe_mode(c, fetch=fetch_ok, log=log) == ("dynamic", True) and c["symbols"] == ["ZZ1USDT", "ZZ2USDT"]
    c = dict(symbols=["A"])
    assert D._apply_universe_mode(c, fetch=fetch_ok, log=log) == ("dynamic", True) and c["symbols"] == ["ZZ1USDT", "ZZ2USDT"]
    c = dict(universe_mode="dynamic", symbols=["A"])
    assert D._apply_universe_mode(c, fetch=lambda: None, log=log) == ("dynamic", False) and c["symbols"] == ["A"]
    c = dict(universe_mode="dynamic", symbols=["A"])
    assert D._apply_universe_mode(c, fetch=lambda: [], log=log) == ("dynamic", False) and c["symbols"] == ["A"]
    c = dict(universe_mode="typo", symbols=["A"])
    n0 = len(logs)
    assert D._apply_universe_mode(c, fetch=fetch_ok, log=log) == ("static", False) and c["symbols"] == ["A"]
    assert len(logs) == n0 + 1 and "WARN" in logs[-1]
    assert D.CONFIG["universe_mode"] == "static"
    assert D.CONFIG["symbols"] == ["XAUUSDT", "XAGUSDT", "CLUSDT", "BZUSDT", "SNDKUSDT", "MUUSDT", "MSTRUSDT",
                                   "CRCLUSDT", "QQQUSDT", "NVDAUSDT", "INTCUSDT"], D.CONFIG["symbols"]
    assert D.CONFIG["intervals"] == ["15m", "1h"], D.CONFIG["intervals"]
    assert D.CONFIG["max_hold_bars_by_interval"] == {"15m": 192, "1h": 48}
    assert list(D.STATIC_SYMBOLS) == D.CONFIG["symbols"], "STATIC_SYMBOLS 快照必須等於靜態清單(static 模式下 CONFIG 未被覆寫)"
    rsrc = open(os.path.join(HERE, "research.py"), encoding="utf-8").read()
    assert "STATIC_SYMBOLS" in rsrc and "--universe" in rsrc and "--no-universe-gate" in rsrc and "--all-strategies" in rsrc
    src = open(os.path.join(HERE, "qr_data.py"), encoding="utf-8").read()
    assert "_apply_universe_mode(CONFIG)" in src, "qr_data.py 檔尾未依 universe_mode 分流"
    tree = ast.parse(src)
    for n in tree.body:
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "CONFIG":
                    raise AssertionError("qr_data.py 模組層直接覆寫 CONFIG[...]")
        if isinstance(n, ast.Try):
            for b in n.body:
                if isinstance(b, ast.If) or (isinstance(b, ast.Assign) and any(
                        isinstance(t, ast.Subscript) for t in b.targets)):
                    raise AssertionError("qr_data.py 檔尾 try 內仍有無條件覆寫路徑")
    def always_overwrite(cfg, fetch=None, log=None):
        cfg["symbols"] = list(fetch())
        return ("dynamic", True)
    c = dict(universe_mode="static", symbols=["A"])
    always_overwrite(c, fetch=fetch_ok)
    assert c["symbols"] != ["A"], "負控失效"


def _check_applicable_table(applicable):
    assert applicable("funding_fade", "XAUUSDT") is False
    assert applicable("funding_trend", "CLUSDT") is False
    assert applicable("funding_fade", "BTCUSDT") is True
    assert applicable("bbands", "XAUUSDT") is True
    assert applicable("donchian", "BZUSDT") is True
    assert applicable("rsi2", "NVDAUSDT") is True
    assert applicable("supertrend", "ETHUSDT") is True
    assert applicable("no_such_strategy", "XAUUSDT") is False


def test_asset_class_and_applicable():
    table = {"XAUUSDT": "metal", "XAGUSDT": "metal", "XPTUSDT": "metal", "XPDUSDT": "metal", "COPPERUSDT": "metal", "XAUUSD": "metal",
             "CLUSDT": "energy", "BZUSDT": "energy", "NATGASUSDT": "energy",
             "BTCUSDT": "crypto", "ETHUSDT": "crypto", "ETHUSDC": "crypto", "1000PEPEUSDT": "crypto",
             "NVDAUSDT": "equity", "SOXLUSDT": "equity", "SPYUSDT": "equity", "MUUSDT": "equity", "xauusdt": "metal"}
    for sym, exp in table.items():
        assert S.asset_class_of(sym) == exp, (sym, S.asset_class_of(sym), exp)
    _check_applicable_table(S.applicable)
    assert S.applicable("x", "XAUUSDT", spec=dict(asset_classes=["crypto"])) is False
    assert S.applicable("x", "XAUUSDT", spec=dict(asset_classes=["metal"])) is True
    assert S.applicable("x", "XAUUSDT", spec=dict(fn=None, grid={})) is True
    assert set(S.ASSET_CLASSES) == {"metal", "energy", "equity", "crypto"}
    for name, spec in S.STRATEGIES.items():
        for k in ("hypothesis", "expected_regime", "failure_regime"):
            assert isinstance(spec.get(k), str) and len(spec[k]) >= 2, (name, k)
        assert len(spec["hypothesis"]) >= 10 and any("一" <= ch <= "鿿" for ch in spec["hypothesis"]), name
        assert isinstance(spec["asset_classes"], list) and set(spec["asset_classes"]) <= set(S.ASSET_CLASSES), name
        assert "\n" not in spec["hypothesis"], "hypothesis 不得含換行(results.csv 單列)"
    for name in ("funding_fade", "funding_trend"):
        assert S.STRATEGIES[name]["asset_classes"] == ["crypto"], "資金費策略必須只適用 crypto(TradFi 永續機制不成立)"
    for name in ("bbands", "rsi2", "wick_rsi", "ema_cross", "donchian", "supertrend", "roc_mom", "squeeze"):
        assert set(S.STRATEGIES[name]["asset_classes"]) == set(S.ASSET_CLASSES), name
    try:
        _check_applicable_table(lambda n, s, spec=None: True)
        raise RuntimeError("applicable 恆 True 通過了表 — 橡皮章")
    except AssertionError:
        pass


def test_max_hold_by_interval_and_validate():
    cfg = dict(D.CONFIG)
    assert E._resolve_max_hold(cfg, "15m") == 192 and E._resolve_max_hold(cfg, "1h") == 48
    assert E._resolve_max_hold(cfg, "1d") == 48 and E._resolve_max_hold(cfg, "4h") == 48
    nokey = {k: v for k, v in cfg.items() if k != "max_hold_bars_by_interval"}
    assert E._resolve_max_hold(nokey, "15m") == nokey["max_hold_bars"] == 48
    assert E._resolve_max_hold(dict(cfg, max_hold_bars_by_interval=None), "15m") == 48
    assert E._resolve_max_hold(dict(cfg, max_hold_bars_by_interval={"15m": None}), "15m") == 48
    assert E._resolve_max_hold(dict(cfg, max_hold_bars=7, max_hold_bars_by_interval={}), "15m") == 7
    E._universe_validate(cfg)
    E._universe_validate({k: v for k, v in cfg.items() if k not in ("universe_mode", "min_history_days",
                                                                     "min_hourly_usdt_vol", "thin_liquidity_usdt",
                                                                     "max_hold_bars_by_interval")})
    E._universe_validate(dict(cfg, min_history_days=None))
    for bad in (dict(cfg, universe_mode="typo"), dict(cfg, min_history_days=-1), dict(cfg, min_hourly_usdt_vol=True),
                dict(cfg, thin_liquidity_usdt="x"), dict(cfg, max_hold_bars_by_interval=[192]),
                dict(cfg, max_hold_bars_by_interval={"15m": 0}), dict(cfg, max_hold_bars_by_interval={"15m": "abc"}),
                dict(cfg, max_hold_bars_by_interval={"15m": True})):
        try:
            E._universe_validate(bad)
            raise RuntimeError(f"_universe_validate 放行了壞設定:{ {k: bad[k] for k in bad if k in ('universe_mode','min_history_days','min_hourly_usdt_vol','thin_liquidity_usdt','max_hold_bars_by_interval')} }")
        except ValueError:
            pass


def _check_lane_table(lane_cfg, eligible):
    base = dict(D.CONFIG, max_hold_bars=48, max_hold_bars_by_interval={"15m": 192, "1h": 48}, slippage=0.0002)
    c = lane_cfg(base, "XAUUSDT", "15m", None)
    assert c["max_hold_bars"] == 192 and c is not base and c["slippage"] == 0.0002, c.get("max_hold_bars")
    assert lane_cfg(base, "XAUUSDT", "1h", None) is base, "未命中須回同一物件(位元相同)"
    assert lane_cfg(base, "XAUUSDT", "4h", {}) is base
    c = lane_cfg(base, "XAUUSDT", "1h", {"XAUUSDT": 0.001})
    assert c["slippage"] == 0.001 and c["max_hold_bars"] == 48
    c = lane_cfg(base, "XAUUSDT", "15m", {"XAUUSDT": 0.001})
    assert c["slippage"] == 0.001 and c["max_hold_bars"] == 192
    c = lane_cfg(base, "CLUSDT", "15m", {"XAUUSDT": 0.001})
    assert c["slippage"] == 0.0002 and c["max_hold_bars"] == 192
    nokey = {k: v for k, v in base.items() if k != "max_hold_bars_by_interval"}
    assert lane_cfg(nokey, "XAUUSDT", "15m") is nokey, "鍵缺 = 舊行為 = 同一物件"
    assert base["max_hold_bars"] == 48 and base["slippage"] == 0.0002, "不得就地改 cfg"
    el, na = eligible(base, "XAUUSDT")
    assert set(na) == {"funding_fade", "funding_trend"} and len(el) == 8 and "funding_fade" not in el, (list(el), na)
    assert list(el) == [n for n in S.STRATEGIES if n not in na], "須保 STRATEGIES 原序"
    el, na = eligible(base, "BTCUSDT")
    assert len(el) == 10 and na == []
    el, na = eligible(dict(base, all_strategies=True), "XAUUSDT")
    assert len(el) == 10 and na == [], "--all-strategies 全放行"
    el, na = eligible(base, "CLUSDT", strategies={"a": dict(asset_classes=["crypto"]), "b": dict(), "c": dict(asset_classes=["energy"])})
    assert list(el) == ["b", "c"] and na == ["a"], (list(el), na)


def test_lane_cfg_and_eligible_strategies():
    _check_lane_table(E.lane_cfg, E.eligible_strategies)
    def bad_lane_cfg(cfg, symbol, interval, slip_table=None):
        return dict(cfg, slippage=slip_table[symbol]) if slip_table and symbol in slip_table else cfg
    try:
        _check_lane_table(bad_lane_cfg, E.eligible_strategies)
        raise RuntimeError("忽略 interval 的 lane_cfg 通過了表 — 橡皮章")
    except AssertionError:
        pass
    def bad_eligible(cfg, symbol, strategies=None):
        return dict(S.STRATEGIES if strategies is None else strategies), []
    try:
        _check_lane_table(E.lane_cfg, bad_eligible)
        raise RuntimeError("全放行的 eligible 通過了表 — 橡皮章")
    except AssertionError:
        pass
    try:
        import placebo_gate as P
    except Exception:
        P = None
    if P is not None and hasattr(P, "lane_cfg") and hasattr(P, "strategies_for"):
        base = dict(D.CONFIG, max_hold_bars=48, max_hold_bars_by_interval={"15m": 192, "1h": 48})
        for sym, iv, tab in (("XAUUSDT", "15m", None), ("XAUUSDT", "1h", {"XAUUSDT": 0.001}), ("CLUSDT", "15m", {"XAUUSDT": 0.001})):
            a, b = E.lane_cfg(base, sym, iv, tab), P.lane_cfg(base, sym, iv, tab)
            assert (a["max_hold_bars"], a["slippage"]) == (b["max_hold_bars"], b["slippage"]), (sym, iv)
        for sym in ("XAUUSDT", "CLUSDT", "BTCUSDT", "NVDAUSDT"):
            assert set(E.eligible_strategies(base, sym)[0]) == set(P.strategies_for(S.STRATEGIES, sym, base)), sym


def _placebo_obj(cfg, p95=1.5, **over):
    pl = {"schema": 1, "generated_utc": "2026-09-25T00:00:00Z",
          "universe": {"symbols": list(cfg["symbols"]), "intervals": list(cfg["intervals"])},
          "cfg_fingerprint": E._cfg_fingerprint(cfg), "n_runs": 200, "seed": 7, "block_bars": {"1h": 48},
          "max_t_per_run": [0.5, 1.0], "p95_max_t": p95, "p99_max_t": p95 + 0.5, "per_lane": {}}
    pl.update(over)
    return pl


def test_placebo_rules():
    cfg = dict(D.CONFIG, symbols=["XAUUSDT", "CLUSDT"], intervals=["1h"])
    ok, why = E._placebo_check(_placebo_obj(cfg), cfg)
    assert ok, why
    assert E._placebo_check(_placebo_obj(cfg, universe={"symbols": ["CLUSDT", "XAUUSDT"], "intervals": ["1h"]}), cfg)[0]
    assert not E._placebo_check(_placebo_obj(cfg, universe={"symbols": ["XAUUSDT"], "intervals": ["1h"]}), cfg)[0]
    assert not E._placebo_check(_placebo_obj(cfg, universe={"symbols": ["XAUUSDT", "CLUSDT"], "intervals": ["1h", "15m"]}), cfg)[0]
    for k in E.PLACEBO_FP_KEYS:
        fp = dict(E._cfg_fingerprint(cfg))
        fp[k] = "DIFFERENT"
        assert not E._placebo_check(_placebo_obj(cfg, cfg_fingerprint=fp), cfg)[0], k
        fp = dict(E._cfg_fingerprint(cfg)); fp.pop(k)
        assert not E._placebo_check(_placebo_obj(cfg, cfg_fingerprint=fp), cfg)[0], k
    fp = dict(E._cfg_fingerprint(cfg)); fp["slippage"] = cfg["slippage"] + 1e-15
    assert E._placebo_check(_placebo_obj(cfg, cfg_fingerprint=fp), cfg)[0]
    fp["slippage"] = 0.0003
    assert not E._placebo_check(_placebo_obj(cfg, cfg_fingerprint=fp), cfg)[0]
    c2 = {k: v for k, v in cfg.items() if k != "wf_mode"}
    fp = dict(E._cfg_fingerprint(c2)); fp["wf_mode"] = "single"
    assert E._placebo_check(_placebo_obj(c2, cfg_fingerprint=fp), c2)[0]
    assert not E._placebo_check(_placebo_obj(cfg, schema=2), cfg)[0]
    assert E._placebo_check(_placebo_obj(cfg, comparable_to_run_live=False, non_comparable_reasons=["runs<10"]), cfg)[0]
    assert not E._placebo_check(_placebo_obj(cfg, use_funding=(not bool(cfg.get("use_funding", True)))), cfg)[0]
    assert E._placebo_check(_placebo_obj(cfg, use_funding=bool(cfg.get("use_funding", True))), cfg)[0]
    ok_none, why_none = E._placebo_check(_placebo_obj(cfg, p95_max_t=None), cfg)
    assert not ok_none and "None" in why_none and "不符" not in why_none, why_none
    assert not E._placebo_check(_placebo_obj(cfg, p95_max_t=float("nan")), cfg)[0]
    assert not E._placebo_check("junk", cfg)[0]
    assert not E._placebo_check([1, 2, 3], cfg)[0] and not E._placebo_check(None, cfg)[0]

    cfgp = dict(cfg, intervals=["15m", "1h"], max_hold_bars=48, max_hold_bars_by_interval={"15m": 192, "1h": 48})
    prov = dict(all_strategies=False, universe_gate=True, max_hold_bars_by_interval_used={"15m": 192, "1h": 48},
                strategies=list(S.STRATEGIES))
    assert E._placebo_check(_placebo_obj(cfgp, **prov), cfgp) == (True, "ok"), "四鍵全符須 ok"
    ok, why = E._placebo_check(_placebo_obj(cfgp, **prov), dict(cfgp, all_strategies=True))
    assert not ok and "all_strategies" in why, why
    ok, why = E._placebo_check(_placebo_obj(cfgp, **dict(prov, all_strategies=True)), cfgp)
    assert not ok and "all_strategies" in why, why
    assert E._placebo_check(_placebo_obj(cfgp, **dict(prov, all_strategies=True)), dict(cfgp, all_strategies=True))[0]
    ok, why = E._placebo_check(_placebo_obj(cfgp, **prov), dict(cfgp, universe_gate=False))
    assert not ok and "universe_gate" in why, why
    ok, why = E._placebo_check(_placebo_obj(cfgp, **dict(prov, universe_gate=False)), cfgp)
    assert not ok and "universe_gate" in why, why
    assert E._placebo_check(_placebo_obj(cfgp, **dict(prov, universe_gate=False)), dict(cfgp, universe_gate=False))[0]
    ok, why = E._placebo_check(_placebo_obj(cfgp, **prov), dict(cfgp, max_hold_bars_by_interval={"15m": 96, "1h": 48}))
    assert not ok and "max_hold_bars_by_interval_used[15m]" in why, why
    ok, why = E._placebo_check(_placebo_obj(cfgp, **dict(prov, max_hold_bars_by_interval_used={"1h": 48})), cfgp)
    assert not ok and "缺 15m" in why, why
    ok, why = E._placebo_check(_placebo_obj(cfgp, **dict(prov, max_hold_bars_by_interval_used=[192, 48])), cfgp)
    assert not ok and "非 dict" in why, why
    c_no_tab = {k: v for k, v in cfgp.items() if k != "max_hold_bars_by_interval"}
    assert not E._placebo_check(_placebo_obj(c_no_tab, **prov), c_no_tab)[0]
    assert E._placebo_check(_placebo_obj(c_no_tab, **dict(prov, max_hold_bars_by_interval_used={"15m": 48, "1h": 48})), c_no_tab)[0]
    ok, why = E._placebo_check(_placebo_obj(cfgp, **dict(prov, strategies=["donchian", "bbands"])), cfgp)
    assert not ok and "strategies" in why and "少跑" in why, why
    assert E._placebo_check(_placebo_obj(cfgp, **dict(prov, strategies=["a", "b"])), cfgp, strategies={"a": {}, "b": {}})[0]
    assert not E._placebo_check(_placebo_obj(cfgp, **dict(prov, strategies="donchian")), cfgp)[0]
    assert E._placebo_check(_placebo_obj(cfgp), dict(cfgp, all_strategies=True, universe_gate=False))[0]
    assert E._placebo_power_warning(dict(n_runs=200, n_runs_valid=3)) and "n_runs_valid=3/200" in E._placebo_power_warning(dict(n_runs=200, n_runs_valid=3))
    assert E._placebo_power_warning(dict(n_runs=200, n_runs_valid=80))
    assert E._placebo_power_warning(dict(n_runs=200, n_runs_valid=150)) == ""
    assert E._placebo_power_warning(dict(n_runs=200)) == "" and E._placebo_power_warning(dict(n_runs=30, n_runs_valid=30)) == ""

    rv = dict(validation_status="VALID", oos=dict(tstat=2.0), rejection_reasons=[])
    ri = dict(validation_status="INVALID", oos=dict(tstat=9.0), rejection_reasons=["FULL_SAMPLE_FIT"])
    rs = dict(validation_status="VALID", oos=dict(n=3, tstat=4.0), rejection_reasons=["INSUFFICIENT_OOS_TRADES"])
    rn = dict(validation_status="VALID", oos=dict(tstat=4.0), rejection_reasons=["NEGATIVE_OOS_TOTAL", "MT_FAIL"])
    assert E._placebo_pass(rv, 1.5) is True and E._placebo_pass(rv, 2.5) is False
    assert E._placebo_pass(rv, 2.0) is False
    assert E._placebo_pass(ri, 1.5) is False and E._placebo_pass(rv, None) is None
    assert E._placebo_pass(rs, 2.5) is None, "小 n 列不在 null 母體 → 不可評估(None),不得標 PASS"
    assert E._placebo_pass(rs, None) is None
    assert E._placebo_pass(rn, 2.5) is True
    assert E._placebo_eligible(rv) and E._placebo_eligible(rn) and not E._placebo_eligible(rs) and not E._placebo_eligible(ri)
    assert E._placebo_pass(dict(validation_status="VALID", oos=dict(tstat=3.0)), 2.5) is True

    out = tempfile.mkdtemp(prefix="ug_pl_")
    try:
        c3 = dict(cfg, out_dir=out)
        p95, msg, pl = E._load_placebo(c3)
        assert p95 is None and pl is None and "placebo_gate.py" in msg
        pth = os.path.join(out, "placebo_null.json")
        for bad in ("{ not json", "[1, 2, 3]", "null", "42", '"str"'):
            with open(pth, "w", encoding="utf-8") as f:
                f.write(bad)
            try:
                p95, msg, pl = E._load_placebo(c3)
            except Exception as e:
                raise AssertionError(f"_load_placebo 對 {bad!r} 拋出 {type(e).__name__}:{e}(整趟研究會零輸出)")
            assert p95 is None and pl is None and "placebo_pass 全列 None" in msg, (bad, msg)
        with open(pth, "w", encoding="utf-8") as f:
            json.dump(_placebo_obj(c3, p95=1.25), f)
        p95, msg, pl = E._load_placebo(c3)
        assert p95 == 1.25 and "生效" in msg and pl["n_runs"] == 200 and "太少" not in msg
        with open(pth, "w", encoding="utf-8") as f:
            json.dump(_placebo_obj(c3, p95=1.25, n_runs_valid=5), f)
        p95, msg, pl = E._load_placebo(c3)
        assert p95 == 1.25 and "生效" in msg and "n_runs_valid=5/200 太少" in msg, msg
        with open(pth, "w", encoding="utf-8") as f:
            json.dump(_placebo_obj(dict(c3, symbols=["OTHER"])), f)
        p95, msg, pl = E._load_placebo(c3)
        assert p95 is None and "不符" in msg and pl is not None
        with open(pth, "w", encoding="utf-8") as f:
            json.dump(_placebo_obj(c3, p95=1.25, strategies=["donchian", "bbands"]), f)
        assert E._load_placebo(c3, strategies=S.STRATEGIES)[0] is None
        assert E._load_placebo(c3, strategies={"donchian": {}, "bbands": {}})[0] == 1.25
        def old_load(path):
            with open(path, encoding="utf-8") as f:
                pl_ = json.load(f)
            ok_, why_ = E._placebo_check(pl_, c3)
            if not ok_:
                if pl_.get("p95_max_t") is None and isinstance(pl_, dict):
                    return None
            return None
        with open(pth, "w", encoding="utf-8") as f:
            f.write("[1, 2, 3]")
        try:
            old_load(pth)
            raise RuntimeError("舊實作對 JSON 陣列竟沒拋 — 失敗注入無效")
        except AttributeError:
            pass
    finally:
        shutil.rmtree(out, ignore_errors=True)
    assert E._placebo_check(_placebo_obj(cfg, universe={"symbols": ["X"], "intervals": ["1h"]}), cfg) != (True, "ok")


def test_results_prev_and_runs_jsonl():
    out = tempfile.mkdtemp(prefix="ug_prev_")
    try:
        assert E._backup_prev_results(out) is False and not os.path.exists(os.path.join(out, "results_prev.json"))
        with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
            f.write('[{"a": 1}]')
        assert E._backup_prev_results(out) is True
        assert open(os.path.join(out, "results_prev.json"), encoding="utf-8").read() == '[{"a": 1}]'
        assert not [fn for fn in os.listdir(out) if ".tmp." in fn], "備份後不得殘留 tmp"
        p = os.path.join(out, "research_runs.jsonl")
        assert E._append_run_record(out, dict(run_utc="t1", n_rows=1)) is True
        assert E._append_run_record(out, dict(run_utc="t2", n_rows=2, universe={"symbols": ["XAUUSDT"]})) is True
        lines = open(p, encoding="utf-8").read().splitlines()
        assert len(lines) == 2 and json.loads(lines[1])["n_rows"] == 2 and json.loads(lines[1])["universe"]["symbols"] == ["XAUUSDT"]
        with open(p, "a", encoding="utf-8") as f:
            f.write('{"run_utc": "t3", "n_rows"')
        assert E._append_run_record(out, dict(run_utc="t4", n_rows=4)) is True
        lines = open(p, encoding="utf-8").read().splitlines()
        assert len(lines) == 4 and json.loads(lines[-1])["run_utc"] == "t4"
        bad = [ln for ln in lines if not ln.startswith("{") or not ln.endswith("}")]
        assert len(bad) == 1, lines
        good = []
        for ln in lines:
            try:
                good.append(json.loads(ln))
            except Exception:
                pass
        assert [g["run_utc"] for g in good] == ["t1", "t2", "t4"]
        with open(p, "a", encoding="utf-8") as f:
            f.write('{"partial"')
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(run_utc="t5")) + "\n")
        last = open(p, encoding="utf-8").read().splitlines()[-1]
        try:
            json.loads(last)
            raise RuntimeError("裸 append 竟可解析 — 負控失效")
        except ValueError:
            pass
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _e2e_specs():
    return {
        "donchian": dict(fn=S.s_donchian, family="趨勢", grid=dict(dc_n=[10, 20], atr_mult=[2.0], rr=[2.0]),
                         hypothesis="測試用假設:突破後趨勢延續", expected_regime="趨勢", failure_regime="震盪",
                         asset_classes=list(S.ASSET_CLASSES)),
        "funding_fade": dict(fn=S.s_funding_fade, family="資金費", grid=dict(fund_thr=[0.0003], atr_mult=[2.0], rr=[1.5]),
                             hypothesis="測試用假設:資金費擁擠反向", expected_regime="加密過熱", failure_regime="TradFi",
                             asset_classes=["crypto"]),
    }


def _e2e_store():
    return {
        ("XAUUSDT", "1h"): (_kl(2000, 7, STEP["1h"], vol=20_000), None, None, None),
        ("XPTUSDT", "1h"): (_kl(2000, 11, STEP["1h"], vol=2_000), None, None, None),
        ("CLUSDT", "15m"): (_kl(2400, 5, STEP["15m"], vol=5_000), None, None, None),
        ("ZZZUSDT", "1h"): (_kl(2000, 3, STEP["1h"], vol=1.0), None, None, None),
        ("SHORTUSDT", "1h"): (_kl(300, 9, STEP["1h"], vol=20_000), None, None, None),
    }


def _e2e_cfg(out, **kw):
    cfg = dict(D.CONFIG, symbols=["XAUUSDT", "XPTUSDT", "CLUSDT", "ZZZUSDT", "SHORTUSDT"], intervals=["1h", "15m"],
               out_dir=out, no_pause=True, fetch_workers=1, use_funding=False, taker_fee=0.0, slippage=0.0,
               min_trades_train=25, min_trades_oos=5, wf_mode="anchored", wf_folds=4, wf_min_test_bars=100,
               universe_mode="static", min_history_days=20, min_hourly_usdt_vol=50_000, thin_liquidity_usdt=1_000_000,
               max_hold_bars_by_interval={"15m": 192, "1h": 48}, max_hold_bars=48)
    cfg.update(kw)
    return cfg


def _run_live_capture(cfg, store, wf_seen=None):
    saved = (E._fetch_serial, E.STRATEGIES, E.walkforward)
    try:
        E._fetch_serial = lambda cfg_, combos: (store, len(store))
        E.STRATEGIES = _e2e_specs()
        if wf_seen is not None:
            _orig_wf = saved[2]

            def _rec_wf(df, name, spec, cfg_, fl):
                wf_seen.append((len(df), cfg_["max_hold_bars"], cfg_["slippage"]))
                return _orig_wf(df, name, spec, cfg_, fl)
            E.walkforward = _rec_wf
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            E.run_live(cfg)
        return buf.getvalue()
    finally:
        E._fetch_serial, E.STRATEGIES, E.walkforward = saved


def test_run_live_offline_e2e():
    out = tempfile.mkdtemp(prefix="ug_e2e_")
    try:
        cfg = _e2e_cfg(out)
        store = _e2e_store()
        wf_seen = []
        log = _run_live_capture(cfg, store, wf_seen=wf_seen)
        assert "universe:mode=static" in log and "universe_gate=ON" in log, "run_live 開頭缺 universe 告示"
        assert wf_seen, "recorder 沒記到任何 walkforward 呼叫"
        assert {(n, mh) for n, mh, _ in wf_seen} == {(2000, 48), (2400, 192)}, wf_seen
        assert all(s == 0.0 for _, _, s in wf_seen), "無滑點表時 slippage 必須是 cfg 原值"
        assert "[UNIVERSE_GATE] ZZZUSDT 1h" in log and "min_hourly_usdt_vol" in log, log[-3000:]
        assert "[UNIVERSE_GATE] SHORTUSDT 1h" in log and "min_history_days" in log
        assert "[UNIVERSE_GATE] WARN XPTUSDT 1h" in log and "thin" in log
        assert log.count("[NOT_APPLICABLE] funding_fade") == 3, log.count("[NOT_APPLICABLE] funding_fade")
        assert "剔除 2 組" in log and "thin 1 組" in log and "跳過 3 組 (symbol, strategy)" in log
        assert "⚠ 未跑 placebo_gate.py,無法評估偽發現率" in log
        assert "max_hold 192根" in log and "max_hold 48根" in log
        csv_path, json_path = os.path.join(out, "results.csv"), os.path.join(out, "results.json")
        dfc = pd.read_csv(csv_path)
        js = json.load(open(json_path, encoding="utf-8"))
        assert list(dfc.columns)[-len(C1_COLS):] == C1_COLS, list(dfc.columns)[-len(C1_COLS):]
        assert list(dfc.columns)[0] == "rank"
        assert set(dfc["symbol"]) == {"XAUUSDT", "XPTUSDT", "CLUSDT"} and set(dfc["strategy"]) == {"donchian"}
        assert len(js) == len(dfc) == 3
        assert dfc.loc[dfc["interval"] == "15m", "max_hold_bars"].eq(192).all()
        assert dfc.loc[dfc["interval"] == "1h", "max_hold_bars"].eq(48).all()
        assert dfc.loc[dfc["symbol"] == "XPTUSDT", "liquidity_tier"].eq("thin").all()
        assert dfc.loc[dfc["symbol"] != "XPTUSDT", "liquidity_tier"].eq("liquid").all()
        assert dfc["placebo_pass"].isna().all() and dfc["placebo_p95_max_t"].isna().all()
        assert dfc["hypothesis"].str.len().ge(10).all() and dfc["expected_regime"].notna().all() and dfc["failure_regime"].notna().all()
        assert dict(zip(dfc["symbol"], dfc["asset_class"])) == {"XAUUSDT": "metal", "XPTUSDT": "metal", "CLUSDT": "energy"}
        h = dict(zip(dfc["symbol"], dfc["history_days"]))
        assert abs(h["XAUUSDT"] - 1999 / 24) < 0.2 and abs(h["CLUSDT"] - 2399 / 96) < 0.2, h
        v = dict(zip(dfc["symbol"], dfc["med_hourly_usdt_vol"]))
        assert 1_000_000 < v["XAUUSDT"] < 4_000_000 and 100_000 < v["XPTUSDT"] < 400_000 and 1_000_000 < v["CLUSDT"] < 4_000_000, v
        for j in js:
            assert all(k in j for k in C1_COLS), sorted(set(C1_COLS) - set(j))
            assert j["placebo_pass"] is None and j["placebo_p95_max_t"] is None
            assert isinstance(j["max_hold_bars"], int) and j["liquidity_tier"] in ("liquid", "thin")
            assert j["asset_class"] == S.asset_class_of(j["symbol"]) and len(j["hypothesis"]) >= 10
        for j, (_, row) in zip(js, dfc.iterrows()):
            assert j["symbol"] == row["symbol"] and j["max_hold_bars"] == row["max_hold_bars"] and j["liquidity_tier"] == row["liquidity_tier"]
        assert not os.path.exists(os.path.join(out, "results_prev.json")), "首次 run 不應有 results_prev.json"
        runs = open(os.path.join(out, "research_runs.jsonl"), encoding="utf-8").read().splitlines()
        assert len(runs) == 1
        rec = json.loads(runs[0])
        assert set(rec) >= {"run_utc", "universe", "cfg_fingerprint", "n_rows", "n_valid", "results_md5"}
        assert rec["n_rows"] == 3 and rec["n_valid"] == sum(1 for j in js if j["validation_status"] == "VALID")
        assert rec["results_md5"] == hashlib.md5(open(json_path, "rb").read()).hexdigest()
        assert set(rec["universe"]["symbols"]) == set(cfg["symbols"]) and rec["cfg_fingerprint"] == E._cfg_fingerprint(cfg)
        assert rec["n_universe_gate_skip"] == 2 and rec["n_not_applicable"] == 3 and rec["n_thin"] == 1
        assert rec["max_hold_bars_by_interval"] == {"1h": 48, "15m": 192}, rec.get("max_hold_bars_by_interval")
        assert set(rec["strategies"]) == {"donchian", "funding_fade"} and rec["all_strategies"] is False and rec["universe_gate"] is True
        assert rec["n_placebo_eligible"] == sum(1 for j in js if E._placebo_eligible(j)) and rec["placebo_p95_max_t"] is None
        first_json = open(json_path, "rb").read()

        kl15 = store[("CLUSDT", "15m")][0]
        df15, fl15, qa15 = E.prepare_lane_df(kl15, None, None, None, "CLUSDT", "15m", cfg)
        assert not qa15["skip"]
        spec_dc = _e2e_specs()["donchian"]
        c_base = {k: v for k, v in cfg.items() if k != "max_hold_bars_by_interval"}
        r192 = E.walkforward(df15, "donchian", spec_dc, dict(c_base, max_hold_bars=192), fl15)
        r48 = E.walkforward(df15, "donchian", spec_dc, dict(c_base, max_hold_bars=48), fl15)
        row15 = next(j for j in js if j["symbol"] == "CLUSDT" and j["interval"] == "15m")
        got = row15["oos"] if row15["oos"] is not None else row15["insample_"]
        key = lambda o: (int(o["n"]), float(o["total"]), float(o["tstat"]))
        assert key(got) == key(r192["oos"]), f"15m 列的 OOS ≠ max_hold=192 直接重算:{key(got)} vs {key(r192['oos'])}(標籤 192、實跑非 192)"
        assert row15["params"] == r192["params"] and row15["validation_status"] == r192["validation_status"]
        assert key(r48["oos"]) != key(r192["oos"]), f"48 與 192 的 OOS 竟相等 {key(r48['oos'])} — 此資料無法分辨,測試失去鑑別力"
        assert key(got) != key(r48["oos"])
        kl1h = store[("XAUUSDT", "1h")][0]
        df1h, fl1h, _ = E.prepare_lane_df(kl1h, None, None, None, "XAUUSDT", "1h", cfg)
        r1h = E.walkforward(df1h, "donchian", spec_dc, dict(c_base, max_hold_bars=48), fl1h)
        row1h = next(j for j in js if j["symbol"] == "XAUUSDT" and j["interval"] == "1h")
        got1h = row1h["oos"] if row1h["oos"] is not None else row1h["insample_"]
        assert key(got1h) == key(r1h["oos"]), (key(got1h), key(r1h["oos"]))

        with open(os.path.join(out, "placebo_null.json"), "w", encoding="utf-8") as f:
            json.dump(_placebo_obj(cfg, p95=1.0), f)
        log2 = _run_live_capture(cfg, store)
        assert "placebo_null.json 生效" in log2 and "placebo 通過 " in log2 and "(p95_max_t=1.00" in log2, log2[-2500:]
        assert "未跑 placebo_gate.py" not in log2
        assert "已備份為 results_prev.json" in log2
        assert open(os.path.join(out, "results_prev.json"), "rb").read() == first_json
        js2 = json.load(open(json_path, encoding="utf-8"))
        dfc2 = pd.read_csv(csv_path)
        for j in js2:
            assert j["placebo_p95_max_t"] == 1.0
            if j["validation_status"] != "VALID":
                exp = False
            elif "INSUFFICIENT_OOS_TRADES" in j["rejection_reasons"]:
                exp = None
            else:
                exp = (j["oos"]["tstat"] > 1.0)
            assert j["placebo_pass"] is exp, (j["symbol"], j["placebo_pass"], exp, j["rejection_reasons"])
        assert dfc2["placebo_p95_max_t"].eq(1.0).all()
        csv_pp = [None if pd.isna(x) else bool(x) for x in dfc2["placebo_pass"]]
        assert csv_pp == [j["placebo_pass"] for j in js2], (csv_pp, [j["placebo_pass"] for j in js2])
        n_pass_top = sum(1 for j in js2 if j["placebo_pass"] and E.rankable(j))
        n_pass_all = sum(1 for j in js2 if j["placebo_pass"])
        n_elig = sum(1 for j in js2 if E._placebo_eligible(j))
        assert f"placebo 通過 {n_pass_top}/" in log2 and f"合格列 {n_pass_all}/{n_elig}" in log2, log2[-1500:]
        assert f"min_trades_oos={cfg['min_trades_oos']}" in log2
        assert json.loads(open(os.path.join(out, "research_runs.jsonl"), encoding="utf-8").read().splitlines()[1])["n_placebo_eligible"] == n_elig
        runs = open(os.path.join(out, "research_runs.jsonl"), encoding="utf-8").read().splitlines()
        assert len(runs) == 2 and json.loads(runs[1])["placebo_p95_max_t"] == 1.0 and json.loads(runs[1])["results_prev_backed_up"] is True

        with open(os.path.join(out, "placebo_null.json"), "w", encoding="utf-8") as f:
            json.dump(_placebo_obj(dict(cfg, symbols=["XAUUSDT"]), p95=1.0), f)
        cfg3 = _e2e_cfg(out, universe_gate=False, all_strategies=True)
        log3 = _run_live_capture(cfg3, store)
        assert "與本次 run 不符" in log3 and "universe.symbols" in log3
        assert "universe_gate=OFF" in log3 and "applicability=OFF" in log3
        assert "(已停用,本應剔除)ZZZUSDT 1h" in log3 and "(已停用,本應剔除)SHORTUSDT 1h" in log3
        assert "[NOT_APPLICABLE]" not in log3 and "--all-strategies:適用性閘已停用" in log3 and "--no-universe-gate" in log3
        dfc3 = pd.read_csv(csv_path)
        js3 = json.load(open(json_path, encoding="utf-8"))
        assert set(dfc3["symbol"]) == set(cfg3["symbols"]) and set(dfc3["strategy"]) == {"donchian", "funding_fade"}
        assert dfc3["placebo_pass"].isna().all() and all(j["placebo_pass"] is None for j in js3)
        assert dfc3.loc[dfc3["symbol"] == "ZZZUSDT", "liquidity_tier"].eq("thin").all()
        assert dfc3.loc[dfc3["symbol"] == "SHORTUSDT", "history_days"].lt(20).all()
        runs = open(os.path.join(out, "research_runs.jsonl"), encoding="utf-8").read().splitlines()
        assert len(runs) == 3 and json.loads(runs[2])["universe_gate"] is False and json.loads(runs[2])["n_universe_gate_skip"] == 0
        flipped = [(j["validation_status"] == "VALID" and j["oos"]["tstat"] < 1.0) for j in js2]
        actual = [j["placebo_pass"] for j in js2]
        assert flipped != actual or all(j["validation_status"] != "VALID" for j in js2)
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_wiring_ast():
    src = open(os.path.join(HERE, "qr_engine.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_live")
    calls, lines = [], {}
    for n in ast.walk(fn):
        if isinstance(n, ast.Call):
            name = n.func.id if isinstance(n.func, ast.Name) else (n.func.attr if isinstance(n.func, ast.Attribute) else None)
            if name:
                calls.append(name); lines.setdefault(name, []).append(n.lineno)
    for need in ("_universe_validate", "lane_cfg", "eligible_strategies", "_load_placebo", "_placebo_pass", "_placebo_eligible",
                 "_backup_prev_results", "_append_run_record", "asset_class_of", "_assign_ranks"):
        assert need in calls, f"run_live 未呼叫 {need}(決策函式沒接線 = 零防護)"
    fetch = lines.get("_fetch_serial", []) + lines.get("_fetch_parallel", [])
    assert fetch and min(lines["_universe_validate"]) < min(fetch), "run_live 必須在抓資料前呼叫 _universe_validate"
    def _calls_of(fname):
        f_ = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fname)
        return {(n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", None))
                for n in ast.walk(f_) if isinstance(n, ast.Call)}
    assert "_resolve_max_hold" in _calls_of("lane_cfg"), "lane_cfg 未呼叫 _resolve_max_hold"
    assert "applicable" in _calls_of("eligible_strategies"), "eligible_strategies 未呼叫 applicable"
    assert "_placebo_eligible" in _calls_of("_placebo_pass"), "_placebo_pass 未套母體口徑"
    mh_assign = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "res"
        and isinstance(t.slice, ast.Constant) and t.slice.value == "max_hold_bars" for t in n.targets)]
    assert len(mh_assign) == 1, "run_live 應恰有一處寫 res['max_hold_bars']"
    _src_names = {x.id for x in ast.walk(mh_assign[0].value) if isinstance(x, ast.Name)}
    _src_calls = {x.func.id for x in ast.walk(mh_assign[0].value) if isinstance(x, ast.Call) and isinstance(x.func, ast.Name)}
    assert "cfg_sym" in _src_names and "_mh" not in _src_names and "_resolve_max_hold" not in _src_calls, \
        "res['max_hold_bars'] 必須來自 cfg_sym['max_hold_bars'](標籤與實際套用同源)"
    wf_calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "walkforward"]
    assert len(wf_calls) == 1 and isinstance(wf_calls[0].args[3], ast.Name) and wf_calls[0].args[3].id == "cfg_sym", \
        "run_live 的 walkforward 必須吃 cfg_sym"
    lc_calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "lane_cfg"]
    assert lc_calls and min(x.lineno for x in lc_calls) < wf_calls[0].lineno
    dumps = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "dump"]
    assert dumps and min(lines["_load_placebo"]) < min(dumps), "placebo 必須在寫 results.json 前載入"
    assert min(lines["_backup_prev_results"]) < min(dumps), "results_prev 備份必須在覆寫 results.json 之前"
    consts = {n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    for col in C1_COLS:
        assert col in consts, f"run_live 的 results.csv 缺欄 {col}"
    pl = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "prepare_lane_df")
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "universe_gate"
               for n in ast.walk(pl)), "prepare_lane_df 未呼叫 universe_gate(build_portfolio.live 也走這裡)"
    js = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_jsonable")
    jconsts = {n.value for n in ast.walk(js) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    for col in C1_COLS:
        assert col in jconsts, f"_jsonable 缺鍵 {col}"
    r = subprocess.run([sys.executable, os.path.join(HERE, "research.py"), "--help"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", cwd=HERE, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    for flag in ("--universe {static,dynamic}", "--no-universe-gate", "--all-strategies"):
        assert flag in r.stdout, flag
    r0 = dict(symbol="S", interval="1h", strategy="donchian", family="趨勢", params={}, robust=0.0, note="n",
              train=dict(n=0), oos=dict(n=0, total=0.0, tstat=0.0), validation_status="VALID", rejection_reasons=[])
    j0 = E._jsonable(r0)
    assert all(j0[k] is None for k in C1_COLS)
    j1 = E._jsonable(dict(r0, max_hold_bars=192, liquidity_tier="thin", placebo_pass=True, asset_class="metal"))
    assert j1["max_hold_bars"] == 192 and j1["liquidity_tier"] == "thin" and j1["placebo_pass"] is True and j1["asset_class"] == "metal"


def test_fold_estimate_report():
    cfg = dict(D.CONFIG)
    rows = []
    for s in cfg["symbols"]:
        for iv in cfg["intervals"]:
            p = os.path.join(HERE, "data_cache", f"kl_{s}_{iv}_{cfg['lookback_days']}d.csv")
            if not os.path.exists(p):
                rows.append((s, iv, None, None, None, None)); continue
            df = pd.read_csv(p)
            n = len(df)
            test_len = n - int(n * cfg["train_frac"])
            req, k = E._wf_resolve_folds(cfg, test_len)
            g = E.universe_gate(df, s, iv, cfg)
            rows.append((s, iv, n, test_len, k, g))
    print("    折數預估(新 universe;wf_folds=%s wf_min_test_bars=%s train_frac=%s):" % (
        cfg.get("wf_folds"), cfg.get("wf_min_test_bars"), cfg["train_frac"]))
    for s, iv, n, tl, k, g in rows:
        if n is None:
            print(f"      {s:<9} {iv:<4} 快取缺,略過"); continue
        print(f"      {s:<9} {iv:<4} {n:>6} 根 → 測試區 {tl:>5} 根 → {k} 折 | {g['history_days']:.0f} 天 | "
              f"{g['med_hourly_usdt_vol']:>14,.0f} USDT/h | {g['liquidity_tier']}{' | SKIP' if g['skip'] else ''}")
    have = [r for r in rows if r[2] is not None]
    if have:
        for s, iv, n, tl, k, g in have:
            assert tl == n - int(n * cfg["train_frac"]), (s, iv, n, tl)
            assert k == max(1, min(int(cfg["wf_folds"]), tl // int(cfg["wf_min_test_bars"]))), (s, iv, tl, k)
            assert 1 <= k <= cfg["wf_folds"]
            assert g["history_days"] > 0 and g["med_hourly_usdt_vol"] is not None, (s, iv, g)
        xau = [r for r in have if r[0] == "XAUUSDT" and r[1] == "1h"]
        if xau:
            n_xau, k_xau = xau[0][2], xau[0][4]
            assert n_xau >= 6894, f"XAU 1h 快取只增不減(2026-09-25 快照 6894 根;gap-fetch 只 append)→ 現在 {n_xau}:快取被截斷?"
            assert k_xau == cfg["wf_folds"] == 4, (n_xau, k_xau)
        skipped = [f"{r[0]} {r[1]}({';'.join(r[5]['reasons'])})" for r in have if r[5]["skip"]]
        if skipped:
            print(f"      ⚠ 資料守門:現行 universe 的既有快取會被 universe_gate 剔除(非程式回歸,請看資料):{skipped}")


def _run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    p = f = 0
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}"); p += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}"); traceback.print_exc(); f += 1
    print(f"\nuniverse_gate: {p}/{p + f} 通過")
    return f == 0


if __name__ == "__main__":
    sys.exit(0 if _run() else 1)
