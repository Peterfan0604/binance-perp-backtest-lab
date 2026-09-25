#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys
import json
import math
import shutil
import socket
import hashlib
import subprocess
import tempfile
import time
import traceback

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _blocked(*a, **k):
    raise OSError("network blocked by test_promotion_portfolio_check (offline-only)")


socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.create_connection = _blocked
socket.getaddrinfo = _blocked

_SITECUSTOMIZE = (
    "import socket\n"
    "def _blocked(*a, **k):\n"
    "    raise OSError('network blocked by test harness (offline-only)')\n"
    "socket.socket.connect = _blocked\n"
    "socket.socket.connect_ex = _blocked\n"
    "socket.create_connection = _blocked\n"
    "socket.getaddrinfo = _blocked\n"
)

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
os.chdir(BASE)

import numpy as np
import pandas as pd
import portfolio_backtest as PB
import promotion_portfolio_check as PPC
import qr_core as C
import qr_data as D

DAY = 86_400_000
H = 3_600_000
D0 = (1_700_000_000_000 // DAY) * DAY
GOLDEN = os.path.join(BASE, "test_fixtures", "portfolio_backtest_stdout_golden.json")
CLI_VARIANTS = [[], ["--heat-cap", "0.03"], ["--fill-model", "maker"], ["--funding-veto", "0.0003"],
                ["--heat-cap", "0.5", "--fill-model", "maker"]]


def _make_kl(tf, n, seed, price0=100.0, drift=0.0, vol=0.01, start_ms=D0):
    tf_ms = {"1h": H, "15m": 900_000}[tf]
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, vol, n)
    close = price0 * np.exp(np.cumsum(r))
    opn = np.concatenate([[price0], close[:-1]])
    hi = np.maximum(opn, close) * (1 + rng.uniform(0, 0.004, n))
    lo = np.minimum(opn, close) * (1 - rng.uniform(0, 0.004, n))
    ot = start_ms + np.arange(n, dtype="int64") * tf_ms
    return pd.DataFrame(dict(open_time=ot, open=opn, high=hi, low=lo, close=close,
                             volume=rng.uniform(100, 1000, n), close_time=ot + tf_ms - 1))


def _make_saw(n, seed, up=12, down=18, up_step=0.004, down_step=0.0035, noise=0.0005, price0=100.0, start_ms=D0):
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    i = 0
    while i < n:
        k = min(up, n - i); r[i:i + k] = up_step; i += k
        k = min(down, n - i); r[i:i + k] = -down_step; i += k
    r = r + rng.normal(0, noise, n)
    close = price0 * np.exp(np.cumsum(r))
    opn = np.concatenate([[price0], close[:-1]])
    hi = np.maximum(opn, close) * (1 + rng.uniform(0, 0.002, n))
    lo = np.minimum(opn, close) * (1 - rng.uniform(0, 0.002, n))
    ot = start_ms + np.arange(n, dtype="int64") * H
    return pd.DataFrame(dict(open_time=ot, open=opn, high=hi, low=lo, close=close,
                             volume=rng.uniform(100, 1000, n), close_time=ot + H - 1))


def _write_cache(cache_dir, symbol, tf, df, funding=True):
    os.makedirs(cache_dir, exist_ok=True)
    df.to_csv(os.path.join(cache_dir, f"kl_{symbol}_{tf}_720d.csv"), index=False)
    if funding:
        ft = np.arange(int(df["open_time"].iloc[0]), int(df["close_time"].iloc[-1]), 8 * H, dtype="int64") + 1
        pd.DataFrame(dict(fundingTime=ft, fundingRate=np.full(len(ft), 0.0001))).to_csv(
            os.path.join(cache_dir, f"fund_{symbol}_720d.csv"), index=False)


def _write_tradfi_cache(cache_dir):
    real = os.path.join(BASE, "data_cache", "tradfi_symbols.json")
    syms = ["XAUUSDT", "XPTUSDT", "CLUSDT", "BZUSDT"]
    try:
        with open(real, encoding="utf-8") as f:
            syms = json.load(f).get("symbols") or syms
    except Exception:
        pass
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(cache_dir, "tradfi_symbols.json"), "w", encoding="utf-8") as f:
        json.dump({"ts": time.time(), "symbols": syms}, f)


def _spec(sid, symbol, tf="1h", strategy="ema_cross", params=None, risk_pct=0.02, **kw):
    d = dict(id=sid, symbol=symbol, timeframe=tf, strategy=strategy,
             params=dict(params) if params else dict(fast=10, slow=40), family="trend",
             atr_mult=2.0, rr=1.5, exit_mode="fixed", be_trigger=0.0, trail_k=0.0,
             risk_pct=risk_pct, side="both", max_hold_bars=48)
    d.update(kw)
    return d


class _Fixture:
    def __init__(self):
        self.root = tempfile.mkdtemp(prefix="ppc_fx_")
        self.cache = os.path.join(self.root, "data_cache")
        _write_cache(self.cache, "SYNA", "1h", _make_kl("1h", 3000, seed=1))
        _write_cache(self.cache, "SYNC", "1h", _make_kl("1h", 3000, seed=3, vol=0.015))
        _write_cache(self.cache, "SYNB", "15m", _make_kl("15m", 6000, seed=2, vol=0.004))
        _write_cache(self.cache, "SYNF", "1h", _make_kl("1h", 3000, seed=4), funding=False)
        Lkl = _make_kl("1h", 6000, seed=5)
        _write_cache(self.cache, "SYNL", "1h", Lkl)
        _write_cache(self.cache, "SYNLT", "1h", Lkl.iloc[-1200:].reset_index(drop=True))
        _write_cache(self.cache, "SYNLS", "1h", Lkl.iloc[-400:].reset_index(drop=True))
        seg1 = _make_saw(1440, seed=7, start_ms=D0 - 60 * DAY)
        seg2 = _make_kl("1h", 3000, seed=3, vol=0.003, price0=float(seg1["close"].iloc[-1]), start_ms=D0)
        _write_cache(self.cache, "SYNE", "1h", pd.concat([seg1, seg2], ignore_index=True))
        v1 = _make_kl("1h", 1500, seed=8, vol=0.002)
        v2 = _make_kl("1h", 1500, seed=9, vol=0.02, price0=float(v1["close"].iloc[-1]), start_ms=D0 + 1500 * H)
        _write_cache(self.cache, "SYNV", "1h", pd.concat([v1, v2], ignore_index=True))
        _write_tradfi_cache(self.cache)
        with open(os.path.join(self.root, "sitecustomize.py"), "w", encoding="utf-8") as f:
            f.write(_SITECUSTOMIZE)
        self.A = _spec("EMA_SYNA_1h", "SYNA", dead_zone_calendar="us_weekend")
        self.A2 = _spec("EMA_SYNA_1h_TWIN", "SYNA", dead_zone_calendar="us_weekend")
        self.B = _spec("BB_SYNB_15m", "SYNB", tf="15m", strategy="bbands", params=dict(bb_n=20, bb_k=2.0),
                       family="mean_reversion", rr=1.0, atr_mult=1.5)
        self.Cc = _spec("ROC_SYNC_1h", "SYNC", strategy="roc_mom", params=dict(roc_n=12, roc_thr=0.03))
        self.F = _spec("EMA_SYNF_1h", "SYNF")
        self.M = _spec("EMA_NOPE_1h", "NOPE")
        self.L = _spec("EMA_SYNL_1h", "SYNL")
        self.LT = _spec("EMA_SYNLT_1h", "SYNLT")
        self.LS = _spec("EMA_SYNLS_1h", "SYNLS")
        self.E = _spec("ROC_SYNE_1h", "SYNE", strategy="roc_mom", params=dict(roc_n=12, roc_thr=0.03), risk_pct=0.01)
        self.V = _spec("EMA_SYNV_1h", "SYNV")
        self.V_SPLIT_MS = D0 + 1500 * H

    def env(self):
        e = dict(os.environ)
        e["PYTHONPATH"] = self.root + os.pathsep + BASE
        e["PYTHONIOENCODING"] = "utf-8"
        e["PYTHONDONTWRITEBYTECODE"] = "1"
        return e

    def write_champion(self, path, specs):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"meta": {"note": "synthetic test champion"}, "portfolio": specs}, f, ensure_ascii=False, indent=1)
        return path

    def cli_fixture_md5(self):
        h = hashlib.md5()
        for fn in ("kl_SYNA_1h_720d.csv", "kl_SYNB_15m_720d.csv", "kl_SYNC_1h_720d.csv",
                   "fund_SYNA_720d.csv", "fund_SYNB_720d.csv", "fund_SYNC_720d.csv"):
            with open(os.path.join(self.cache, fn), "rb") as f:
                h.update(f.read())
        return h.hexdigest()

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)


FX = None


def _fx():
    global FX
    if FX is None:
        FX = _Fixture()
    return FX


def _run_offline(spec_list, **kw):
    kw.setdefault("cache_dir", _fx().cache)
    return PB.run_portfolio(spec_list, **kw)


def _run_like_check(spec_list, **kw):
    kw.setdefault("lev_cap", 5.0); kw.setdefault("heat_cap", 0.10); kw.setdefault("sizing", "per_trade")
    return _run_offline(spec_list, **kw)


def _assert_close(a, b, tol, msg=""):
    assert a is not None and b is not None and abs(float(a) - float(b)) <= tol, f"{msg}: {a} vs {b} (tol {tol})"


def _has(ws, prefix):
    return any(w.startswith(prefix) for w in ws)


def _lane_cfg(sp):
    cfg = dict(D.CONFIG); cfg.update(PB.DEFAULT_CFG)
    if sp.get("max_hold_bars") is not None:
        cfg["max_hold_bars"] = int(sp["max_hold_bars"])
    if sp.get("dead_zone_calendar"):
        cfg["dead_zone_calendar"] = str(sp["dead_zone_calendar"])
    return cfg


def _manual_lane(sp, cache_dir):
    cfg = _lane_cfg(sp)
    df, fl = PB.lane_data(sp, cache_dir)
    L, S = C.signals_for_spec(dict(sp), df)
    atr = D.atr(df, 14).values
    ep = dict(atr_mult=float(sp["atr_mult"]), rr=float(sp["rr"]), exit_mode=sp["exit_mode"],
              be_trigger=float(sp["be_trigger"]), trail_k=float(sp["trail_k"]))
    recs = C.backtest(df, L, S, atr, ep, cfg, fl, with_times=True)
    gross = C.backtest(df, L, S, atr, ep, cfg, None)
    med_stop = float(np.nanmedian(float(sp["atr_mult"]) * atr / df["close"].values))
    return df, atr, recs, gross, float(sp["risk_pct"]) / med_stop


def _manual_daily_stats(recs, mult, use=None):
    by_day = {}
    for j, r in enumerate(recs):
        if use is not None and not use[j]:
            continue
        d = int(r["exit_time"]) // DAY
        by_day[d] = by_day.get(d, 0.0) + r["net"] * mult
    if not by_day:
        return 0.0, 0.0, 0
    days = sorted(by_day)
    total = sum(by_day.values())
    cum = peak = 0.0; mdd = 0.0
    for d in range(days[0], days[-1] + 1):
        cum += by_day.get(d, 0.0); peak = max(peak, cum); mdd = max(mdd, peak - cum)
    return total, mdd, days[-1] - days[0] + 1


def _rec(entry_day, exit_day, eq, entry_h=1, exit_h=5):
    return dict(entry_time=D0 + entry_day * DAY + entry_h * H, exit_time=D0 + exit_day * DAY + exit_h * H,
                side=1, net=eq, reason="tp", entry_px=1.0, exit_px=1.0, eq=eq)


FAKE_RECS = {
    "A": [_rec(0, 0, +0.10), _rec(1, 1, -0.05), _rec(2, 3, +0.02)],
    "B": [_rec(1, 1, -0.05), _rec(2, 2, +0.03)],
}


def _fake_out(recs):
    return dict(recs=recs, recs_exec=recs, fund_pnl=0.0, implied_lev=1.0, lev_applied=1.0, lev_scale=1.0,
                lev_mode=None, sizing="median", n_skipped=0, skip_frac=0.0, trades_exec=len(recs), med_stop=0.02, n_bars=100)


def _fake_ex(sp, cfg, lev_cap=None, cache_dir=None, **kw):
    if sp["symbol"] == "MISSING":
        return None
    return _fake_out([dict(r) for r in FAKE_RECS[sp["id"]]])


def test_01_hand_calc_portfolio_math():
    saved = PB.lane_equity_records_ex
    PB.lane_equity_records_ex = _fake_ex
    try:
        specs = [dict(id="A", symbol="X", risk_pct=0.02), dict(id="B", symbol="Y", risk_pct=0.03),
                 dict(id="M", symbol="MISSING", risk_pct=0.01)]
        R = PB.run_portfolio(specs, heat_cap=0.05, cache_dir="/nonexistent")
    finally:
        PB.lane_equity_records_ex = saved
    assert R["n_days"] == 4, R["n_days"]
    _assert_close(R["ret_total"], 0.05, 1e-12, "ret_total")
    _assert_close(R["maxdd"], 0.10, 1e-12, "maxdd")
    _assert_close(R["equity_curve"]["equity"].iloc[-1], 0.05, 1e-12, "equity last")
    assert list(R["equity_curve"]["portfolio"].round(12)) == [0.10, -0.10, 0.03, 0.02]
    _assert_close(R["per_lane"]["A"]["total"], 0.07, 1e-12, "A total")
    _assert_close(R["per_lane"]["A"]["maxdd"], 0.05, 1e-12, "A maxdd")
    _assert_close(R["per_lane"]["B"]["total"], -0.02, 1e-12, "B total")
    _assert_close(R["per_lane"]["B"]["maxdd"], 0.05, 1e-12, "B maxdd")
    assert R["per_lane"]["A"]["trades"] == 3 and R["per_lane"]["B"]["trades"] == 2
    assert R["per_lane"]["A"]["trades_exec"] == 3 and R["per_lane"]["A"]["n_skipped"] == 0
    _assert_close(R["sharpe_ann"], 2.3903, 2e-3, "sharpe")
    _assert_close(R["corr"].loc["A", "B"], 0.45916, 2e-3, "corr A,B")
    _assert_close(R["avg_pairwise_corr"], 0.45916, 2e-3, "avg corr")
    _assert_close(R["heat"], 0.06, 1e-12, "heat")
    _assert_close(R["heat_scale"], 0.05 / 0.06, 1e-12, "heat_scale")
    assert R["skipped"] == ["M"] and any(w == "cache_missing:M" for w in R["warnings"]), R["warnings"]
    assert _has(R["warnings"], "heat_over_cap:")
    assert R["lane_order"] == ["A", "B"] and R["lev_capped_lanes"] == []
    mc = R["max_concurrent"]
    assert mc == dict(max=2, median=1.5, mean=1.5, days=4, days_any=4), mc
    assert list(R["concurrency"].values) == [1, 2, 2, 1]
    saved = PB.lane_equity_records_ex
    try:
        alt = dict(FAKE_RECS); alt["A"] = [_rec(0, 0, +0.10), _rec(1, 1, -0.05), _rec(2, 5, +0.02)]
        PB.lane_equity_records_ex = lambda sp, cfg, lev_cap=None, cache_dir=None, **kw: (
            None if sp["symbol"] == "MISSING" else _fake_out([dict(r) for r in alt[sp["id"]]]))
        R2 = PB.run_portfolio(specs, heat_cap=0.05, cache_dir="/nonexistent")
    finally:
        PB.lane_equity_records_ex = saved
    assert R2["n_days"] == 6 and R2["max_concurrent"]["max"] == 2 and R2["max_concurrent"]["days_any"] == 6, R2["max_concurrent"]
    _assert_close(R2["maxdd"], 0.10, 1e-12, "maxdd alt")
    saved = PB.lane_equity_records_ex
    try:
        def _fake_skip(sp, cfg, lev_cap=None, cache_dir=None, **kw):
            if sp["symbol"] == "MISSING":
                return None
            recs = [dict(r) for r in FAKE_RECS[sp["id"]]]
            if sp["id"] == "A":
                recs[1]["eq"] = 0.0; recs[1]["skipped"] = True
                o = _fake_out(recs); o.update(recs_exec=[recs[0], recs[2]], n_skipped=1, skip_frac=1 / 3, trades_exec=2, lev_mode="skip")
                return o
            return _fake_out(recs)
        PB.lane_equity_records_ex = _fake_skip
        R3 = PB.run_portfolio(specs, heat_cap=0.05, cache_dir="/nonexistent", lev_cap=5.0)
    finally:
        PB.lane_equity_records_ex = saved
    assert list(R3["equity_curve"]["portfolio"].round(12)) == [0.10, -0.05, 0.03, 0.02], R3["equity_curve"]["portfolio"]
    assert list(R3["concurrency"].values) == [1, 1, 2, 1] and R3["lev_capped_lanes"] == ["A"], R3["concurrency"]
    assert R3["per_lane"]["A"]["trades"] == 3 and R3["per_lane"]["A"]["trades_exec"] == 2 and R3["per_lane"]["A"]["n_skipped"] == 1
    assert any(w.startswith("lev_capped:A mode=skip") and "skipped=1/3" in w for w in R3["warnings"]), R3["warnings"]


def test_02_single_lane_synthetic_matches_manual():
    fx = _fx()
    R = _run_offline([fx.A])
    assert R["lane_order"] == [fx.A["id"]] and not R["skipped"], R["warnings"]
    pl = R["per_lane"][fx.A["id"]]
    assert pl["trades"] > 5, pl
    df, atr, recs, gross, mult = _manual_lane(fx.A, fx.cache)
    total, mdd, ndays = _manual_daily_stats(recs, mult)
    assert len(recs) == pl["trades"] == pl["trades_exec"]
    _assert_close(pl["implied_lev"], mult, 1e-12, "implied_lev")
    _assert_close(pl["total"], total, 1e-12, "lane total")
    _assert_close(R["ret_total"], total, 1e-12, "ret_total")
    _assert_close(pl["maxdd"], mdd, 1e-12, "lane maxdd")
    _assert_close(R["maxdd"], mdd, 1e-12, "portfolio maxdd")
    assert R["n_days"] == ndays
    assert R["max_concurrent"]["max"] == 1 and R["max_concurrent"]["days"] == R["n_days"]
    assert pl["data_start"] == int(df["open_time"].iloc[0]) and pl["data_end"] == int(df["open_time"].iloc[-1])
    assert pl["data_start_day"] == pd.Timestamp(D0, unit="ms") and pl["data_end_day"] == pd.Timestamp(int(df["open_time"].iloc[-1]), unit="ms").floor("D")
    t = PB.lane_equity_records(fx.A, _lane_cfg(fx.A), cache_dir=fx.cache)
    assert len(t) == 3 and len(t[0]) == len(recs) and abs(t[2] - mult) < 1e-12
    Rf = _run_offline([fx.F])
    assert Rf["lane_order"] == [fx.F["id"]] and Rf["per_lane"][fx.F["id"]]["fund_pnl"] == 0.0


def test_03_lev_cap_scale_mode_and_none_bitwise():
    fx = _fx()
    R0 = _run_offline([fx.A], lev_cap=None)
    implied = R0["per_lane"][fx.A["id"]]["implied_lev"]
    assert implied > 0
    Rh = _run_offline([fx.A], lev_cap=implied / 2, lev_mode="scale")
    ph = Rh["per_lane"][fx.A["id"]]
    assert Rh["lev_capped_lanes"] == [fx.A["id"]] and any(w.startswith("lev_capped:") and "mode=scale" in w for w in Rh["warnings"])
    _assert_close(ph["lev_scale"], 0.5, 1e-12, "lev_scale")
    _assert_close(ph["implied_lev"], implied, 0, "implied unchanged")
    _assert_close(ph["lev_applied"], implied / 2, 1e-12, "lev_applied")
    _assert_close(ph["total"], 0.5 * R0["per_lane"][fx.A["id"]]["total"], 1e-12, "total halves")
    _assert_close(ph["maxdd"], 0.5 * R0["per_lane"][fx.A["id"]]["maxdd"], 1e-12, "maxdd halves")
    _assert_close(Rh["ret_total"], 0.5 * R0["ret_total"], 1e-12, "portfolio total halves")
    _assert_close(Rh["maxdd"], 0.5 * R0["maxdd"], 1e-12, "portfolio maxdd halves")
    _assert_close(Rh["sharpe_ann"], R0["sharpe_ann"], 1e-9, "sharpe scale-invariant")
    _assert_close(ph["fund_pnl"], 0.5 * R0["per_lane"][fx.A["id"]]["fund_pnl"], 1e-12, "fund_pnl halves")
    assert ph["n_skipped"] == 0 and ph["trades_exec"] == ph["trades"]
    for cap in (implied * 2, None, 0.0, -1.0):
        Rb = _run_offline([fx.A], lev_cap=cap, lev_mode="scale")
        assert Rb["lev_capped_lanes"] == [], cap
        assert np.array_equal(Rb["equity_curve"].values, R0["equity_curve"].values), cap
        pb = dict(Rb["per_lane"][fx.A["id"]]); p0 = dict(R0["per_lane"][fx.A["id"]])
        pb.pop("lev_mode"); p0.pop("lev_mode")
        assert pb == p0, cap
        assert Rb["portfolio"] == R0["portfolio"], cap
    saved = PB._lev_scale
    PB._lev_scale = lambda implied_lev, lev_cap: (float(implied_lev) / float(lev_cap)) if (lev_cap and implied_lev > lev_cap) else 1.0
    try:
        Rx = _run_offline([fx.A], lev_cap=implied / 2, lev_mode="scale")
        try:
            _assert_close(Rx["per_lane"][fx.A["id"]]["total"], 0.5 * R0["per_lane"][fx.A["id"]]["total"], 1e-12, "inj")
            raise RuntimeError("reversed lev scaling passed the halving check — rubber stamp")
        except AssertionError:
            pass
    finally:
        PB._lev_scale = saved
    assert PB._lev_scale(3.0, None) == 1.0 and PB._lev_scale(3.0, 5.0) == 1.0 and PB._lev_scale(3.0, 0) == 1.0
    _assert_close(PB._lev_scale(10.0, 5.0), 0.5, 1e-15, "_lev_scale")
    for bad in ("skp", "", None):
        try:
            _run_offline([fx.A], lev_cap=1.0, lev_mode=bad)
            raise RuntimeError(f"lev_mode={bad!r} accepted silently")
        except ValueError:
            pass


def test_03b_lev_cap_skip_mode_per_trade():
    fx = _fx()
    sp = fx.V; key = sp["id"]
    cfg = _lane_cfg(sp)
    df, atr, recs, gross, mult = _manual_lane(sp, fx.cache)
    ot = df["open_time"].values
    lev = []
    for r in recs:
        i = int(np.searchsorted(ot, r["entry_time"])); assert ot[i] == r["entry_time"] and i >= 1
        lev.append(0.02 / (2.0 * atr[i - 1] / r["entry_px"]))
    lev = np.array(lev)
    cap = 1.0; thr = cap * 0.95
    mask = lev > thr
    n_skip = int(mask.sum()); n = len(recs)
    assert 0 < n_skip < n, (n_skip, n)
    et = np.array([r["entry_time"] for r in recs])
    assert mask[et < fx.V_SPLIT_MS].all() and not mask[et >= fx.V_SPLIT_MS].any(), "夾具:低波動段全跳、高波動段全留"
    o0 = PB.lane_equity_records_ex(sp, cfg, lev_cap=None, cache_dir=fx.cache)
    os_ = PB.lane_equity_records_ex(sp, cfg, lev_cap=cap, cache_dir=fx.cache)
    assert os_["lev_mode"] == "skip" and o0["lev_mode"] is None
    assert os_["n_skipped"] == n_skip and os_["trades_exec"] == n - n_skip and abs(os_["skip_frac"] - n_skip / n) < 1e-15
    assert len(os_["recs"]) == n and len(os_["recs_exec"]) == n - n_skip
    assert np.allclose(os_["lev_tr"], lev, rtol=0, atol=1e-12) and np.allclose(o0["lev_tr"], lev, rtol=0, atol=1e-12)
    _assert_close(os_["lev_tr_med"], float(np.median(lev)), 1e-12, "lev_tr_med")
    _assert_close(os_["lev_tr_max"], float(lev.max()), 1e-12, "lev_tr_max")
    for j in range(n):
        if mask[j]:
            assert os_["recs"][j]["eq"] == 0.0 and os_["recs"][j]["skipped"] is True, j
        else:
            assert os_["recs"][j]["eq"] == o0["recs"][j]["eq"] == recs[j]["net"] * mult, j
            assert os_["recs"][j]["skipped"] is False
    fp = (sum(r["net"] for r, s in zip(recs, mask) if not s) - sum(g for g, s in zip(gross, mask) if not s)) * mult
    _assert_close(os_["fund_pnl"], fp, 1e-15, "fund_pnl skip")
    total, mdd, ndays = _manual_daily_stats(recs, mult, use=~mask)
    Rs = _run_offline([sp], lev_cap=cap)
    ps = Rs["per_lane"][key]
    _assert_close(ps["total"], total, 1e-12, "skip total"); _assert_close(ps["maxdd"], mdd, 1e-12, "skip maxdd")
    assert ps["trades"] == n and ps["trades_exec"] == n - n_skip and ps["n_skipped"] == n_skip and ps["lev_mode"] == "skip"
    assert Rs["lev_capped_lanes"] == [key] and Rs["lev_mode"] == "skip"
    assert any(w.startswith(f"lev_capped:{key} mode=skip") and f"skipped={n_skip}/{n}" in w and "thr=0.95" in w for w in Rs["warnings"]), Rs["warnings"]
    conc, _ = PB.concurrency_stats({key: os_["recs_exec"]}, Rs["equity_curve"].index)
    assert conc == Rs["max_concurrent"], (conc, Rs["max_concurrent"])
    R0 = _run_offline([sp], lev_cap=None)
    for cap2 in (1e6, None, 0.0, -1.0):
        Rb = _run_offline([sp], lev_cap=cap2)
        assert Rb["lev_capped_lanes"] == [] and Rb["per_lane"][key]["n_skipped"] == 0, cap2
        assert np.array_equal(Rb["equity_curve"].values, R0["equity_curve"].values), cap2
        assert Rb["portfolio"] == R0["portfolio"], cap2
    op = PB.lane_equity_records_ex(sp, cfg, lev_cap=cap, cache_dir=fx.cache, sizing="per_trade")
    assert op["sizing"] == "per_trade" and op["n_skipped"] == n_skip and len(op["recs_exec"]) == n - n_skip
    for j in range(n):
        if mask[j]:
            assert op["recs"][j]["eq"] == 0.0 and op["recs"][j]["skipped"] is True, j
        else:
            assert op["recs"][j]["eq"] == recs[j]["net"] * lev[j], j
            assert op["recs"][j]["lev_i"] == lev[j]
    fp2 = float(sum((r["net"] - g) * lev[j] for j, (r, g) in enumerate(zip(recs, gross)) if not mask[j]))
    _assert_close(op["fund_pnl"], fp2, 1e-15, "fund_pnl per_trade")
    Rp = _run_offline([sp], lev_cap=cap, sizing="per_trade"); pp = Rp["per_lane"][key]
    by_day = {}
    for j, r in enumerate(recs):
        if not mask[j]:
            d = int(r["exit_time"]) // DAY; by_day[d] = by_day.get(d, 0.0) + r["net"] * lev[j]
    _assert_close(pp["total"], sum(by_day.values()), 1e-12, "per_trade total")
    assert pp["sizing"] == "per_trade" and Rp["sizing"] == "per_trade" and pp["total"] != ps["total"]
    on = PB.lane_equity_records_ex(sp, cfg, lev_cap=None, cache_dir=fx.cache, sizing="per_trade")
    assert on["n_skipped"] == 0 and all(on["recs"][j]["eq"] == recs[j]["net"] * lev[j] for j in range(n))
    osc = PB.lane_equity_records_ex(sp, cfg, lev_cap=cap, cache_dir=fx.cache, sizing="per_trade", lev_mode="scale")
    assert osc["n_skipped"] == 0 and all(osc["recs"][j]["eq"] == recs[j]["net"] * min(lev[j], thr) for j in range(n))
    assert any(osc["recs"][j]["eq"] != on["recs"][j]["eq"] for j in range(n))
    om = PB.lane_equity_records_ex(sp, cfg, lev_cap=None, cache_dir=fx.cache, sizing="median")
    assert all(om["recs"][j]["eq"] == o0["recs"][j]["eq"] for j in range(n)) and om["fund_pnl"] == o0["fund_pnl"]
    for bad in ("pertrade", "", None):
        try:
            _run_offline([sp], sizing=bad)
            raise RuntimeError(f"sizing={bad!r} accepted silently")
        except ValueError:
            pass
    ot2 = np.array([0, 1, 2, 3], dtype="int64") * H; atr2 = np.array([np.nan, 1.0, 2.0, 4.0])
    recs2 = [dict(entry_time=2 * H, entry_px=100.0), dict(entry_time=3 * H, entry_px=100.0),
             dict(entry_time=0, entry_px=100.0), dict(entry_time=5 * H, entry_px=100.0), dict(entry_time=1 * H, entry_px=100.0)]
    lv = PB.trade_implied_lev(recs2, ot2, atr2, 2.0, 0.02)
    assert lv[0] == 1.0 and lv[1] == 0.5 and np.isnan(lv[2]) and np.isnan(lv[3]) and np.isnan(lv[4]), lv
    assert list(PB._skip_mask(lv, 1.0)) == [True, False, False, False, False]
    assert list(PB._skip_mask(lv, 1.0 / 0.95 + 1e-9)) == [False] * 5
    assert not PB._skip_mask(lv, None).any() and not PB._skip_mask(lv, 0.0).any() and not PB._skip_mask(lv, -2.0).any()
    assert PB.MARGIN_USE == 0.95
    saved = PB._skip_mask
    PB._skip_mask = lambda lev_tr, lev_cap, margin_use=0.95: (np.isfinite(np.asarray(lev_tr, float)) & (np.asarray(lev_tr, float) < float(lev_cap) * margin_use)) if lev_cap else np.zeros(len(lev_tr), bool)
    try:
        ox = PB.lane_equity_records_ex(sp, cfg, lev_cap=cap, cache_dir=fx.cache)
        try:
            assert ox["n_skipped"] == n_skip, "inj"
            raise RuntimeError("reversed skip mask passed the n_skipped check — rubber stamp")
        except AssertionError:
            pass
    finally:
        PB._skip_mask = saved


def test_04_two_identical_lanes_corr_one_heat_adds():
    fx = _fx()
    R1 = _run_offline([fx.A])
    R = _run_offline([fx.A, fx.A2])
    a, b = fx.A["id"], fx.A2["id"]
    assert R["lane_order"] == [a, b]
    _assert_close(R["corr"].loc[a, b], 1.0, 1e-9, "corr twin")
    _assert_close(R["avg_pairwise_corr"], 1.0, 1e-9, "avg corr twin")
    _assert_close(R["heat"], 0.04, 1e-12, "heat adds")
    _assert_close(R["ret_total"], 2 * R1["ret_total"], 1e-12, "total doubles")
    _assert_close(R["maxdd"], 2 * R1["maxdd"], 1e-12, "maxdd doubles")
    _assert_close(R["sharpe_ann"], R1["sharpe_ann"], 1e-9, "sharpe same")
    assert R["max_concurrent"]["max"] == 2, R["max_concurrent"]
    Rd = _run_offline([fx.A, dict(fx.A)])
    assert Rd["lane_order"] == [a, a + "#2"] and Rd["per_lane"][a + "#2"]["id"] == a
    assert _has(Rd["warnings"], "duplicate_lane_id:")
    saved = PB._corr_matrix
    PB._corr_matrix = lambda port: pd.DataFrame(0.0, index=port.columns, columns=port.columns)
    try:
        Rx = _run_offline([fx.A, fx.A2])
        try:
            _assert_close(Rx["corr"].loc[a, b], 1.0, 1e-9, "inj")
            raise RuntimeError("constant corr passed the corr≈1 check — rubber stamp")
        except AssertionError:
            pass
    finally:
        PB._corr_matrix = saved


def _assert_c4_keys(r):
    for k in PPC.C4_KEYS:
        assert k in r, f"C4 key missing: {k}"
    assert isinstance(r["ok"], bool) and isinstance(r["warnings"], list) and isinstance(r["lev_capped_lanes"], list)
    assert r["error"] is None or isinstance(r["error"], str)
    assert isinstance(r["heat_after"], float)


def test_05_check_before_after_and_warnings():
    fx = _fx()
    champ = fx.write_champion(os.path.join(fx.root, "champ_A.json"), [fx.A])
    cand = dict(fx.A2)
    r = PPC.check(cand, champ, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache)
    _assert_c4_keys(r)
    assert r["ok"] is True and r["error"] is None, r
    assert r["maxdd_before"] > 0
    _assert_close(r["maxdd_after"], 2 * r["maxdd_before"], 1e-12, "maxdd doubles")
    _assert_close(r["sharpe_after"], r["sharpe_before"], 1e-9, "sharpe same")
    _assert_close(r["heat_after"], 0.04, 1e-12, "heat_after")
    _assert_close(r["corr_max_with_existing"], 1.0, 1e-9, "corr_max")
    assert r["lev_capped_lanes"] == [] and r.get("lev_mode") == "skip" and r.get("sizing") == "per_trade"
    assert r.get("candidate_id") == fx.A2["id"] and r.get("n_lanes_before") == 1
    rm = PPC.check(cand, champ, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache, sizing="median")
    assert rm["ok"] and rm.get("sizing") == "median" and rm["maxdd_before"] != r["maxdd_before"], (rm["maxdd_before"], r["maxdd_before"])
    _assert_close(rm["maxdd_after"], 2 * rm["maxdd_before"], 1e-12, "median: maxdd doubles")
    assert r["window_days"] == r["n_days_before"] == r["n_days_after"], (r["window_days"], r["n_days_before"], r["n_days_after"])
    assert r["maxdd_before"] == r["maxdd_before_full"] and r["maxdd_after"] == r["maxdd_after_full"]
    assert r["sharpe_before"] == r["sharpe_before_full"] and r["sharpe_after"] == r["sharpe_after_full"]
    assert r["corr_overlap"][fx.A["id"]]["overlap_days"] == r["window_days"]
    ws = r["warnings"]
    assert _has(ws, PPC.W_MAXDD) and _has(ws, PPC.W_CORR), ws
    assert not _has(ws, PPC.W_HEAT) and not _has(ws, PPC.W_SHARPE) and not _has(ws, PPC.W_WINDOW_EXT) and not _has(ws, PPC.W_WINDOW_SHORT), ws
    r2 = PPC.check(cand, champ, lev_cap=5.0, heat_cap=0.03, cache_dir=fx.cache)
    assert r2["ok"] and _has(r2["warnings"], PPC.W_HEAT), r2["warnings"]
    r3 = PPC.check(cand, champ, lev_cap=1e-6, heat_cap=0.10, cache_dir=fx.cache)
    assert r3["ok"] and r3["lev_capped_lanes"] == [fx.A["id"], fx.A2["id"]], r3
    assert any(w.startswith(PPC.W_CAND_CAPPED) and "mode=skip" in w and "=100%" in w and "thr=" in w for w in r3["warnings"]), r3["warnings"]
    assert _has(r3["warnings"], PPC.W_CAND_ALLSKIP) and _has(r3["warnings"], "champion:all_trades_skipped:"), r3["warnings"]
    assert r3["candidate_trades_exec"] == 0 and r3["candidate_trades"] > 0 and r3["candidate_skip_frac"] == 1.0
    r3s = PPC.check(cand, champ, lev_cap=1e-6, heat_cap=0.10, cache_dir=fx.cache, lev_mode="scale")
    assert r3s["ok"] and r3s["lev_capped_lanes"] == [fx.A["id"], fx.A2["id"]] and r3s.get("lev_mode") == "scale"
    assert any(w.startswith(PPC.W_CAND_CAPPED) and "mode=scale" in w for w in r3s["warnings"]), r3s["warnings"]
    assert r3s["candidate_trades_exec"] == r3s["candidate_trades"]
    r4 = PPC.check(dict(fx.A), champ, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache)
    assert r4["ok"] and r4.get("candidate_id") == fx.A["id"] + "#cand"
    assert _has(r4["warnings"], PPC.W_CAND_ID_DUP), r4["warnings"]
    _assert_close(r4["corr_max_with_existing"], 1.0, 1e-9, "dup corr")
    r5 = PPC.check(dict(fx.Cc), champ, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache)
    assert r5["ok"], r5
    assert r5["corr_max_with_existing"] is not None and r5["corr_max_with_existing"] < 0.5, r5["corr_max_with_existing"]
    assert not _has(r5["warnings"], PPC.W_CORR), r5["warnings"]
    assert r5.get("candidate_trades", 0) > 0 and r5["maxdd_after"] != r5["maxdd_before"]
    assert _has(r5["warnings"], PPC.W_MAXDD) == (r5["maxdd_after"] > 1.5 * r5["maxdd_before"]), r5["warnings"]
    assert r5["sharpe_after"] > r5["sharpe_before"], (r5["sharpe_before"], r5["sharpe_after"])
    assert not _has(r5["warnings"], PPC.W_SHARPE), r5["warnings"]
    champC = fx.write_champion(os.path.join(fx.root, "champ_C.json"), [fx.Cc])
    r5i = PPC.check(dict(fx.A), champC, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache)
    assert r5i["ok"] and r5i["sharpe_after"] < r5i["sharpe_before"], (r5i["sharpe_before"], r5i["sharpe_after"])
    assert any(w.startswith(PPC.W_SHARPE) and f"{r5i['sharpe_after']:.3f}<{r5i['sharpe_before']:.3f}" in w for w in r5i["warnings"]), r5i["warnings"]
    assert _has(r5i["warnings"], PPC.W_MAXDD) == (r5i["maxdd_after"] > 1.5 * r5i["maxdd_before"]), r5i["warnings"]
    champ0 = fx.write_champion(os.path.join(fx.root, "champ_0.json"), [])
    r6 = PPC.check(cand, champ0, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache)
    assert r6["ok"] and r6["maxdd_before"] == 0.0 and r6["corr_max_with_existing"] is None
    assert any(w == PPC.W_CHAMP_EMPTY for w in r6["warnings"]), r6["warnings"]
    assert r6["window_days"] == r6["n_days_after"] and r6["maxdd_after"] == r6["maxdd_after_full"]
    assert not _has(r6["warnings"], PPC.W_SHARPE) and not _has(r6["warnings"], PPC.W_MAXDD)
    champM = fx.write_champion(os.path.join(fx.root, "champ_M.json"), [fx.A, fx.M])
    r7 = PPC.check(cand, champM, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache)
    assert r7["ok"] and _has(r7["warnings"], "champion:cache_missing:"), r7["warnings"]
    _assert_close(r7["heat_after"], 0.06, 1e-12, "heat incl. missing")
    saved = PPC.corr_max_overlap
    PPC.corr_max_overlap = lambda ec, cand_key, existing_keys, windows, min_overlap_days=30: (0.0, {}, [])
    try:
        rx = PPC.check(cand, champ, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache)
        try:
            _assert_close(rx["corr_max_with_existing"], 1.0, 1e-9, "inj")
            raise RuntimeError("constant corr passed check() corr_max check — rubber stamp")
        except AssertionError:
            pass
    finally:
        PPC.corr_max_overlap = saved


def test_05b_corr_on_overlap_window():
    fx = _fx()
    champL = fx.write_champion(os.path.join(fx.root, "champ_L.json"), [fx.L])
    r = PPC.check(dict(fx.LT), champL, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache)
    assert r["ok"], r
    cm = r["corr_max_with_existing"]
    det = r["corr_overlap"][fx.L["id"]]
    assert cm is not None and cm > 0.8 and det["corr"] == cm, (cm, det)
    assert det["overlap_days"] >= PPC.MIN_OVERLAP_DAYS, det
    assert _has(r["warnings"], PPC.W_CORR) and not _has(r["warnings"], PPC.W_CORR_SHORT), r["warnings"]
    after = _run_like_check([fx.L, fx.LT])
    union = float(after["corr"].loc[fx.L["id"], fx.LT["id"]])
    assert union < cm - 0.2, (union, cm)
    old = PPC.corr_max_with_existing(after["corr"], fx.LT["id"], [fx.L["id"]])
    _assert_close(old, union, 1e-12, "old union corr")
    ec = after["equity_curve"]; pl = after["per_lane"]
    lo = max(pl[fx.L["id"]]["data_start_day"], pl[fx.LT["id"]]["data_start_day"])
    hi = min(pl[fx.L["id"]]["data_end_day"], pl[fx.LT["id"]]["data_end_day"])
    sub = ec.loc[lo:hi]
    _assert_close(float(sub[fx.L["id"]].corr(sub[fx.LT["id"]])), cm, 1e-12, "overlap corr hand")
    assert len(sub) == det["overlap_days"]
    assert r["window_days"] == len(ec.loc[max(lo, ec.index.min()):hi]) and not _has(r["warnings"], PPC.W_WINDOW_EXT), r
    rs = PPC.check(dict(fx.LS), champL, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache)
    assert rs["ok"] and rs["corr_max_with_existing"] is None, rs
    assert rs["corr_overlap"][fx.L["id"]]["corr"] is None and rs["corr_overlap"][fx.L["id"]]["overlap_days"] < PPC.MIN_OVERLAP_DAYS
    assert any(w.startswith(f"{PPC.W_CORR_SHORT}:{fx.L['id']}:") for w in rs["warnings"]), rs["warnings"]
    assert _has(rs["warnings"], PPC.W_WINDOW_SHORT + ":") and not _has(rs["warnings"], PPC.W_CORR), rs["warnings"]
    assert 0 < rs["window_days"] < PPC.MIN_WINDOW_DAYS
    assert PPC.corr_max_overlap(None, "a", ["b"], {}) == (None, {}, [])
    assert PPC.corr_max_overlap(ec, "zzz", [fx.L["id"]], {}) == (None, {}, [])
    w = {fx.LT["id"]: (lo, hi)}
    assert PPC.corr_max_overlap(ec, fx.LT["id"], [fx.L["id"]], w) == (None, {}, [])
    ec0 = ec.copy(); ec0[fx.LT["id"]] = 0.0
    w2 = {fx.LT["id"]: (lo, hi), fx.L["id"]: (lo, hi)}
    v, d, ws = PPC.corr_max_overlap(ec0, fx.LT["id"], [fx.L["id"]], w2)
    assert v is None and d[fx.L["id"]]["corr"] is None and ws == [f"{PPC.W_CORR_UNDEF}:{fx.L['id']}"], (v, d, ws)
    saved = PPC.corr_max_overlap
    def _union(ec, cand_key, existing_keys, windows, min_overlap_days=30):
        vals = {k: float(ec[cand_key].corr(ec[k])) for k in existing_keys if k in ec.columns}
        return (max(vals.values()) if vals else None), {k: dict(corr=v, overlap_days=len(ec)) for k, v in vals.items()}, []
    PPC.corr_max_overlap = _union
    try:
        rx = PPC.check(dict(fx.LT), champL, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache)
        try:
            assert rx["corr_max_with_existing"] > 0.8, "inj"
            raise RuntimeError("union-calendar corr passed the overlap check — rubber stamp")
        except AssertionError:
            pass
    finally:
        PPC.corr_max_overlap = saved


def test_05c_common_window_before_after():
    fx = _fx()
    champ = fx.write_champion(os.path.join(fx.root, "champ_A5c.json"), [fx.A])
    r = PPC.check(dict(fx.E), champ, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache)
    assert r["ok"], r
    before = _run_like_check([fx.A])
    after = _run_like_check([fx.A, fx.E])
    ec = after["equity_curve"]; bec = before["equity_curve"]; pe = after["per_lane"][fx.E["id"]]
    assert pe["trades_exec"] > 0 and float(ec.loc[bec.index.min():bec.index.max(), fx.E["id"]].abs().sum()) > 0, "夾具:候選在共同窗內要有交易"
    lo = max(bec.index.min(), pe["data_start_day"]); hi = min(bec.index.max(), pe["data_end_day"])
    assert pe["data_start_day"] < bec.index.min(), "夾具:候選資料窗必須比現役早"
    sub = ec.loc[lo:hi]
    bw = sub[[fx.A["id"]]].sum(axis=1); aw = bw + sub[fx.E["id"]]
    sb, sa = PB.stats(bw), PB.stats(aw)
    assert r["window_start"] == str(sub.index.min().date()) and r["window_end"] == str(sub.index.max().date()) and r["window_days"] == len(sub)
    _assert_close(r["maxdd_before"], sb["maxdd"], 1e-12, "maxdd_before window")
    _assert_close(r["maxdd_after"], sa["maxdd"], 1e-12, "maxdd_after window")
    _assert_close(r["sharpe_before"], sb["sharpe"], 1e-12, "sharpe_before window")
    _assert_close(r["sharpe_after"], sa["sharpe"], 1e-12, "sharpe_after window")
    _assert_close(r["ret_before"], sb["total"], 1e-12, "ret_before window")
    _assert_close(r["ret_after"], sa["total"], 1e-12, "ret_after window")
    _assert_close(r["maxdd_before"], before["maxdd"], 1e-12, "before window == before full")
    _assert_close(r["maxdd_before_full"], before["maxdd"], 1e-12, "maxdd_before_full")
    _assert_close(r["maxdd_after_full"], after["maxdd"], 1e-12, "maxdd_after_full")
    _assert_close(r["sharpe_after_full"], after["sharpe_ann"], 1e-12, "sharpe_after_full")
    assert r["n_days_before"] == before["n_days"] and r["n_days_after"] == after["n_days"] and after["n_days"] > before["n_days"]
    assert any(w == f"{PPC.W_WINDOW_EXT}:{before['n_days']}->{after['n_days']}" for w in r["warnings"]), r["warnings"]
    assert r["candidate_data_start"] == str(pe["data_start_day"].date())
    assert after["maxdd"] > 1.5 * before["maxdd"], (after["maxdd"], before["maxdd"])
    assert r["maxdd_after"] <= 1.5 * r["maxdd_before"], (r["maxdd_after"], r["maxdd_before"])
    assert not _has(r["warnings"], PPC.W_MAXDD) and not _has(r["warnings"], PPC.W_WINDOW_SHORT), r["warnings"]
    t0, t1, t2, t3 = (pd.Timestamp(D0, unit="ms") + pd.Timedelta(days=k) for k in (0, 10, 20, 30))
    assert PPC.common_window(t1, t3, t0, t2) == (t1, t2) and PPC.common_window(None, None, t0, t2) == (t0, t2)
    assert PPC.common_window(t2, t3, t0, t1) is None and PPC.common_window(t1, t3, None, t2) is None
    saved = PPC.common_window
    PPC.common_window = lambda b_lo, b_hi, c_lo, c_hi: (ec.index.min(), ec.index.max())
    try:
        rx = PPC.check(dict(fx.E), champ, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache)
        try:
            assert not _has(rx["warnings"], PPC.W_MAXDD), "inj"
            raise RuntimeError("full-window comparison did not trip W_MAXDD — rubber stamp")
        except AssertionError:
            pass
    finally:
        PPC.common_window = saved


def test_06_check_never_raises():
    fx = _fx()
    champ = fx.write_champion(os.path.join(fx.root, "champ_A6.json"), [fx.A])
    r = PPC.check(dict(fx.M), champ, lev_cap=5.0, heat_cap=0.10, cache_dir=fx.cache)
    _assert_c4_keys(r)
    assert r["ok"] is False and "cache" in (r["error"] or ""), r
    assert r["maxdd_before"] is not None and r["maxdd_after"] is None
    r = PPC.check(dict(fx.A2), os.path.join(fx.root, "nope.json"), cache_dir=fx.cache)
    _assert_c4_keys(r); assert r["ok"] is False and r["error"], r
    bad = os.path.join(fx.root, "bad.json")
    with open(bad, "w", encoding="utf-8") as f:
        f.write("{not json")
    r = PPC.check(dict(fx.A2), bad, cache_dir=fx.cache)
    _assert_c4_keys(r); assert r["ok"] is False and "JSONDecodeError" in r["error"], r
    for cand in (None, "x", [], dict(id="Z", symbol="SYNA", timeframe="1h")):
        r = PPC.check(cand, champ, cache_dir=fx.cache)
        _assert_c4_keys(r); assert r["ok"] is False and r["error"], (cand, r)
    saved = PB.run_portfolio
    def boom(*a, **k):
        raise RuntimeError("boom")
    PB.run_portfolio = boom
    try:
        r = PPC.check(dict(fx.A2), champ, cache_dir=fx.cache)
    finally:
        PB.run_portfolio = saved
    _assert_c4_keys(r); assert r["ok"] is False and "RuntimeError: boom" == r["error"], r
    r = PPC.check(dict(fx.A2, close_only=True), champ, cache_dir=fx.cache)
    assert r["ok"] and _has(r["warnings"], PPC.W_CAND_NOTRADES) and not _has(r["warnings"], PPC.W_CAND_ALLSKIP), r
    assert r["corr_max_with_existing"] is None and _has(r["warnings"], PPC.W_CORR_UNDEF), r
    r = PPC.check(dict(fx.A2), champ, cache_dir=fx.cache, lev_mode="bogus")
    _assert_c4_keys(r); assert r["ok"] is False and "ValueError" in r["error"], r
    r = PPC.check(dict(fx.A2), champ, cache_dir=fx.cache, sizing="bogus")
    _assert_c4_keys(r); assert r["ok"] is False and "ValueError" in r["error"], r
    assert PPC.corr_max_with_existing(None, "a", ["b"]) is None
    cm = pd.DataFrame([[1.0, 0.3, float("nan")], [0.3, 1.0, 0.7], [float("nan"), 0.7, 1.0]], index=list("abc"), columns=list("abc"))
    _assert_close(PPC.corr_max_with_existing(cm, "b", ["a", "c"]), 0.7, 1e-15, "cm")
    assert PPC.corr_max_with_existing(cm, "a", ["c"]) is None
    assert PPC.corr_max_with_existing(cm, "z", ["a"]) is None


def _run_cli(args, cwd):
    fx = _fx()
    return subprocess.run([sys.executable] + args, cwd=cwd, env=fx.env(), capture_output=True, timeout=300)


def test_07_promotion_cli():
    fx = _fx()
    champ = fx.write_champion(os.path.join(fx.root, "champ_cli.json"), [fx.A])
    candp = os.path.join(fx.root, "cand.json")
    with open(candp, "w", encoding="utf-8") as f:
        json.dump(fx.A2, f)
    script = os.path.join(BASE, "promotion_portfolio_check.py")
    r = _run_cli([script, "--candidate", candp, "--champion", champ, "--lev-cap", "5", "--heat-cap", "0.10",
                  "--cache-dir", fx.cache], cwd=fx.root)
    out = r.stdout.decode("utf-8", "replace")
    assert r.returncode == 0, (r.returncode, out, r.stderr.decode("utf-8", "replace"))
    assert "MaxDD" in out and "corr_max_with_existing" in out and "advisory" in out and "共同窗口" in out and "lev_mode=skip" in out and "sizing=per_trade" in out, out
    assert "Traceback" not in out + r.stderr.decode("utf-8", "replace")
    r = _run_cli([script, "--candidate", candp, "--champion", champ, "--cache-dir", fx.cache, "--json"], cwd=fx.root)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    j = json.loads(r.stdout.decode("utf-8", "replace"))
    _assert_c4_keys(j); assert j["ok"] is True and abs(j["corr_max_with_existing"] - 1.0) < 1e-9
    for k in ("window_days", "window_start", "window_end", "corr_overlap", "maxdd_after_full", "candidate_skip_frac", "lev_mode", "sizing"):
        assert k in j, k
    assert j["sizing"] == "per_trade"
    r = _run_cli([script, "--candidate", candp, "--champion", champ, "--cache-dir", fx.cache, "--sizing", "median", "--json"], cwd=fx.root)
    jm = json.loads(r.stdout.decode("utf-8", "replace"))
    assert r.returncode == 0 and jm["sizing"] == "median" and jm["maxdd_before"] != j["maxdd_before"], r.stderr.decode("utf-8", "replace")
    r = _run_cli([script, "--candidate", candp, "--champion", champ, "--cache-dir", fx.cache, "--lev-mode", "scale", "--json"], cwd=fx.root)
    assert r.returncode == 0 and json.loads(r.stdout.decode("utf-8", "replace"))["lev_mode"] == "scale", r.stderr.decode("utf-8", "replace")
    candm = os.path.join(fx.root, "cand_m.json")
    with open(candm, "w", encoding="utf-8") as f:
        json.dump({"portfolio": [fx.M]}, f)
    r = _run_cli([script, "--candidate", candm, "--champion", champ, "--cache-dir", fx.cache], cwd=fx.root)
    txt = r.stdout.decode("utf-8", "replace") + r.stderr.decode("utf-8", "replace")
    assert r.returncode == 2 and "cache" in txt and "Traceback" not in txt, (r.returncode, txt)
    candx = os.path.join(fx.root, "cand_x.json")
    with open(candx, "w", encoding="utf-8") as f:
        json.dump([fx.A, fx.A2], f)
    r = _run_cli([script, "--candidate", candx, "--champion", champ, "--cache-dir", fx.cache], cwd=fx.root)
    txt = r.stdout.decode("utf-8", "replace") + r.stderr.decode("utf-8", "replace")
    assert r.returncode == 2 and "exactly one spec" in txt and "Traceback" not in txt, (r.returncode, txt)


def _head_script_bytes():
    r = subprocess.run(["git", "show", "HEAD:./portfolio_backtest.py"], cwd=BASE, capture_output=True, timeout=60)
    assert r.returncode == 0 and r.stdout, f"git show failed: {r.stderr.decode('utf-8', 'replace')}"
    return r.stdout


def _norm_stdout(b, T):
    s = b.decode("utf-8", "replace").replace("\r\n", "\n")
    i = s.find("====")
    s = s[i:] if i >= 0 else s
    out = []
    for ln in s.split("\n"):
        if ln.startswith("Wrote "):
            ln = "Wrote <PATH>"
        out.append(ln.replace(T, "<T>").replace(T.replace("\\", "/"), "<T>"))
    return "\n".join(out)


class _CliBox:
    def __init__(self, fx):
        self.T = os.path.join(fx.root, "cli")
        os.makedirs(os.path.join(self.T, "research_out"), exist_ok=True)
        if not os.path.isdir(os.path.join(self.T, "data_cache")):
            shutil.copytree(fx.cache, os.path.join(self.T, "data_cache"))
        self.champ_ids = [s["id"] for s in (fx.A, fx.B, fx.Cc, fx.M)]
        fx.write_champion(os.path.join(self.T, "research_out", "stock_portfolio.json"), [fx.A, fx.B, fx.Cc, fx.M])
        self.script = os.path.join(self.T, "portfolio_backtest.py")
        self.jsonp = os.path.join(self.T, "research_out", "portfolio_backtest_latest.json")

    def run(self, src, args, expect_json=True):
        with open(self.script, "wb") as f:
            f.write(src)
        if os.path.exists(self.jsonp):
            os.remove(self.jsonp)
        r = _run_cli([self.script] + args, cwd=self.T)
        assert r.returncode == 0, (args, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace"))
        j = None
        if expect_json:
            with open(self.jsonp, encoding="utf-8", errors="replace") as f:
                j = json.load(f)
        return _norm_stdout(r.stdout, self.T), j


def freeze_golden():
    fx = _fx()
    box = _CliBox(fx)
    head = _head_script_bytes()
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=BASE, capture_output=True, timeout=60).stdout.decode().strip()
    variants = []
    for args in CLI_VARIANTS:
        so, j = box.run(head, args)
        variants.append(dict(args=args, stdout=so, json=j))
    assert len({v["stdout"] for v in variants}) == len(variants), "variants should produce distinct stdout"
    golden = dict(schema=1, generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  source="git show HEAD:./portfolio_backtest.py", head_commit=rev,
                  head_md5=hashlib.md5(head).hexdigest(), fixture_md5=fx.cli_fixture_md5(), champion_ids=box.champ_ids,
                  numpy=np.__version__, pandas=pd.__version__, python=sys.version.split()[0], variants=variants)
    os.makedirs(os.path.dirname(GOLDEN), exist_ok=True)
    tmp = GOLDEN + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(golden, f, ensure_ascii=False, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, GOLDEN)
    print(f"golden 已凍結 → {GOLDEN}(HEAD {rev} md5 {golden['head_md5']}, fixture md5 {golden['fixture_md5']}, {len(variants)} 組)")
    return golden


def test_08_cli_stdout_identical_to_golden():
    fx = _fx()
    box = _CliBox(fx)
    with open(os.path.join(BASE, "portfolio_backtest.py"), "rb") as f:
        new = f.read()
    if os.path.exists(GOLDEN):
        with open(GOLDEN, encoding="utf-8") as f:
            golden = json.load(f)
        assert golden.get("champion_ids") == box.champ_ids, ("golden 夾具 Champion 不同", golden.get("champion_ids"), box.champ_ids)
        assert golden.get("fixture_md5") == fx.cli_fixture_md5(), \
            f"合成夾具漂移(RNG/合成器變了):golden fixture_md5={golden.get('fixture_md5')} 現在={fx.cli_fixture_md5()};非 CLI 輸出問題,請重新凍結"
        base_variants = golden["variants"]
        src_label = f"golden(HEAD {golden.get('head_commit')} md5 {golden.get('head_md5')})"
    else:
        print(f"  WARN  golden 缺({GOLDEN});退路:與 git HEAD 版比對(commit 後即自我比對,不變量不受守)")
        head = _head_script_bytes()
        base_variants = []
        for args in CLI_VARIANTS:
            so, j = box.run(head, args)
            base_variants.append(dict(args=args, stdout=so, json=j))
        src_label = "git HEAD"
    assert [v["args"] for v in base_variants] == CLI_VARIANTS
    outs = []
    for v in base_variants:
        args = v["args"]
        so_new, j_new = box.run(new, args)
        assert so_new == v["stdout"], f"stdout differs from {src_label} for {args}:\n--- BASE ---\n{v['stdout']}\n--- NEW ---\n{so_new}"
        assert "EMA_SYNA_1h" in so_new and "EMA_NOPE_1h" in so_new and "<PATH>" in so_new
        for k, val in v["json"].items():
            assert k in j_new and j_new[k] == val, f"JSON key {k} changed for {args}: {val} -> {j_new.get(k)}"
        for k in ("lev_cap", "lev_mode", "sizing", "lev_capped_lanes", "lane_skip", "max_concurrent", "warnings"):
            assert k in j_new, k
        assert j_new["max_concurrent"]["max"] >= 1 and j_new["lev_cap"] is None and j_new["lev_mode"] is None and j_new["sizing"] == "median"
        outs.append(so_new)
    assert len(set(outs)) == len(outs), "variants should produce distinct stdout (sanity)"
    so_lev, j_lev = box.run(new, ["--lev-cap", "1.0"])
    assert so_lev != outs[0] and "lev-cap" in so_lev and "mode=skip" in so_lev, so_lev
    assert j_lev["lev_cap"] == 1.0 and j_lev["lev_mode"] == "skip" and len(j_lev["lev_capped_lanes"]) >= 1, j_lev
    assert all(0 < j_lev["lane_skip"][k]["n_skipped"] <= j_lev["lane_skip"][k]["trades"] for k in j_lev["lev_capped_lanes"]), j_lev["lane_skip"]
    so_sc, j_sc = box.run(new, ["--lev-cap", "0.01", "--lev-mode", "scale"])
    assert "mode=scale" in so_sc and j_sc["lev_mode"] == "scale" and len(j_sc["lev_capped_lanes"]) == 3, j_sc
    so_pt, j_pt = box.run(new, ["--sizing", "per_trade"])
    assert so_pt != outs[0] and "sizing=per_trade" in so_pt and j_pt["sizing"] == "per_trade", so_pt
    assert [l["total_pct"] for l in j_pt["lanes"]] != [l["total_pct"] for l in base_variants[0]["json"]["lanes"]]
    mutated = new.replace("分散度:lane 間平均相關".encode("utf-8"), "分散度:LANE 間平均相關".encode("utf-8"))
    assert mutated != new
    so_mut, _ = box.run(mutated, [])
    assert so_mut != outs[0] and so_mut != base_variants[0]["stdout"], "mutated script produced identical stdout — comparator is a rubber stamp"


def _run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    p = f = 0
    try:
        for t in tests:
            try:
                t(); print(f"  PASS  {t.__name__}"); p += 1
            except Exception as e:
                print(f"  FAIL  {t.__name__}: {e}"); traceback.print_exc(); f += 1
    finally:
        if FX is not None:
            FX.close()
    print(f"\npromotion_portfolio_check: {p}/{p + f} 通過")
    return f == 0


if __name__ == "__main__":
    if "--freeze-golden" in sys.argv[1:]:
        try:
            freeze_golden()
        finally:
            if FX is not None:
                FX.close()
        sys.exit(0)
    sys.exit(0 if _run() else 1)
