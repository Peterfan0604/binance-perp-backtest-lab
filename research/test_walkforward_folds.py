#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import ast
import contextlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import traceback

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import pandas as pd

import qr_core as C
import qr_data as D
import qr_engine as E
import qr_strategies as S

HERE = os.path.dirname(os.path.abspath(__file__))


def _mk_df(close):
    close = np.asarray(close, float); n = len(close)
    op = np.r_[close[0], close[:-1]]
    hi = np.maximum(op, close) + 0.25; lo = np.minimum(op, close) - 0.25
    ot = np.arange(n) * 3600000; ct = ot + 3599999
    d = dict(open_time=ot, close_time=ct, open=op, high=hi, low=lo, close=close, volume=1.0)
    d["funding"] = np.full(n, np.nan); d["oi"] = np.nan
    return pd.DataFrame(d)


def _rw(n, seed, vol=0.6):
    rng = np.random.default_rng(seed)
    return 100 + np.cumsum(rng.normal(0, vol, n))


def _spec(grid=None):
    return dict(fn=S.STRATEGIES["donchian"]["fn"], family="趨勢",
                grid=grid or dict(dc_n=[10, 20, 30], atr_mult=[1.5, 2.0], rr=[2.0]))


def _base(**kw):
    cfg = dict(D.CONFIG, taker_fee=0.0, slippage=0.0, use_funding=False, train_frac=0.6,
               min_trades_train=3, min_trades_oos=1, optimize_exit=True, conservative_select=True)
    for k in ("wf_mode", "wf_folds", "wf_min_test_bars"):
        cfg.pop(k, None)
    cfg.update(kw)
    return cfg


def _deq(a, b, path="$"):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return f"{path}: keys differ {sorted(set(a) ^ set(b))}"
        for k in a:
            e = _deq(a[k], b[k], f"{path}.{k}")
            if e:
                return e
        return None
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            e = _deq(x, y, f"{path}[{i}]")
            if e:
                return e
        return None
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return None if np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True) else f"{path}: ndarray differ"
    try:
        if a == b:
            return None
    except Exception:
        pass
    try:
        if math.isnan(a) and math.isnan(b):
            return None
    except Exception:
        pass
    return f"{path}: {a!r} != {b!r}"


def _strip(r, drop=("note", "wf")):
    return {k: v for k, v in r.items() if k not in drop}


def test_missing_key_equals_explicit_single():
    df = _mk_df(_rw(2000, 4))
    variants = [
        dict(),
        dict(optimize_exit=False, exit_trail=False, conservative_select=False),
        dict(optimize_exit=False, exit_trail=True),
        dict(min_trades_train=10**9),
    ]
    for kw in variants:
        r0 = E.walkforward(df, "donchian", _spec(), _base(**kw), None)
        r1 = E.walkforward(df, "donchian", _spec(), _base(wf_mode="single", **kw), None)
        assert r0 is not None and r1 is not None
        e = _deq(r0, r1)
        assert e is None, f"missing-key vs single differ ({kw}): {e}"
        assert r0["wf"]["mode"] == "single" and r0["wf"]["folds"] == 1 and r0["wf"]["param_stability"] is None
        assert r0["wf"]["fold_bounds"] == [[int(len(df) * 0.6), len(df)]]
        if kw.get("min_trades_train") == 10**9:
            assert r0["wf"]["folds_valid"] == 0 and r0["validation_status"] == "INVALID"
        else:
            assert r0["wf"]["folds_valid"] == 1 and r0["note"] == "walk-forward OOS"
    assert _deq({"a": [1, 2.0]}, {"a": [1, 2.5]}) is not None
    assert _deq({"a": float("nan")}, {"a": float("nan")}) is None


def _exit_by_mode(cfg, mode):
    for ex in C.exit_candidates(cfg):
        if ex["exit_mode"] == mode:
            return ex
    raise AssertionError(mode)


def test_anchored_bounds_and_concat_oos():
    df = _mk_df(_rw(2000, 7))
    cfg = _base(wf_mode="anchored", wf_folds=4, wf_min_test_bars=100)
    r = E.walkforward(df, "donchian", _spec(), cfg, None)
    assert r is not None and r["validation_status"] == "VALID"
    wf = r["wf"]; b = wf["fold_bounds"]; split = int(len(df) * 0.6)
    assert wf["mode"] == "anchored" and wf["folds"] == 4 and wf["folds_requested"] == 4
    assert len(b) == 4 and b[0][0] == split and b[-1][1] == len(df)
    for k in range(len(b)):
        assert b[k][0] < b[k][1], "empty fold"
        if k:
            assert b[k][0] == b[k - 1][1], "folds must be contiguous & non-overlapping"
    assert wf["folds_valid"] == 4, wf
    assert len(wf["fold_params"]) == 4 and not any(fp.get("skipped") for fp in wf["fold_params"])
    assert r["oos"]["n"] == sum(fp["oos_n"] for fp in wf["fold_params"])
    assert r["note"] == "walk-forward OOS (anchored 4/4 folds)"
    atr_full = D.atr(df, 14).values
    rets = []
    for (a, z), fp in zip(b, wf["fold_params"]):
        te = df.iloc[a:z].reset_index(drop=True)
        m, rk = E.evaluate(te, _spec()["fn"], fp["params"], atr_full[a:z], cfg, None,
                           _exit_by_mode(cfg, fp["exit_mode"]), return_rets=True)
        assert m["n"] == fp["oos_n"] and m["total"] == fp["oos_total"]
        rets.extend(list(rk))
    mm = E.metrics(rets, cfg.get("lcb_z", 1.0))
    for k in ("n", "ev", "total", "tstat", "wr", "maxdd", "sharpe", "sd", "ev_lcb"):
        assert _deq(mm[k], r["oos"][k]) is None, (k, mm[k], r["oos"][k])
    assert "ci_excludes_zero" in r["oos"] and isinstance(r["oos_ci_excludes_zero"], bool)
    last = wf["fold_params"][-1]
    assert r["params"] == last["params"] and r["exit"]["exit_mode"] == last["exit_mode"]
    a_last = b[-1][0]
    tr = df.iloc[:a_last].reset_index(drop=True)
    mt = E.evaluate(tr, _spec()["fn"], r["params"], atr_full[:a_last], cfg, None, r["exit"])
    assert _deq(mt, r["train"]) is None
    assert r["n_trials"] == 6 * 3


def test_fold_bounds_pure_and_resolve():
    for split, n, folds in [(1200, 2000, 4), (0, 10, 3), (7, 8, 1), (100, 1001, 7)]:
        b = E._wf_fold_bounds(split, n, folds)
        assert len(b) == folds and b[0][0] == split and b[-1][1] == n
        assert all(b[k][1] == b[k + 1][0] for k in range(folds - 1))
        lens = [z - a for a, z in b]
        assert max(lens) - min(lens) <= 1 and sum(lens) == n - split
    assert E._wf_resolve_folds(dict(wf_folds=4, wf_min_test_bars=300), 800) == (4, 2)
    assert E._wf_resolve_folds(dict(wf_folds=4, wf_min_test_bars=300), 1200) == (4, 4)
    assert E._wf_resolve_folds(dict(wf_folds=4, wf_min_test_bars=300), 299) == (4, 1)
    assert E._wf_resolve_folds(dict(wf_folds=0, wf_min_test_bars=300), 5000) == (1, 1)
    assert E._wf_resolve_folds(dict(), 1200) == (4, 4)


class _Recorder:
    def __init__(self, real):
        self.real, self.calls = real, []

    def __call__(self, df, fn, params, atr_arr, cfg, fund_lookup, exitp=None, return_rets=False):
        ot = df["open_time"].values
        self.calls.append(dict(n=len(df), first=(int(ot[0]) if len(ot) else None),
                               last=(int(ot[-1]) if len(ot) else None), oos=bool(return_rets),
                               atr_n=len(atr_arr)))
        return self.real(df, fn, params, atr_arr, cfg, fund_lookup, exitp, return_rets)


def _check_no_leak(calls, df, bounds):
    ot = df["open_time"].values
    k = 0
    n_oos = 0
    for c in calls:
        if c["oos"]:
            assert k < len(bounds), "more OOS evaluations than folds"
            a, z = bounds[k]
            assert c["n"] == z - a, f"fold {k}: test len {c['n']} != {z - a}"
            assert c["first"] == int(ot[a]) and c["last"] == int(ot[z - 1]), f"fold {k}: test window misaligned"
            assert c["atr_n"] == z - a
            k += 1; n_oos += 1
        else:
            if k < len(bounds):
                a, tag = bounds[k][0], f"fold {k} train"
            else:
                a, tag = bounds[0][0], "post-fold robust"
            assert c["n"] == a, f"{tag}: window len {c['n']} != {a} (leak)"
            assert c["first"] == int(ot[0]) and c["last"] == int(ot[a - 1]), f"{tag}: window not anchored at 0 / leaks past {a}"
            assert c["atr_n"] == a
    assert n_oos == len(bounds), f"expected {len(bounds)} OOS evaluations, saw {n_oos}"


def _leaky_walkforward(df, spec, cfg, bounds, mode):
    fn = spec["fn"]; atr_full = D.atr(df, 14).values
    combos = [dict(zip(spec["grid"].keys(), v)) for v in __import__("itertools").product(*spec["grid"].values())]
    ex = C.exit_candidates(cfg)[0]
    for a, z in bounds:
        tr = df if mode == "full" else df.iloc[:z].reset_index(drop=True)
        atr_tr = atr_full if mode == "full" else atr_full[:z]
        for p in combos[:2]:
            E.evaluate(tr, fn, p, atr_tr, cfg, None, ex)
        E.evaluate(df.iloc[a:z].reset_index(drop=True), fn, combos[0], atr_full[a:z], cfg, None, ex, return_rets=True)


def test_no_leak_recorder_and_failure_injection():
    df = _mk_df(_rw(2000, 11))
    cfg = _base(wf_mode="anchored", wf_folds=4, wf_min_test_bars=100)
    real = E.evaluate
    rec = _Recorder(real)
    E.evaluate = rec
    try:
        r = E.walkforward(df, "donchian", _spec(), cfg, None)
    finally:
        E.evaluate = real
    assert r is not None and r["wf"]["folds_valid"] == 4 == r["wf"]["folds"]
    bounds = r["wf"]["fold_bounds"]
    n_train_calls = sum(1 for c in rec.calls if not c["oos"])
    assert n_train_calls >= 4 * 18 + 6, "recorder saw too few train evaluations (monkeypatch not effective?)"
    _check_no_leak(rec.calls, df, bounds)
    for mode in ("full", "own_test"):
        rec2 = _Recorder(real)
        E.evaluate = rec2
        try:
            _leaky_walkforward(df, _spec(), cfg, bounds, mode)
        finally:
            E.evaluate = real
        try:
            _check_no_leak(rec2.calls, df, bounds)
            raise RuntimeError(f"leaky fake ({mode}) passed the no-leak check — test is a rubber stamp")
        except AssertionError:
            pass
    tampered = [dict(c) for c in rec.calls]
    i = next(i for i, c in enumerate(tampered) if not c["oos"])
    tampered[i]["n"] += 1
    try:
        _check_no_leak(tampered, df, bounds)
        raise RuntimeError("1-bar train overrun passed the no-leak check")
    except AssertionError:
        pass
    ot = df["open_time"].values
    a_last = bounds[-1][0]
    assert a_last > bounds[0][0]
    leaky_robust = rec.calls + [dict(n=a_last, first=int(ot[0]), last=int(ot[a_last - 1]), oos=False, atr_n=a_last)]
    try:
        _check_no_leak(leaky_robust, df, bounds)
        raise RuntimeError("robust on last-fold train window (contains earlier folds' OOS) passed the no-leak check")
    except AssertionError:
        pass
    post = rec.calls[max(i for i, c in enumerate(rec.calls) if c["oos"]) + 1:]
    assert len(post) == 6 and all(c["n"] == bounds[0][0] for c in post), (len(post), {c["n"] for c in post})


def test_all_folds_insufficient_falls_back_to_full_sample_fit():
    df = _mk_df(_rw(2000, 4))
    cfg = _base(wf_mode="anchored", wf_folds=4, wf_min_test_bars=100, min_trades_train=10**9)
    r = E.walkforward(df, "donchian", _spec(), cfg, None)
    assert r is not None
    assert r["validation_status"] == "INVALID" and "FULL_SAMPLE_FIT" in r["rejection_reasons"]
    assert E.rankable(r) is False
    assert r["note"] == "樣本不足(全段擬合,慎)"
    wf = r["wf"]
    assert wf["mode"] == "anchored" and wf["folds"] == 4 and wf["folds_valid"] == 0
    assert all(fp.get("skipped") for fp in wf["fold_params"]) and wf["param_stability"] is None
    assert r["pick_plateau"] is None
    rs = E.walkforward(df, "donchian", _spec(), _base(min_trades_train=10**9), None)
    assert _deq(_strip(r), _strip(rs)) is None


def test_short_test_region_degrades_to_single_and_folds1_property():
    df = _mk_df(_rw(600, 5))
    ra = E.walkforward(df, "donchian", _spec(), _base(wf_mode="anchored"), None)
    rs = E.walkforward(df, "donchian", _spec(), _base(), None)
    assert ra["wf"]["folds"] == 1 and ra["wf"]["folds_requested"] == 4 and ra["wf"]["mode"] == "anchored"
    assert ra["note"] == "walk-forward OOS (anchored 1/1 folds)"
    e = _deq(_strip(ra), _strip(rs))
    assert e is None, f"anchored(1 fold) != single: {e}"
    assert ra["wf"]["fold_bounds"] == rs["wf"]["fold_bounds"] and ra["wf"]["param_stability"] == 1.0
    df2 = _mk_df(_rw(2000, 7))
    ra1 = E.walkforward(df2, "donchian", _spec(), _base(wf_mode="anchored", wf_folds=1), None)
    rs2 = E.walkforward(df2, "donchian", _spec(), _base(), None)
    assert _deq(_strip(ra1), _strip(rs2)) is None
    ra4 = E.walkforward(df2, "donchian", _spec(), _base(wf_mode="anchored", wf_folds=4, wf_min_test_bars=100), None)
    assert ra4["wf"]["folds"] == 4
    assert _deq(ra4["oos"], rs2["oos"]) is not None, "4-fold anchored oos identical to single — equality test would be vacuous"


def test_param_stability_and_assign_ranks():
    df = _mk_df(_rw(2000, 7))
    r = E.walkforward(df, "donchian", _spec(), _base(wf_mode="anchored", wf_folds=4, wf_min_test_bars=100), None)
    ps = r["wf"]["param_stability"]
    assert ps is not None and 0.0 <= ps <= 1.0
    valid = [fp for fp in r["wf"]["fold_params"] if not fp.get("skipped")]
    same = sum(1 for fp in valid if fp["params"] == r["params"] and fp["exit_mode"] == r["exit"]["exit_mode"])
    assert abs(ps - same / len(valid)) < 1e-12 and ps >= 1.0 / len(valid)
    rows = [
        dict(oos=dict(total=0.9), validation_status="INVALID", rejection_reasons=["FULL_SAMPLE_FIT"]),
        dict(oos=dict(total=0.5), validation_status="VALID", rejection_reasons=[]),
        dict(oos=dict(total=0.2), validation_status="VALID", rejection_reasons=[]),
        dict(oos=dict(total=0.4), validation_status="VALID", rejection_reasons=["MT_FAIL"]),
        dict(oos=dict(total=0.3), validation_status="VALID", rejection_reasons=["INSUFFICIENT_OOS_TRADES"]),
        dict(oos=dict(total=-0.1), validation_status="VALID", rejection_reasons=["NEGATIVE_OOS_TOTAL"]),
    ]
    got = E._assign_ranks(rows)
    assert got == [None, 1, 3, 2, None, None], got
    ranked = sorted(x for x in got if x is not None)
    assert ranked == list(range(1, len(ranked) + 1))
    assert all((g is None) == (not E.rankable(rw)) for g, rw in zip(got, rows))
    assert E._assign_ranks([]) == []
    assert got != list(range(1, len(rows) + 1))
    tie = [dict(oos=dict(total=0.1), rejection_reasons=[]), dict(oos=dict(total=0.1), rejection_reasons=[])]
    assert E._assign_ranks(tie) == [1, 2]


def test_run_live_wiring_ast():
    src = open(os.path.join(HERE, "qr_engine.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_live")
    calls = {n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "_assign_ranks" in calls, "run_live 未呼叫 _assign_ranks(決策函式沒接線=零防護)"
    consts = {n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    for col in ("wf_mode", "wf_folds", "wf_folds_valid", "param_stability", "rank"):
        assert col in consts, f"run_live 的 results.csv 缺欄 {col}"
    enum_rank = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "enumerate" and len(n.args) == 2
                 and isinstance(n.args[0], ast.Name) and n.args[0].id == "all_rows"]
    assert not enum_rank, "run_live 仍用 enumerate(all_rows, 1) 當 rank"


def test_invalid_wf_mode_raises():
    df = _mk_df(_rw(600, 5))
    try:
        E.walkforward(df, "donchian", _spec(), _base(wf_mode="anchord"), None)
        raise RuntimeError("typo wf_mode silently accepted")
    except ValueError:
        pass
    assert D.CONFIG.get("wf_mode") == "anchored", D.CONFIG.get("wf_mode")
    assert D.CONFIG.get("wf_folds") == 4 and D.CONFIG.get("wf_min_test_bars") == 300
    r_cfg = E.walkforward(df, "donchian", _spec(), dict(_base(), **{k: D.CONFIG[k] for k in ("wf_mode", "wf_folds", "wf_min_test_bars")}), None)
    r_old = E.walkforward(df, "donchian", _spec(), _base(), None)
    assert r_cfg["wf"]["mode"] == "anchored" and r_old["wf"]["mode"] == "single"
    r_single = E.walkforward(df, "donchian", _spec(), _base(wf_mode="single"), None)
    assert _deq(r_single, r_old) is None


def test_anchored_robust_and_plateau_on_pre_oos_window():
    import qr_stats
    df = _mk_df(_rw(2000, 7))
    cfg = _base(wf_mode="anchored", wf_folds=4, wf_min_test_bars=100)
    r = E.walkforward(df, "donchian", _spec(), cfg, None)
    assert r["wf"]["folds"] == 4 and r["wf"]["folds_valid"] == 4
    split = int(len(df) * 0.6)
    assert r["wf"]["fold_bounds"][0][0] == split and r["wf"]["fold_bounds"][-1][0] > split
    atr_full = D.atr(df, 14).values
    combos = [dict(zip(_spec()["grid"].keys(), v)) for v in __import__("itertools").product(*_spec()["grid"].values())]
    tr0 = df.iloc[:split].reset_index(drop=True)
    evs, pos, tot = [], 0, 0
    for p in combos:
        m = E.evaluate(tr0, _spec()["fn"], p, atr_full[:split], cfg, None, r["exit"])
        evs.append(m["ev"])
        if m["n"] >= cfg["min_trades_train"]:
            tot += 1; pos += int(m["ev"] > 0)
    assert tot > 0
    assert abs(r["robust"] - pos / tot) < 1e-12, (r["robust"], pos / tot)
    pp = qr_stats.neighborhood_robustness(combos, evs, combos.index(r["params"]))
    assert r["pick_plateau"] is not None and _deq(pp, r["pick_plateau"]) is None, _deq(pp, r["pick_plateau"])
    r1 = E.walkforward(df, "donchian", _spec(), _base(wf_mode="anchored", wf_folds=1), None)
    assert r1["wf"]["fold_bounds"][0][0] == split


def test_jsonable_carries_wf_for_gen_research_lanes():
    import gen_research_lanes as G
    df = _mk_df(_rw(2000, 7))
    ra = E.walkforward(df, "donchian", _spec(), _base(wf_mode="anchored", wf_folds=4, wf_min_test_bars=100), None)
    rs = E.walkforward(df, "donchian", _spec(), _base(), None)
    ri = E.walkforward(df, "donchian", _spec(), _base(wf_mode="anchored", wf_folds=4, wf_min_test_bars=100, min_trades_train=10**9), None)
    for r in (ra, rs, ri):
        r["symbol"], r["interval"] = "SYN", "1h"
    ja, js, ji = (json.loads(json.dumps(E._jsonable(r), ensure_ascii=False)) for r in (ra, rs, ri))
    for j in (ja, js, ji):
        assert isinstance(j["wf"], dict) and set(j["wf"]) >= {"mode", "folds_requested", "folds", "folds_valid",
                                                             "fold_bounds", "fold_params", "param_stability"}
        assert len(j["wf"]["fold_params"]) == len(j["wf"]["fold_bounds"]) == j["wf"]["folds"]
    assert ja["wf"]["mode"] == "anchored" and ja["wf"]["folds"] == 4 == ja["wf"]["folds_valid"]
    assert 0.0 <= ja["wf"]["param_stability"] <= 1.0 and G.param_stability(ja) == ra["wf"]["param_stability"]
    assert ja["wf"]["fold_params"][-1]["params"] == ja["params"]
    assert js["wf"]["mode"] == "single" and js["wf"]["folds"] == 1 and G.param_stability(js) is None
    assert ji["validation_status"] == "INVALID" and ji["oos"] is None and ji["wf"]["folds_valid"] == 0
    assert all(fp["skipped"] for fp in ji["wf"]["fold_params"]) and G.param_stability(ji) is None
    assert set(ja) >= {"symbol", "interval", "strategy", "family", "params", "exit", "robust", "validation_status",
                       "rejection_reasons", "pick_plateau", "note", "train", "oos", "insample_"}
    assert G.param_stability({"oos": {}}) is None and G.param_stability({"wf": "x"}) is None
    r_nowf = dict(ra); r_nowf.pop("wf")
    assert E._jsonable(r_nowf)["wf"] is None


def test_wf_validate_and_run_live_fail_fast():
    assert E._wf_validate({}) == "single" and E._wf_validate(dict(wf_mode="anchored", wf_folds=4, wf_min_test_bars=300)) == "anchored"
    assert E._wf_validate(dict(wf_folds="4")) == "single"
    for bad in (dict(wf_mode="anchord"), dict(wf_mode=None), dict(wf_mode="anchored", wf_folds=None),
                dict(wf_folds="abc"), dict(wf_folds=0), dict(wf_min_test_bars=0), dict(wf_min_test_bars=None),
                dict(wf_folds=True)):
        try:
            E._wf_validate(bad)
            raise RuntimeError(f"_wf_validate accepted {bad}")
        except ValueError:
            pass
    df = _mk_df(_rw(600, 5))
    try:
        E.walkforward(df, "donchian", _spec(), _base(wf_mode="anchored", wf_folds=None), None)
        raise RuntimeError("wf_folds=None silently accepted")
    except ValueError:
        pass
    src = open(os.path.join(HERE, "qr_engine.py"), encoding="utf-8").read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "run_live")
    calls = [(n.lineno, n.func.id) for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]

    def _validate_before_fetch(calls):
        v = [ln for ln, name in calls if name == "_wf_validate"]
        f = [ln for ln, name in calls if name in ("_fetch_serial", "_fetch_parallel")]
        assert v and f, (v, f)
        assert min(v) < min(f), f"run_live 必須在抓資料前呼叫 _wf_validate(validate@{v}, fetch@{f})"
    _validate_before_fetch(calls)
    for fake in ([(10, "_fetch_serial"), (12, "_fetch_parallel"), (30, "_wf_validate")],
                 [(10, "_fetch_serial"), (12, "_fetch_parallel")]):
        try:
            _validate_before_fetch(fake)
            raise RuntimeError(f"validate-after-fetch passed: {fake}")
        except AssertionError:
            pass


def _kl(n, seed, vol=0.6):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, vol, n))
    op = np.r_[close[0], close[:-1]]
    hi = np.maximum(op, close) + 0.25; lo = np.minimum(op, close) - 0.25
    ot = 1_600_000_000_000 + np.arange(n) * 3600000
    return pd.DataFrame(dict(open_time=ot, open=op, high=hi, low=lo, close=close, volume=1.0, close_time=ot + 3599999))


def _assert_rank_column(csv_ranks, json_rows):
    rows = [dict(oos=(r["oos"] or r["insample_"]), rejection_reasons=r.get("rejection_reasons") or []) for r in json_rows]
    exp = E._assign_ranks(rows)
    assert csv_ranks == exp, f"csv rank {csv_ranks} != _assign_ranks {exp}"


def _assert_rank_text_is_int(rank_tokens):
    bad = [t for t in rank_tokens if not (t == "" or t.isdigit())]
    assert not bad, f"rank 欄非整數文字:{bad[:5]}"


def test_run_live_offline_e2e_rank_csv_format_and_wf():
    store = {("AAA", "1h"): (_kl(2000, 7), None, None, None),
             ("BBB", "1h"): (_kl(2000, 11), None, None, None),
             ("CCC", "1h"): (_kl(300, 5), None, None, None)}
    saved = (E._fetch_serial, E.prepare_lane_df, E.STRATEGIES)
    out = tempfile.mkdtemp(prefix="wf_e2e_")
    try:
        E._fetch_serial = lambda cfg, combos: (store, len(store))
        E.prepare_lane_df = lambda kl, ft, fr, oi, s, i, cfg: (D.attach_funding_oi(kl, None, None, None), None,
                                                              dict(skip=False, warn=False, msg=None))
        E.STRATEGIES = {"donchian": S.STRATEGIES["donchian"], "rsi2": S.STRATEGIES["rsi2"]}
        cfg = dict(D.CONFIG, symbols=["AAA", "BBB", "CCC"], intervals=["1h"], out_dir=out, no_pause=True,
                   fetch_workers=1, use_funding=False, taker_fee=0.0, slippage=0.0,
                   min_trades_train=25, min_trades_oos=5, wf_mode="anchored", wf_folds=4, wf_min_test_bars=100)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            E.run_live(cfg)
        log = buf.getvalue()
        assert "wf_mode=anchored wf_folds=4 wf_min_test_bars=100" in log, "run_live 開頭缺 walk-forward 告示"
        assert "wf anchored 4/4折" in log and "wf anchored 1/4折" in log, "每 lane 標頭缺實際折數(2000 根→4 折、300 根→1 折)"
        csv_path = os.path.join(out, "results.csv")
        raw = open(csv_path, encoding="utf-8-sig").read().splitlines()
        header = raw[0].split(",")
        ri = header.index("rank")
        rank_tokens = [ln.split(",")[ri] for ln in raw[1:]]
        assert ri == 0
        _assert_rank_text_is_int(rank_tokens)
        dfc = pd.read_csv(csv_path)
        for c in ("wf_mode", "wf_folds", "wf_folds_valid", "param_stability", "rank"):
            assert c in dfc.columns, c
        js = json.load(open(os.path.join(out, "results.json"), encoding="utf-8"))
        assert len(js) == len(dfc) == 6
        csv_ranks = [None if t == "" else int(t) for t in rank_tokens]
        _assert_rank_column(csv_ranks, js)
        inv = dfc[dfc["validation_status"] == "INVALID"]
        assert len(inv) >= 1 and inv["rank"].isna().all(), "INVALID 列 rank 必空白"
        rk = [x for x in csv_ranks if x is not None]
        assert len(rk) >= 2 and sorted(rk) == list(range(1, len(rk) + 1)), rk
        hard = dfc["rejection_reasons"].fillna("").str.contains("FULL_SAMPLE_FIT|INSUFFICIENT_OOS_TRADES|NEGATIVE_OOS_TOTAL")
        assert dfc.loc[hard, "rank"].isna().all() and dfc.loc[~hard, "rank"].notna().all()
        assert (dfc["wf_mode"] == "anchored").all()
        assert dfc.loc[dfc["symbol"].isin(["AAA", "BBB"]), "wf_folds"].eq(4).all()
        assert dfc.loc[dfc["symbol"] == "CCC", "wf_folds"].eq(1).all()
        assert dfc.loc[dfc["validation_status"] == "INVALID", "wf_folds_valid"].eq(0).all()
        for j, (_, row) in zip(js, dfc.iterrows()):
            assert j["wf"]["mode"] == row["wf_mode"] and j["wf"]["folds"] == row["wf_folds"]                 and j["wf"]["folds_valid"] == row["wf_folds_valid"]
            ps = j["wf"]["param_stability"]
            assert (ps is None and pd.isna(row["param_stability"])) or abs(ps - row["param_stability"]) < 1e-12
        try:
            _assert_rank_column(list(range(1, len(js) + 1)), js)
            raise RuntimeError("enumerate ranks passed _assert_rank_column — rubber stamp")
        except AssertionError:
            pass
        try:
            _assert_rank_text_is_int(["1.0", "", "2"])
            raise RuntimeError("'1.0' passed the int-text check")
        except AssertionError:
            pass
    finally:
        E._fetch_serial, E.prepare_lane_df, E.STRATEGIES = saved
        shutil.rmtree(out, ignore_errors=True)


def _run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    p = f = 0
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}"); p += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}"); traceback.print_exc(); f += 1
    print(f"\nwalkforward_folds: {p}/{p + f} 通過")
    return f == 0


if __name__ == "__main__":
    sys.exit(0 if _run() else 1)
