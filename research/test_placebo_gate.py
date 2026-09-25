#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import copy
import hashlib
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

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import placebo_gate as P
import qr_data
import qr_engine

_QUIET = (lambda *a, **k: None)
_HAS_CHECK = callable(getattr(qr_engine, "_placebo_check", None))


def _feed_engine(obj, strategies=None):
    if not _HAS_CHECK:
        return True, "no engine check"
    cfg = dict(qr_data.CONFIG, symbols=list(obj["universe"]["symbols"]), intervals=list(obj["universe"]["intervals"]))
    return qr_engine._placebo_check(obj, cfg, strategies=(strategies if strategies is not None else obj.get("strategies")))


def test_selftest_cases_all_green():
    cases = P.selftest_cases(workers=1, log=_QUIET)
    assert len(cases) >= 8, f"案例數 {len(cases)} < 8"
    names = {n for n, _, _ in cases}
    assert {"funding_cost_mirrored", "universe_gate_on_real_data"} <= names, names
    for name, ok, detail in cases:
        print(f"        {'ok ' if ok else 'BAD'} {name}: {detail}")
    bad = [(n, d) for n, ok, d in cases if not ok]
    assert not bad, bad


def test_block_permutation_invariants():
    for n, B in ((1, 24), (2, 24), (25, 24), (100, 24), (1000, 96), (77, 1)):
        p = P.block_permutation(n, B, np.random.default_rng(3))
        assert len(p) == n and np.array_equal(np.sort(p), np.arange(n)), (n, B)
        if n:
            assert p[0] == 0
        if n > 1:
            assert (int(p[1]) - 1) % B == 0, (n, B, p[1])
        for t in range(2, n):
            i = int(p[t])
            if (i - 1) % B != 0:
                assert p[t - 1] == i - 1, (n, B, t)
    a = P.block_permutation(500, 24, np.random.default_rng(5)); b = P.block_permutation(500, 24, np.random.default_rng(5))
    assert np.array_equal(a, b), "同 seed 應相同"
    c = P.block_permutation(500, 24, np.random.default_rng(6))
    assert not np.array_equal(a, c), "不同 seed 應不同"
    assert P.task_seed(1, 2, "XAUUSDT", "1h") == P.task_seed(1, 2, "XAUUSDT", "1h")
    assert P.task_seed(1, 2, "XAUUSDT", "1h") != P.task_seed(1, 3, "XAUUSDT", "1h")
    assert P.task_seed(1, 2, "XAUUSDT", "1h") != P.task_seed(1, 2, "XPTUSDT", "1h")
    assert P.task_seed(1, 2, "XAUUSDT", "1h") != P.task_seed(1, 2, "XAUUSDT", "15m")
    orig = P._gen_random_walk(300, seed=2)
    good, gp = P.make_placebo_path(orig, 24, np.random.default_rng(1), return_perm=True)
    P.check_placebo_properties(orig, good, 24, gp)
    bad = gp.copy(); bad[1:] = np.roll(gp[1:], -1)
    try:
        P.check_placebo_properties(orig, good, 24, bad); raise RuntimeError("perm[1] 非區塊起點竟通過")
    except AssertionError:
        pass


def test_cfg_fingerprint_keys_and_missing():
    fp = P.cfg_fingerprint({})
    assert set(fp) == set(P.FINGERPRINT_KEYS) and all(v is None for v in fp.values())
    cfg = P.make_cfg(qr_data.CONFIG, ["XAUUSDT"], ["1h"])
    assert cfg["use_funding"] == qr_data.CONFIG.get("use_funding", True), "make_cfg 應鏡射 CONFIG.use_funding(不再強制 False)"
    assert cfg["symbols"] == ["XAUUSDT"]
    assert P.make_cfg(qr_data.CONFIG, use_funding=False)["use_funding"] is False
    assert P.make_cfg({"max_hold_bars": 48})["use_funding"] is True, "base 無 use_funding 鍵 → True(run_live 預設)"
    fp2 = P.cfg_fingerprint(cfg)
    for k in P.FINGERPRINT_KEYS:
        assert fp2[k] == cfg.get(k), k
    assert "use_funding" not in fp2 and "symbols" not in fp2
    assert json.dumps(fp2)
    theirs = getattr(qr_engine, "PLACEBO_FP_KEYS", None)
    if theirs is not None:
        assert tuple(P.FINGERPRINT_KEYS) == tuple(theirs), f"契約鍵漂移:P={P.FINGERPRINT_KEYS} E={theirs}"
        ok, why = P.fingerprint_keys_match()
        assert ok, why
        saved = P.FINGERPRINT_KEYS
        try:
            P.FINGERPRINT_KEYS = tuple("wf_fold" if k == "wf_folds" else k for k in saved)
            assert P.fingerprint_keys_match()[0] is False
        finally:
            P.FINGERPRINT_KEYS = saved
    if _HAS_CHECK:
        obj = {"schema": 1, "p95_max_t": 1.0, "universe": {"symbols": ["XAUUSDT"], "intervals": ["1h"]},
               "cfg_fingerprint": fp2}
        assert qr_engine._placebo_check(obj, cfg)[0] is True, qr_engine._placebo_check(obj, cfg)


def test_make_cfg_does_not_mutate_config():
    before = dict(qr_data.CONFIG)
    P.make_cfg(qr_data.CONFIG, ["ZZZ"], ["1d"], use_funding=False)
    assert dict(qr_data.CONFIG) == before, "make_cfg 改到 CONFIG 本體"


def test_lane_task_never_raises():
    cfg = P._selftest_cfg()
    kl = P._gen_random_walk(300, seed=3)
    bad = kl.copy(); bad.loc[5, "low"] = -1.0
    rec = P._lane_task((0, "BAD", "1h", bad, None, None, cfg, {"donchian": P.qr_strategies.STRATEGIES["donchian"]}, 24, 1, True))
    assert rec["error"] and rec["rows"] == [], rec

    def boom(df, **kw):
        raise RuntimeError("strategy exploded")
    strats = {"boom": dict(fn=boom, family="趨勢", grid=dict(atr_mult=[2.0], rr=[1.5]))}
    rec2 = P._lane_task((0, "SYN", "1h", kl, None, None, cfg, strats, 24, 1, True))
    assert rec2["error"] is None and len(rec2["rows"]) == 1
    assert rec2["rows"][0]["status"] == "ERROR" and "strategy exploded" in rec2["rows"][0]["err"]
    assert rec2["prepare_fallback"] is False and rec2["fund_cost"] is False
    res = P.run_placebo([dict(symbol="SYN", interval="1h", kl=kl, ft=None, fr=None)], cfg, strats, 1, 1, {"1h": 24},
                        workers=1, log=_QUIET)
    assert res["max_t_per_run"] == [None] and res["errors"], res["errors"]


def _run_cli(args, timeout=900):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    pr = subprocess.run([sys.executable, os.path.join(HERE, "placebo_gate.py")] + args, cwd=HERE, env=env,
                        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return pr.returncode, (pr.stdout or "") + (pr.stderr or "")


def _md5(path):
    if not os.path.exists(path):
        return None
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def test_cli_smoke_tempdir():
    tmp = tempfile.mkdtemp(prefix="placebo_gate_test_")
    try:
        cache = os.path.join(tmp, "cache"); os.makedirs(cache)
        df = P._gen_random_walk(4000, seed=31)
        df.to_csv(os.path.join(cache, "kl_SYNA_1h_100d.csv"), index=False)
        P._gen_random_walk(800, seed=32).to_csv(os.path.join(cache, "kl_SYNB_1h_100d.csv"), index=False)
        ft = np.arange(int(df["open_time"].iloc[0]), int(df["close_time"].iloc[-1]), 8 * 3600 * 1000)
        pd.DataFrame(dict(fundingTime=ft, fundingRate=np.random.default_rng(1).normal(0, 1e-4, len(ft)))) \
            .to_csv(os.path.join(cache, "fund_SYNA_100d.csv"), index=False)
        out = os.path.join(tmp, "out", "placebo_null.json")
        common = ["--symbols", "syna", "--intervals", "1h", "--workers", "1", "--cache-dir", cache,
                  "--strategies", "donchian", "rsi2"]
        rc, log = _run_cli(["--runs", "2", "--seed", "5", "--out", out, "--with-real"] + common)
        assert rc == 0, f"exit {rc}\n{log[-3000:]}"
        assert os.path.exists(out), "未寫出 JSON"
        assert not [f for f in os.listdir(os.path.dirname(out)) if ".tmp" in f], "殘留 .tmp"
        obj = json.load(open(out, encoding="utf-8"))
        assert P.validate_null_json(obj, strict=True) == [], P.validate_null_json(obj, strict=True)
        assert obj["universe"] == {"symbols": ["SYNA"], "intervals": ["1h"]}
        assert obj["n_runs"] == 2 and obj["seed"] == 5 and obj["block_bars"] == {"1h": 24}
        assert obj["use_funding"] == qr_data.CONFIG.get("use_funding", True) and obj["funding_signals"] is True and obj["universe_gate"] is True
        assert obj["prepare_path"] == "engine"
        assert len(obj["max_t_per_run"]) == 2 and obj["strategies"] == ["donchian", "rsi2"]
        assert obj["p95_max_t"] is not None and obj["lane_errors"] == [], (obj["p95_max_t"], obj["lane_errors"][:3])
        assert obj["per_lane"], "per_lane 空 — null 沒有合格列(閘/過濾把所有列吃掉了?)"
        assert "real_check" in obj and obj["real_check"]["max_t"] is not None and obj["real_check"]["rows"]
        assert all(r["placebo_pass"] in (True, False) for r in obj["real_check"]["rows"] if r["eligible"])
        assert obj["lanes"] == ["SYNA|1h"] and obj["lanes_missing"] == [] and obj["not_applicable"] == []
        assert obj["lanes_skipped"] == [] and obj["n_lanes_per_run"] == 1
        assert obj["lane_info"][0]["lane"] == "SYNA|1h" and obj["lane_info"][0]["n_bars"] == 4000
        assert obj["lane_info"][0]["admission_skip"] is False
        assert obj["max_hold_bars_by_interval_used"]["1h"] == P.resolve_max_hold(qr_data.CONFIG, "1h")
        assert obj["cfg_fingerprint"] == P.cfg_fingerprint(qr_data.CONFIG)
        assert obj["comparable_to_run_live"] is False and obj["non_comparable_reasons"]
        assert obj["run_flags"]["out_is_official"] is False and obj["run_flags"]["strategies_subset"] is True
        assert "不可比" in log and "探索路徑" in log
        for k in obj["per_lane"]:
            assert k.startswith("SYNA|1h|") and k.split("|")[2] in ("donchian", "rsi2")
        assert "run   1/2" in log and "run   2/2" in log, "每 run 一行進度未印"
        assert "p95_max_t" in log and "各策略 t95" in log
        if _HAS_CHECK:
            ok, why = _feed_engine(obj)
            assert ok, why
            run_strats = list(obj["strategies"])
            o = copy.deepcopy(obj); o["cfg_fingerprint"]["wf_fold"] = o["cfg_fingerprint"].pop("wf_folds")
            assert _feed_engine(o, strategies=run_strats)[0] is False, "wf_folds 改名竟被 E 接受"
            o = copy.deepcopy(obj); o["strategies"] = ["donchian"]
            assert _feed_engine(o, strategies=run_strats)[0] is False, "strategies 子集竟被 E 接受"
            o = copy.deepcopy(obj); o["max_hold_bars_by_interval_used"]["1h"] = 2
            assert _feed_engine(o, strategies=run_strats)[0] is False, "max_hold 改值竟被 E 接受"
            assert _feed_engine(obj, strategies=list(P.qr_strategies.STRATEGIES))[0] is False
        out2 = os.path.join(tmp, "out", "again.json")
        rc2, _ = _run_cli(["--runs", "2", "--seed", "5", "--out", out2] + common)
        assert rc2 == 0
        obj2 = json.load(open(out2, encoding="utf-8"))
        assert obj2["max_t_per_run"] == obj["max_t_per_run"], (obj2["max_t_per_run"], obj["max_t_per_run"])
        out_nf = os.path.join(tmp, "out", "nofund.json")
        rc_nf, log_nf = _run_cli(["--runs", "2", "--seed", "5", "--out", out_nf, "--no-funding"] + common)
        assert rc_nf == 0, log_nf[-800:]
        obj_nf = json.load(open(out_nf, encoding="utf-8"))
        assert obj_nf["use_funding"] is False and "--no-funding" in log_nf
        assert obj_nf["max_t_per_run"] != obj["max_t_per_run"], "--no-funding 對 null 無影響 → fund_lookup 沒進 walkforward"
        assert any("use_funding" in r for r in obj_nf["non_comparable_reasons"])
        gated_engine = ("min_history_days" in qr_data.CONFIG) and callable(getattr(P.qr_engine, "universe_gate", None))
        out4 = os.path.join(tmp, "out", "gated.json")
        rc4, log4 = _run_cli(["--runs", "1", "--seed", "5", "--out", out4, "--symbols", "SYNB", "--intervals", "1h",
                              "--workers", "1", "--cache-dir", cache, "--strategies", "donchian"])
        assert rc4 == 0 and os.path.exists(out4), log4[-800:]
        obj4 = json.load(open(out4, encoding="utf-8"))
        assert obj4["universe_gate"] is True and obj4["lanes"] == ["SYNB|1h"]
        if gated_engine:
            assert obj4["p95_max_t"] is None and obj4["lane_errors"] and obj4["lane_info"][0]["universe_gate_skip"] is True, \
                "閘 ON 竟放行 33 天的合成資料"
            assert obj4["lanes_skipped"] and obj4["lanes_skipped"][0]["code"] == "UNIVERSE_GATE"
            assert obj4["lane_info"][0]["admission_skip"] is True and obj4["n_lanes_per_run"] == 0
            assert len(obj4["lane_errors"]) == 1, "准入剔除應只記一次(計畫階段),不是每 run 一次"
        out5 = os.path.join(tmp, "out", "ungated.json")
        rc5, log5 = _run_cli(["--runs", "1", "--seed", "5", "--out", out5, "--symbols", "SYNB", "--intervals", "1h",
                              "--workers", "1", "--cache-dir", cache, "--strategies", "donchian", "--no-universe-gate"])
        assert rc5 == 0, log5[-800:]
        obj5 = json.load(open(out5, encoding="utf-8"))
        assert obj5["universe_gate"] is False and obj5["lane_errors"] == [] and obj5["lanes_skipped"] == [] and "--no-universe-gate" in log5
        empty = os.path.join(tmp, "empty"); os.makedirs(empty)
        out3 = os.path.join(tmp, "out", "none.json")
        rc3, log3 = _run_cli(["--runs", "20", "--symbols", "NOPE", "--intervals", "1h", "--cache-dir", empty, "--out", out3])
        assert rc3 == 1 and not os.path.exists(out3), (rc3, log3[-500:])
        rc4, _ = _run_cli(["--runs", "1", "--symbols", "SYNA", "--intervals", "1h", "--cache-dir", cache,
                           "--out", out3, "--strategies", "nonexistent"])
        assert rc4 == 2 and not os.path.exists(out3)
        rc5, _ = _run_cli(["--runs", "0", "--symbols", "SYNA", "--intervals", "1h", "--cache-dir", cache, "--out", out3])
        assert rc5 == 2 and not os.path.exists(out3)
        rc6, _ = _run_cli(["--runs", "1", "--symbols", "SYNA", "--intervals", "7x", "--cache-dir", cache, "--out", out3])
        assert rc6 == 2 and not os.path.exists(out3)
        official = os.path.join(HERE, qr_data.CONFIG.get("out_dir", "research_out"), P.OFFICIAL_BASENAME)
        before = _md5(official)
        rc7, log7 = _run_cli(["--runs", "1", "--symbols", "SYNA", "--intervals", "1h", "--cache-dir", cache,
                              "--strategies", "donchian"])
        assert rc7 == 2, f"探索旗標寫正式路徑竟未被擋 exit={rc7}\n{log7[-800:]}"
        assert "預設擋" in log7 and "--force" in log7 and "run   1/1" not in log7, "應在跑任何 lane 之前就擋"
        assert _md5(official) == before, "正式 placebo_null.json 被改動"
        rc8, log8 = _run_cli(["--runs", "1", "--symbols", "SYNA", "--intervals", "1h", "--cache-dir", cache,
                              "--strategies", "donchian", "--out", official])
        assert rc8 == 2 and _md5(official) == before, log8[-500:]
        assert not [f for f in os.listdir(os.path.dirname(official)) if f.startswith(P.OFFICIAL_BASENAME + ".tmp")] \
            if os.path.isdir(os.path.dirname(official)) else True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_lane_cfg_mirrors_run_live():
    base = dict(P._selftest_cfg()); base.pop("max_hold_bars_by_interval", None); base.pop("all_strategies", None)
    assert P.lane_cfg(base, "XAUUSDT", "1h") is base
    assert P.resolve_max_hold(base, "15m") == base["max_hold_bars"]
    c2 = dict(base, max_hold_bars_by_interval={"15m": 192})
    assert P.lane_cfg(c2, "XAUUSDT", "15m")["max_hold_bars"] == 192 and P.lane_cfg(c2, "XAUUSDT", "1h") is c2
    assert P.lane_cfg(c2, "XAUUSDT", "15m", {"XAUUSDT": 0.001})["slippage"] == 0.001
    assert P.lane_cfg(c2, "XAUUSDT", "15m", {"XAUUSDT": 0.001})["max_hold_bars"] == 192
    eng = getattr(P.qr_engine, "_resolve_max_hold", None)
    if callable(eng):
        for itv in ("15m", "1h", "1d", "4h"):
            assert eng(qr_data.CONFIG, itv) == P.resolve_max_hold(qr_data.CONFIG, itv), itv
    eng_lc = getattr(P.qr_engine, "lane_cfg", None)
    if callable(eng_lc):
        for sym, itv, tab in (("XAUUSDT", "15m", None), ("XPTUSDT", "1h", {"XPTUSDT": 0.0011}), ("CLUSDT", "15m", {"CLUSDT": 0.0009})):
            assert P.lane_cfg(qr_data.CONFIG, sym, itv, tab) == eng_lc(qr_data.CONFIG, sym, itv, tab), (sym, itv)
    kl = P._gen_random_walk(400, seed=4)
    small = dict(dc_n=[20], atr_mult=[2.0], rr=[1.5])
    if callable(getattr(P.qr_strategies, "applicable", None)):
        strats = {"crypto_only": dict(fn=P.qr_strategies.STRATEGIES["donchian"]["fn"], family="趨勢", grid=small, asset_classes=["crypto"]),
                  "any": dict(fn=P.qr_strategies.STRATEGIES["donchian"]["fn"], family="趨勢", grid=small)}
        res = P.run_placebo([dict(symbol="XAUUSDT", interval="1h", kl=kl, ft=None, fr=None)], base, strats, 1, 1, {"1h": 24},
                            workers=1, log=_QUIET)
        assert {r["strategy"] for r in res["rows"]} == {"any"}, {r["strategy"] for r in res["rows"]}
        assert res["not_applicable"] == ["XAUUSDT|1h|crypto_only"]
        res2 = P.run_placebo([dict(symbol="XAUUSDT", interval="1h", kl=kl, ft=None, fr=None)], dict(base, all_strategies=True),
                             strats, 1, 1, {"1h": 24}, workers=1, log=_QUIET)
        assert {r["strategy"] for r in res2["rows"]} == {"any", "crypto_only"} and res2["not_applicable"] == []
    kl2 = P._gen_random_walk(1500, seed=11)
    lanes = [dict(symbol="SYN", interval="1h", kl=kl2, ft=None, fr=None)]
    st = {"donchian": P.qr_strategies.STRATEGIES["donchian"]}
    key = lambda r: [(x["tstat"], x["n"], x["status"]) for x in r["rows"]]
    r_base = P.run_placebo(lanes, base, st, 1, 1, {"1h": 24}, workers=1, placebo=False, log=_QUIET)
    r_mh = P.run_placebo(lanes, dict(base, max_hold_bars_by_interval={"1h": 2}), st, 1, 1, {"1h": 24}, workers=1, placebo=False, log=_QUIET)
    assert not r_base["errors"] and not r_mh["errors"]
    assert key(r_base) != key(r_mh), f"max_hold_bars_by_interval 對結果無影響 → run_placebo 沒用 cfg_sym {key(r_base)}"
    r_slip = P.run_placebo(lanes, base, st, 1, 1, {"1h": 24}, workers=1, placebo=False, slip_table={"SYN": 0.05}, log=_QUIET)
    assert key(r_base) != key(r_slip), "slip_table 對結果無影響 → run_placebo 沒用 cfg_sym"
    r_slip_miss = P.run_placebo(lanes, base, st, 1, 1, {"1h": 24}, workers=1, placebo=False, slip_table={"OTHER": 0.05}, log=_QUIET)
    assert key(r_base) == key(r_slip_miss), "滑點表未命中 symbol 竟改變結果"


def test_row_eligible_and_aggregation_exclude_invalid():
    assert P.row_eligible({"status": "INVALID", "tstat": 9.0, "n": 50}, 20) is False
    assert P.row_eligible({"status": "VALID", "tstat": 9.0, "n": 19}, 20) is False
    assert P.row_eligible({"status": "VALID", "tstat": 9.0, "n": 20}, 20) is True
    assert P.row_eligible({"status": "VALID", "tstat": 9.0, "n": None}, 20) is True
    assert P.row_eligible({"status": "VALID", "tstat": None, "n": 50}, 20) is False
    assert P.row_eligible({"status": "ERROR", "tstat": 9.0, "n": 50}, 0) is False
    recs = {0: [dict(run=0, symbol="A", interval="1h", error=None, qa_warn=False, prepare_fallback=False, rows=[
                 dict(strategy="s1", status="INVALID", tstat=9.0, n=50, err=None),
                 dict(strategy="s2", status="VALID", tstat=1.5, n=50, err=None),
                 dict(strategy="s3", status="VALID", tstat=7.0, n=3, err=None)])],
            1: [dict(run=1, symbol="A", interval="1h", error="QA skip[UNIVERSE_GATE]: x", qa_warn=False, prepare_fallback=True, rows=[])]}
    agg = P.aggregate_runs(recs, 2, 20)
    assert agg["max_t_per_run"] == [1.5, None], agg["max_t_per_run"]
    assert set(agg["per_lane_vals"]) == {"A|1h|s2"} and agg["n_valid_per_run"] == [2, 0] and agg["n_eligible_per_run"] == [1, 0]
    assert len(agg["errors"]) == 1 and "UNIVERSE_GATE" in agg["errors"][0]
    assert any("fallback" in w for w in agg["warnings"])
    saved = P._lane_task
    try:
        def fake_task(args):
            run_idx, symbol, interval = args[0], args[1], args[2]
            return dict(run=run_idx, symbol=symbol, interval=interval, error=None, qa_warn=False, prepare_fallback=False, fund_cost=False,
                        rows=[dict(strategy="donchian", status="INVALID", tstat=42.0, n=100, err=None),
                              dict(strategy="rsi2", status="VALID", tstat=0.5, n=100, err=None)])
        P._lane_task = fake_task
        cfg = P._selftest_cfg()
        lanes = [dict(symbol="SYN", interval="1h", kl=P._gen_random_walk(300, seed=3), ft=None, fr=None)]
        st = {k: P.qr_strategies.STRATEGIES[k] for k in ("donchian", "rsi2")}
        res = P.run_placebo(lanes, cfg, st, 2, 1, {"1h": 24}, workers=1, log=_QUIET)
        assert res["max_t_per_run"] == [0.5, 0.5], res["max_t_per_run"]
        assert "SYN|1h|donchian" not in res["per_lane_vals"] and res["strategy_vals"] == {"rsi2": [0.5, 0.5]}
    finally:
        P._lane_task = saved


def test_funding_cost_flows_into_walkforward():
    cfg = P._selftest_cfg()
    kl = P._gen_random_walk(1500, seed=11)
    ft, fr = P._gen_funding(kl, rate=0.01)
    df, fl, qa = P._prepare(kl, ft, fr, "SYN", "1h", dict(cfg, use_funding=True))
    assert callable(fl) and qa["skip"] is False and qa["fallback"] is False and "funding" in df.columns
    assert fl(int(kl["open_time"].iloc[0]), int(kl["close_time"].iloc[-1])) > 0.5, "fund_lookup 累加不對"
    assert P._prepare(kl, ft, fr, "SYN", "1h", dict(cfg, use_funding=False))[1] is None
    assert P._prepare(kl, None, None, "SYN", "1h", dict(cfg, use_funding=True))[1] is None, "無 fund_* → fund_lookup None(不炸)"
    lanes = [dict(symbol="SYN", interval="1h", kl=kl, ft=ft, fr=fr)]
    st = {"donchian": P.qr_strategies.STRATEGIES["donchian"]}
    key = lambda r: [(x["tstat"], x["n"]) for x in r["rows"]]
    rT = P.run_placebo(lanes, dict(cfg, use_funding=True), st, 1, 1, {"1h": 24}, workers=1, placebo=True, log=_QUIET)
    rF = P.run_placebo(lanes, dict(cfg, use_funding=False), st, 1, 1, {"1h": 24}, workers=1, placebo=True, log=_QUIET)
    assert not rT["errors"] and not rF["errors"]
    assert key(rT) != key(rF), f"placebo 路徑 use_funding 無影響 → fund_lookup 沒進 walkforward {key(rT)}"
    rec = P._lane_task((0, "SYN", "1h", kl, ft, fr, dict(cfg, use_funding=True), st, 24, 1, True))
    assert rec["fund_cost"] is True and rec["error"] is None
    rec0 = P._lane_task((0, "SYN", "1h", kl, ft, fr, dict(cfg, use_funding=False), st, 24, 1, True))
    assert rec0["fund_cost"] is False


def test_universe_gate_decided_on_real_data():
    ug = getattr(P.qr_engine, "universe_gate", None)
    kl = P._gen_volume_ramp(4000, seed=41)
    cfg = dict(P._selftest_cfg(), universe_gate=True, min_history_days=150, min_hourly_usdt_vol=1_500_000, thin_liquidity_usdt=None)
    adm = P.lane_admission(kl, "RAMP", "1h", cfg)
    assert adm["skip"] is False and adm["code"] is None
    if callable(ug):
        assert (adm["universe"] or {}).get("skip") is False
        n_fake_skip = sum(int(ug(P.make_placebo_path(kl, 24, np.random.default_rng(P.task_seed(9, s, "RAMP", "1h"))), "RAMP", "1h", cfg)["skip"])
                          for s in range(5))
        assert n_fake_skip == 5, f"夾具不夠尖:{n_fake_skip}/5"
        rng = np.random.default_rng(P.task_seed(9, 0, "RAMP", "1h"))
        fake = P.make_placebo_path(kl, 24, rng)
        _df, _fl, qa_bad = P._prepare(fake, None, None, "RAMP", "1h", cfg)
        assert qa_bad["skip"] is True and qa_bad["code"] == "UNIVERSE_GATE", "假路徑本該被閘(用來證明修正必要)"
    st = {"dc": dict(fn=P.qr_strategies.STRATEGIES["donchian"]["fn"], family="趨勢", grid=dict(dc_n=[20], atr_mult=[2.0], rr=[1.5]))}
    lanes = [dict(symbol="RAMP", interval="1h", kl=kl, ft=None, fr=None)]
    for seed in (9, 10):
        res = P.run_placebo(lanes, cfg, st, 3, seed, {"1h": 24}, workers=1, log=_QUIET)
        assert res["lanes_skipped"] == [] and res["n_lanes_per_run"] == 1 and len(res["rows"]) == 3, (seed, res["lanes_skipped"], res["errors"][:2])
        assert not any("UNIVERSE_GATE" in e for e in res["errors"]), res["errors"][:3]
        rec = P._lane_task((0, "RAMP", "1h", kl, None, None, cfg, st, 24, seed, True))
        assert rec["error"] is None and rec["rows"], rec
    if callable(ug):
        cfg_b = dict(cfg, min_hourly_usdt_vol=5_000_000)
        res_b = P.run_placebo(lanes, cfg_b, st, 2, 9, {"1h": 24}, workers=1, log=_QUIET)
        assert res_b["n_lanes_per_run"] == 0 and res_b["rows"] == [] and res_b["max_t_per_run"] == [None, None]
        assert [s["code"] for s in res_b["lanes_skipped"]] == ["UNIVERSE_GATE"] and len(res_b["errors"]) == 1
        rec_b = P._lane_task((0, "RAMP", "1h", kl, None, None, cfg_b, st, 24, 9, True))
        assert rec_b["error"] and "UNIVERSE_GATE" in rec_b["error"]
        res_c = P.run_placebo(lanes, dict(cfg_b, universe_gate=False), st, 1, 9, {"1h": 24}, workers=1, log=_QUIET)
        assert res_c["lanes_skipped"] == [] and res_c["rows"]


def test_prepare_fallback_is_visible():
    assert P.prepare_mode()[0] == "engine", P.prepare_mode()
    saved = P.qr_engine.prepare_lane_df

    def drifted(kl, symbol, cfg):
        raise AssertionError("不該被呼叫")
    try:
        P.qr_engine.prepare_lane_df = drifted
        mode, why = P.prepare_mode()
        assert mode == "fallback" and "3" in why, (mode, why)
        cfg = P._selftest_cfg()
        kl = P._gen_random_walk(600, seed=3)
        ft, fr = P._gen_funding(kl, rate=0.001)
        df, fl, qa = P._prepare(kl, ft, fr, "SYN", "1h", cfg)
        assert qa["fallback"] is True and qa["skip"] is False and callable(fl) and "funding" in df.columns
        st = {"dc": dict(fn=P.qr_strategies.STRATEGIES["donchian"]["fn"], family="趨勢", grid=dict(dc_n=[20], atr_mult=[2.0], rr=[1.5]))}
        rec = P._lane_task((0, "SYN", "1h", kl, ft, fr, cfg, st, 24, 1, True))
        assert rec["prepare_fallback"] is True and rec["error"] is None
        res = P.run_placebo([dict(symbol="SYN", interval="1h", kl=kl, ft=ft, fr=fr)], cfg, st, 1, 1, {"1h": 24}, workers=1, log=_QUIET)
        assert any("fallback" in w for w in res["lane_warnings"]), res["lane_warnings"]
        cfg_g = dict(cfg, universe_gate=True, min_history_days=150)
        if callable(getattr(P.qr_engine, "universe_gate", None)):
            assert P._prepare(kl, None, None, "SYN", "1h", cfg_g)[2]["code"] == "UNIVERSE_GATE"
        bad = kl.copy(); bad.loc[5, "low"] = -1.0
        assert P._prepare(bad, None, None, "SYN", "1h", cfg)[2]["code"] == "DATA_DEGRADED"
        def explode(kl, ft, fr, oi, symbol, interval, cfg):
            raise TypeError("internal bug")
        P.qr_engine.prepare_lane_df = explode
        assert P.prepare_mode()[0] == "engine"
        rec2 = P._lane_task((0, "SYN", "1h", kl, None, None, cfg, st, 24, 1, True))
        assert rec2["error"] and "internal bug" in rec2["error"] and rec2["rows"] == [], rec2
    finally:
        P.qr_engine.prepare_lane_df = saved
    assert P.prepare_mode()[0] == "engine"


def test_official_path_guard_pure():
    off = os.path.join(HERE, "research_out", "placebo_null.json")
    assert P.official_path_guard([], off, off, False) == (False, [])
    blocked, lines = P.official_path_guard(["--runs 1 < 10"], off, off, False)
    assert blocked is True and any("預設擋" in s for s in lines)
    blocked, lines = P.official_path_guard(["--runs 1 < 10"], off, off, True)
    assert blocked is False and any("--force" in s and "使用者裁決" in s for s in lines)
    blocked, lines = P.official_path_guard(["--runs 1 < 10"], os.path.join(HERE, "research_out", "x.json"), off, False)
    assert blocked is False and any("探索路徑" in s for s in lines)
    assert P.official_path_guard(["r"], off.upper(), off, False)[0] is True
    base = qr_data.CONFIG
    cfg = P.make_cfg(base, base["symbols"], base["intervals"])
    allS = list(P.qr_strategies.STRATEGIES)
    ok_args = dict(cfg=cfg, base_cfg=base, symbols=base["symbols"], intervals=base["intervals"], strategies=allS, all_strategies=allS,
                   n_runs=20, block_hours=24.0, funding_signals=True, prepare_path="engine", fp_match=True)
    assert P.non_comparable_reasons(**ok_args) == []
    for k, v in (("n_runs", 9), ("strategies", allS[:1]), ("block_hours", 12.0), ("funding_signals", False),
                 ("prepare_path", "fallback"), ("fp_match", False), ("symbols", base["symbols"][:1]), ("intervals", ["1d"])):
        r = P.non_comparable_reasons(**dict(ok_args, **{k: v}))
        assert len(r) == 1, (k, r)
    assert len(P.non_comparable_reasons(**dict(ok_args, cfg=dict(cfg, use_funding=False)))) == 1
    assert len(P.non_comparable_reasons(**dict(ok_args, cfg=dict(cfg, universe_gate=False)))) == 1
    assert len(P.non_comparable_reasons(**dict(ok_args, cfg=dict(cfg, all_strategies=True)))) == 1
    assert P.non_comparable_reasons(**dict(ok_args, n_runs=P.OFFICIAL_MIN_RUNS)) == []


def test_failure_injection_bogus_placebo_is_caught():
    orig = P._gen_random_walk(600, seed=8)

    def bogus_make_placebo_path(df, block_bars, rng, return_perm=False):
        idx = rng.permutation(len(df))
        out = df.iloc[idx].reset_index(drop=True)
        return (out, idx) if return_perm else out
    fake, perm = bogus_make_placebo_path(orig, 24, np.random.default_rng(1), return_perm=True)
    try:
        P.check_placebo_properties(orig, fake, 24, perm)
        raise RuntimeError("bogus 假路徑竟通過 check_placebo_properties — 橡皮章")
    except AssertionError:
        pass
    good, gperm = P.make_placebo_path(orig, 24, np.random.default_rng(2), return_perm=True)
    P.check_placebo_properties(orig, good, 24, gperm)
    tweak = good.copy(); tweak.loc[100, "close"] = tweak.loc[100, "close"] * 1.001
    tweak.loc[100, "high"] = max(tweak.loc[100, "high"], tweak.loc[100, "close"])
    try:
        P.check_placebo_properties(orig, tweak, 24, gperm)
        raise RuntimeError("單根收盤被改竟通過")
    except AssertionError:
        pass
    swapped = gperm.copy(); swapped[5], swapped[6] = gperm[6], gperm[5]
    try:
        P.check_placebo_properties(orig, good, 24, swapped)
        raise RuntimeError("區塊內順序被破壞竟通過")
    except AssertionError:
        pass
    prov = dict(strategies=["donchian"], universe_gate=True, all_strategies=False, max_hold_bars_by_interval_used={"1h": 48},
                comparable_to_run_live=True, non_comparable_reasons=[], run_flags={})
    obj = P.build_null_json(["A"], ["1h"], P._selftest_cfg(), 1, 1, {"1h": 24},
                            dict(max_t_per_run=[1.0], n_valid_per_run=[1], per_lane_vals={"A|1h|donchian": [1.0]},
                                 strategy_vals={}, errors=[], elapsed_sec=0.1), prov)
    assert P.validate_null_json(obj, strict=True) == [], P.validate_null_json(obj, strict=True)
    o = json.loads(json.dumps(obj)); o.pop("p95_max_t")
    assert any("p95_max_t" in s for s in P.validate_null_json(o))
    o = json.loads(json.dumps(obj)); o["schema"] = 2
    assert P.validate_null_json(o)
    o = json.loads(json.dumps(obj)); o["n_runs"] = True
    assert P.validate_null_json(o)
    o = json.loads(json.dumps(obj)); o.pop("strategies")
    assert P.validate_null_json(o) == [] and P.validate_null_json(o, strict=True), "strict 缺 provenance 竟通過"
    o = json.loads(json.dumps(obj)); o["strategies"] = "donchian"
    assert P.validate_null_json(o), "strategies 非 list 竟通過"
    o = json.loads(json.dumps(obj)); o["max_hold_bars_by_interval_used"] = {"15m": 192}
    assert any("缺 1h" in s for s in P.validate_null_json(o)), "max_hold 缺本 universe 週期竟通過"
    o = json.loads(json.dumps(obj)); o["universe_gate"] = "yes"
    assert P.validate_null_json(o)
    o = json.loads(json.dumps(obj)); o["comparable_to_run_live"] = False
    assert any("矛盾" in s for s in P.validate_null_json(o))
    assert P.gate_pass(1.5, 1.5) is False and P.gate_pass(1.5000001, 1.5) is True and P.gate_pass(None, 1.5) is None


def test_contract_reader_simulation():
    cfg = P.make_cfg(qr_data.CONFIG, ["XPTUSDT", "XAUUSDT"], ["15m", "1h"])
    allS = list(P.qr_strategies.STRATEGIES)
    prov = dict(strategies=allS, universe_gate=True, all_strategies=False,
                max_hold_bars_by_interval_used={iv: P.resolve_max_hold(cfg, iv) for iv in cfg["intervals"]},
                comparable_to_run_live=True, non_comparable_reasons=[], run_flags={})
    obj = P.build_null_json(cfg["symbols"], cfg["intervals"], cfg, 2, 1, {"1h": 24, "15m": 96},
                            dict(max_t_per_run=[1.0, 2.0], n_valid_per_run=[1, 1], per_lane_vals={}, strategy_vals={},
                                 errors=[], elapsed_sec=0.1), prov)
    obj = json.loads(json.dumps(obj, default=P._json_default))
    assert P.validate_null_json(obj, strict=True) == []
    run_cfg = dict(qr_data.CONFIG, symbols=["XAUUSDT", "XPTUSDT"], intervals=["1h", "15m"])
    assert set(obj["universe"]["symbols"]) == set(run_cfg["symbols"])
    assert all(obj["cfg_fingerprint"][k] == run_cfg.get(k) for k in P.FINGERPRINT_KEYS)
    assert P.gate_pass(3.0, None) is None
    if not _HAS_CHECK:
        return
    ok, why = qr_engine._placebo_check(obj, run_cfg, strategies=allS)
    assert ok, why
    assert qr_engine._placebo_check(obj, dict(run_cfg, train_frac=0.7), strategies=allS)[0] is False
    assert qr_engine._placebo_check(obj, dict(run_cfg, symbols=["XAUUSDT"]), strategies=allS)[0] is False
    o = copy.deepcopy(obj); o["cfg_fingerprint"]["wf_fold"] = o["cfg_fingerprint"].pop("wf_folds")
    assert qr_engine._placebo_check(o, run_cfg, strategies=allS)[0] is False, "契約鍵改名竟被 E 接受"
    o = copy.deepcopy(obj); o["strategies"] = allS[:2]
    assert qr_engine._placebo_check(o, run_cfg, strategies=allS)[0] is False
    o = copy.deepcopy(obj); o["max_hold_bars_by_interval_used"]["15m"] = 48
    assert qr_engine._placebo_check(o, run_cfg, strategies=allS)[0] is False
    o = copy.deepcopy(obj); o["universe_gate"] = False
    assert qr_engine._placebo_check(o, run_cfg, strategies=allS)[0] is False
    o = copy.deepcopy(obj); o["all_strategies"] = True
    assert qr_engine._placebo_check(o, run_cfg, strategies=allS)[0] is False
    o = copy.deepcopy(obj); o["p95_max_t"] = None
    assert qr_engine._placebo_check(o, run_cfg, strategies=allS)[0] is False


def _run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    p = f = 0
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}"); p += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}"); traceback.print_exc(); f += 1
    print(f"\nplacebo_gate: {p}/{p + f} 通過")
    return f == 0


if __name__ == "__main__":
    sys.exit(0 if _run() else 1)
