#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os, json, re

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import qr_core
from qr_strategies import STRATEGIES

DEFAULT_CHAMPION = os.path.join(HERE, "research_out", "stock_portfolio.json")
REQUIRED = ["id", "symbol", "timeframe", "strategy", "family",
            "atr_mult", "max_hold_bars", "risk_pct"]
MIN_TRADES_OOS = 20


def synth_df(n=400, seed=7):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.01, n)
    close = 100.0 * np.exp(np.cumsum(ret))
    openp = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(openp, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(openp, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    ot = (np.arange(n) * 900_000 + 1_700_000_000_000).astype(np.int64)
    ct = ot + 899_999
    funding = rng.normal(0, 0.0004, n)
    return pd.DataFrame(dict(open=openp, high=high, low=low, close=close,
                             volume=rng.random(n) * 1000.0,
                             open_time=ot, close_time=ct, funding=funding))


def lint_spec(spec, df):
    hard, warn = [], []
    lid = spec.get("id", spec.get("strategy", "?"))
    for k in REQUIRED:
        if k not in spec:
            hard.append("missing_field:%s" % k)
    if spec.get("strategy") not in STRATEGIES:
        hard.append("unknown_strategy:%s" % spec.get("strategy"))
    ep = None
    try:
        ep = qr_core.exit_params(spec)
    except Exception as e:
        hard.append("exit_params_raise:%s" % type(e).__name__)
    if ep is not None and not qr_core.exit_live_executable(spec):
        hard.append("exit_not_live_executable:%s" % ep.get("exit_mode"))
    if spec.get("strategy") in STRATEGIES:
        try:
            L, S = qr_core.signals_for_spec(spec, df)
            L = np.asarray(L); S = np.asarray(S)
            if L.shape[0] != len(df) or S.shape[0] != len(df):
                hard.append("signal_len_mismatch")
            if L.dtype != bool or S.dtype != bool:
                hard.append("signal_not_bool")
        except Exception as e:
            hard.append("signals_for_spec_raise:%s" % type(e).__name__)
        try:
            d, _a, _t = qr_core.signal_latest(spec, df)
            if d not in (-1, 0, 1):
                hard.append("signal_latest_bad_dir:%r" % (d,))
        except Exception as e:
            hard.append("signal_latest_raise:%s" % type(e).__name__)
    if qr_core.funding_required(spec):
        warn.append("funding_required(live must attach 'funding')")
    try:
        oos = spec.get("oos", None)
        if oos is None:
            warn.append("oos_missing")
        elif not isinstance(oos, dict):
            warn.append("oos_malformed:not_dict")
        elif oos.get("n") is None:
            warn.append("oos_n_missing")
        else:
            oos_n = int(oos["n"])
            if oos_n < MIN_TRADES_OOS:
                warn.append("oos_n_insufficient:%d/%d" % (oos_n, MIN_TRADES_OOS))
            total = float(oos.get("total") or 0)
            if total != total:
                warn.append("oos_nan:total")
            elif total <= 0:
                warn.append("negative_oos_total:%.4f" % total)
            robust = oos.get("robust")
            if robust is None:
                warn.append("robust_missing")
            elif float(robust) != float(robust):
                warn.append("oos_nan:robust")
            elif float(robust) < 0.15:
                warn.append("low_robust:%.3f" % float(robust))
    except Exception as e:
        warn.append("oos_malformed:%s" % type(e).__name__)
    return hard, warn


def lint_champion(path=DEFAULT_CHAMPION):
    doc = json.load(open(path, encoding="utf-8"))
    lanes = doc.get("portfolio", [])
    meta = doc.get("meta", {}) or {}
    rows = []
    funding_req, close_only = [], []
    for s in lanes:
        h, w = lint_spec(s, synth_df())
        lid = s.get("id", "?")
        rows.append((lid, h, w))
        if qr_core.funding_required(s):
            funding_req.append(lid)
        if s.get("close_only"):
            close_only.append(lid)
    meta_warn = []
    prec = str(meta.get("parity_precondition", ""))
    for lid in funding_req:
        sym_ok = lid in prec
        if not sym_ok:
            meta_warn.append("parity_precondition_missing:%s" % lid)
    approach = str(meta.get("approach", ""))
    m = re.search(r"(\d+)\s*lanes", approach)
    if m and int(m.group(1)) != len(lanes):
        meta_warn.append("approach_lane_count_stale:doc=%s actual=%d" % (m.group(1), len(lanes)))
    n_hard = sum(1 for _, h, _ in rows if h)
    n_warn = sum(1 for _, _, w in rows if w) + (1 if meta_warn else 0)
    active = len(lanes) - len(close_only)
    heat = sum(float(s.get("risk_pct", 0)) for s in lanes if not s.get("close_only"))
    return dict(lanes=lanes, rows=rows, meta_warn=meta_warn,
                funding_req=funding_req, close_only=close_only,
                n_hard=n_hard, n_warn=n_warn, active=active, heat=heat)


def _selftest():
    df = synth_df()
    base = dict(id="X", symbol="ZZZUSDT", timeframe="1h", family="mean_reversion",
                atr_mult=2.0, max_hold_bars=48, risk_pct=0.01,
                oos=dict(n=30, total=0.20, robust=0.50))
    cases = []
    good_fixed = dict(base, strategy="rsi2", params={"rsi_buy": 5, "trend_len": 200},
                      exit_mode="fixed", be_trigger=0.0, trail_k=0.0)
    cases.append(("good_fixed_rsi2", good_fixed, False, False))
    good_trail = dict(base, strategy="donchian", family="trend", params={"dc_n": 20},
                      exit_mode="trail", be_trigger=1.0, trail_k=3.0)
    cases.append(("good_trail_donchian", good_trail, False, False))
    good_fund = dict(base, strategy="funding_fade", family="funding",
                     params={"fund_thr": 0.0004}, exit_mode="fixed")
    cases.append(("good_funding_warns", good_fund, False, True))
    veto = dict(good_fixed, id="V", funding_veto_thr=0.0005)
    cases.append(("funding_veto_warns", veto, False, True))
    bad_ma = dict(good_fixed, id="M", exit_mode="ma_revert")
    cases.append(("bad_ma_revert_hard", bad_ma, True, False))
    bad_strat = dict(good_fixed, id="U", strategy="does_not_exist")
    cases.append(("bad_unknown_strategy_hard", bad_strat, True, False))
    bad_missing = {k: v for k, v in good_fixed.items() if k != "atr_mult"}
    bad_missing["id"] = "F"
    cases.append(("bad_missing_field_hard", bad_missing, True, False))
    low_n = dict(good_fixed, id="LN", oos=dict(n=12, total=0.10, robust=0.50))
    cases.append(("dd1_low_oos_n_warns", low_n, False, True))
    neg_tot = dict(good_fixed, id="NT", oos=dict(n=30, total=-0.05, robust=0.40))
    cases.append(("dd1_neg_oos_total_warns", neg_tot, False, True))
    low_rob = dict(good_fixed, id="LR", oos=dict(n=30, total=0.20, robust=0.08))
    cases.append(("dd1_low_robust_warns", low_rob, False, True))
    no_rob = dict(good_fixed, id="NR", oos=dict(n=30, total=0.20))
    cases.append(("dd1_robust_missing_warns", no_rob, False, True))
    bad_oos = dict(good_fixed, id="BO", oos=dict(n="garbage", total=0.20, robust=0.5))
    cases.append(("dd1_malformed_oos_warns_not_crash", bad_oos, False, True))
    inf_oos = dict(good_fixed, id="IN", oos=dict(n=float("inf"), total=0.2, robust=0.5))
    cases.append(("dd1_inf_n_warns_not_crash", inf_oos, False, True))
    huge_oos = dict(good_fixed, id="HU", oos=dict(n=30, total=10**400, robust=0.5))
    cases.append(("dd1_huge_int_warns_not_crash", huge_oos, False, True))
    str_oos = dict(good_fixed, id="SO", oos="garbage")
    cases.append(("dd1_nondict_oos_warns", str_oos, False, True))
    no_n = dict(good_fixed, id="NN", oos=dict(total=0.2, robust=0.5))
    cases.append(("dd1_oos_n_missing_warns", no_n, False, True))
    nan_rob = dict(good_fixed, id="NA", oos=dict(n=30, total=0.2, robust=float("nan")))
    cases.append(("dd1_nan_robust_warns", nan_rob, False, True))
    absent = {k: v for k, v in good_fixed.items() if k != "oos"}
    absent["id"] = "AB"
    cases.append(("dd1_oos_missing_warns", absent, False, True))
    passed = 0
    lines = []
    for name, spec, eh, ew in cases:
        h, w = lint_spec(spec, df)
        ok = (bool(h) == eh) and (bool(w) == ew)
        passed += ok
        lines.append("  [%s] %-28s hard=%d warn=%d" %
                     ("OK" if ok else "XX", name, len(h), len(w)))
    total = len(cases)
    print("champion_lint selftest:", "%d/%d 通過" % (passed, total))
    for ln in lines:
        print(ln)
    return 0 if passed == total else 1


def main():
    argv = sys.argv[1:]
    if "--selftest" in argv:
        return _selftest()
    quiet = "--quiet" in argv
    path = DEFAULT_CHAMPION
    for a in argv:
        if a.endswith(".json"):
            path = a
    try:
        r = lint_champion(path)
    except FileNotFoundError:
        print("champion_lint: Champion 檔不存在:", path)
        return 1
    n_hard, n_warn = r["n_hard"], r["n_warn"]
    if not quiet:
        print("=" * 66)
        print(" champion_parity_lint — 現役 Champion 研究↔實盤 parity 靜態守門(唯讀/離線)")
        print("=" * 66)
        for lid, h, w in r["rows"]:
            tag = "HARD" if h else ("warn" if w else "OK  ")
            extra = (" ".join(h) if h else "; ".join(w)) if (h or w) else ""
            print("  [%s] %-28s %s" % (tag, lid, extra))
        for mw in r["meta_warn"]:
            print("  [warn] meta: %s" % mw)
        print("-" * 66)
        print("  lanes=%d  active_openers=%d  close_only=%d  funding_required=%d  nominal_heat=%.1f%%"
              % (len(r["lanes"]), r["active"], len(r["close_only"]), len(r["funding_req"]), r["heat"] * 100))
    print("  champion_lint: HARD=%d WARN=%d lanes=%d" % (n_hard, n_warn, len(r["lanes"])))
    print("  結論:", "PARITY-CLEAN [OK]" if n_hard == 0 else "HARD PARITY BREAK [X](勿重啟 bot)")
    return 0 if n_hard == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
