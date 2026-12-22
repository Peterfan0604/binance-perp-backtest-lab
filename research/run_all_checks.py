#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os, glob, subprocess, re, time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def _run(args, timeout=1200):
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        p = subprocess.run([PY] + args, cwd=HERE, capture_output=True,
                           encoding="utf-8", errors="replace", env=env,
                           timeout=timeout)
        return p.returncode, p.stdout or "", p.stderr or "", time.time() - t0
    except subprocess.TimeoutExpired:
        return 124, "", "TIMEOUT after %ss" % timeout, time.time() - t0


def _sentinel(out, pat):
    m = re.search(pat, out)
    return m.group(0).strip() if m else ""


def main():
    quiet = "--quiet" in sys.argv
    steps = []

    mods = sorted(glob.glob(os.path.join(HERE, "*.py")))
    rc, out, err, dt = _run(["-m", "py_compile"] + mods)
    steps.append(("Gate1 py_compile", rc == 0, "%d modules" % len(mods), dt))

    rc, out, err, dt = _run(["research.py", "--selftest"])
    steps.append(("Gate2 research --selftest", rc == 0,
                  _sentinel(out, r"(\d+)/(\d+)\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["test_ci1.py"])
    steps.append(("Gate3 test_ci1", rc == 0,
                  _sentinel(out, r"CI-1 結果:\d+/\d+") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["test_dataqa_failclosed.py"])
    steps.append(("Gate4 dataqa_failclosed", rc == 0,
                  _sentinel(out, r"failclosed:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["test_collect_appendsafe.py"])
    steps.append(("Gate5 collect_appendsafe", rc == 0,
                  _sentinel(out, r"appendsafe:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["monitor_freshness.py", "--selftest"])
    steps.append(("Gate6 freshness_selftest", rc == 0,
                  _sentinel(out, r"selftest:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["champion_parity_lint.py"])
    steps.append(("Gate7 champion_lint", rc == 0,
                  _sentinel(out, r"HARD=\d+ WARN=\d+") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["champion_parity_lint.py", "--selftest"])
    steps.append(("Gate8 champion_lint_selftest", rc == 0,
                  _sentinel(out, r"selftest:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["monitor_ci2_guard.py", "--selftest"])
    steps.append(("Gate9 ci2_completeness_selftest", rc == 0,
                  _sentinel(out, r"selftest:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["proxy_backtest.py", "--selftest"])
    steps.append(("Gate10 proxy_selftest", rc == 0,
                  _sentinel(out, r"=>\s*\d+/\d+") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["guard_lint.py"])
    steps.append(("Gate11 console_guard_scan", rc == 0,
                  _sentinel(out, r"HARD=\d+") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["guard_lint.py", "--selftest"])
    steps.append(("Gate12 console_guard_selftest", rc == 0,
                  _sentinel(out, r"selftest:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["atomic_write_lint.py"])
    steps.append(("Gate13 atomic_write_scan", rc == 0,
                  _sentinel(out, r"HARD=\d+ WARN=\d+") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["atomic_write_lint.py", "--selftest"])
    steps.append(("Gate14 atomic_write_selftest", rc == 0,
                  _sentinel(out, r"selftest:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["test_corr_c1.py"])
    steps.append(("Gate15 corr_c1", rc == 0,
                  _sentinel(out, r"corr_c1:\s*\d+/\d+\s*\u901a\u904e") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["qr_data_config_lint.py"])
    steps.append(("Gate16 qr_data_cfg_scan", rc == 0,
                  _sentinel(out, r"HARD=\d+ WARN=\d+") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["qr_data_config_lint.py", "--selftest"])
    steps.append(("Gate17 qr_data_cfg_selftest", rc == 0,
                  _sentinel(out, r"selftest:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["champion_promotion_gate.py", "--selftest"])
    steps.append(("Gate18 promotion_gate_selftest", rc == 0,
                  _sentinel(out, r"selftest:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["test_gapfetch_parity.py"])
    steps.append(("Gate19 gapfetch_parity", rc == 0,
                  _sentinel(out, r"gapfetch_parity:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["test_fetch_parallel.py"])
    steps.append(("Gate20 fetch_parallel", rc == 0,
                  _sentinel(out, r"fetch_parallel:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["test_promotion_rankable.py", "--selftest"])
    steps.append(("Gate21 promotion_rankable", rc == 0,
                  _sentinel(out, r"selftest:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["test_walkforward_folds.py"])
    steps.append(("Gate22 walkforward_folds", rc == 0,
                  _sentinel(out, r"walkforward_folds:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["test_gen_research_lanes.py"])
    steps.append(("Gate23 gen_research_lanes", rc == 0,
                  _sentinel(out, r"selftest:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["test_universe_gate.py"])
    steps.append(("Gate24 universe_gate", rc == 0,
                  _sentinel(out, r"universe_gate:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["test_placebo_gate.py"])
    steps.append(("Gate25 placebo_gate", rc == 0,
                  _sentinel(out, r"placebo_gate:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["test_promotion_portfolio_check.py"])
    steps.append(("Gate26 promotion_portfolio_check", rc == 0,
                  _sentinel(out, r"promotion_portfolio_check:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["universe_screen.py", "--selftest"])
    steps.append(("Gate27 universe_screen", rc == 0,
                  _sentinel(out, r"universe_screen:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["spot_intraday.py", "--selftest"])
    steps.append(("Gate28 spot_intraday", rc == 0,
                  _sentinel(out, r"spot_intraday:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["spot_proxy_research.py", "--selftest"])
    steps.append(("Gate29 spot_proxy_research", rc == 0,
                  _sentinel(out, r"spot_proxy_research:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["qr_strategies_v2.py", "--selftest"])
    steps.append(("Gate30 strategies_v2", rc == 0,
                  _sentinel(out, r"strategies_v2:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["strategy_lab.py", "--selftest"])
    steps.append(("Gate31 strategy_lab", rc == 0,
                  _sentinel(out, r"strategy_lab:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["perp_session_eda.py", "--selftest"])
    steps.append(("Gate32 perp_session_eda", rc == 0,
                  _sentinel(out, r"perp_session_eda:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["crypto_panel.py", "--selftest"])
    steps.append(("Gate33 crypto_panel", rc == 0,
                  _sentinel(out, r"crypto_panel:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["xs_lab.py", "--selftest"])
    steps.append(("Gate34 xs_lab", rc == 0,
                  _sentinel(out, r"xs_lab:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["fundamental_lab.py", "--selftest"])
    steps.append(("Gate35 fundamental_lab", rc == 0,
                  _sentinel(out, r"fundamental_lab:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["xs_posthoc.py", "--selftest"])
    steps.append(("Gate36 xs_posthoc", rc == 0,
                  _sentinel(out, r"xs_posthoc:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["equity_panel.py", "--selftest"])
    steps.append(("Gate37 equity_panel", rc == 0,
                  _sentinel(out, r"equity_panel:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["event_lab.py", "--selftest"])
    steps.append(("Gate38 event_lab", rc == 0,
                  _sentinel(out, r"event_lab:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["hourly_panel.py", "--selftest"])
    steps.append(("Gate39 hourly_panel", rc == 0,
                  _sentinel(out, r"hourly_panel:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["hourly_lab.py", "--selftest"])
    steps.append(("Gate40 hourly_lab", rc == 0,
                  _sentinel(out, r"hourly_lab:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["hypo_lab.py", "--selftest"])
    steps.append(("Gate41 hypo_lab", rc == 0,
                  _sentinel(out, r"hypo_lab:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["grid_lab.py", "--selftest"])
    steps.append(("Gate42 grid_lab", rc == 0,
                  _sentinel(out, r"grid_lab:\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    for gate, mod in (("Gate43", "soxl_lab"), ("Gate44", "soxl_lab2"), ("Gate45", "soxl_lab3"), ("Gate46", "soxl_lab4"), ("Gate47", "soxl_lab5")):
        rc, out, err, dt = _run([mod + ".py", "--selftest"])
        steps.append(("%s %s" % (gate, mod), rc == 0,
                      _sentinel(out, mod + r":\s*\d+/\d+\s*通過") or ("rc=%d" % rc), dt))

    rc, out, err, dt = _run(["verify_integrity.py"])
    steps.append(("Anchor verify_integrity", rc == 0,
                  _sentinel(out, r"(PASS|FAIL)") or ("rc=%d" % rc), dt))

    allok = all(s[1] for s in steps)
    if not quiet:
        print("=" * 66)
        print(" run_all_checks — 排程/重啟前回歸守門(離線/唯讀/不下單)")
        print("=" * 66)
        for name, ok, detail, dt in steps:
            print("  [%s] %-30s %-14s (%.1fs)" %
                  ("PASS" if ok else "FAIL", name, detail, dt))
        print("-" * 66)
    print("  結論:", "ALL GREEN [OK]" if allok else "FAILED [X] (見上,勿視為已驗)")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
