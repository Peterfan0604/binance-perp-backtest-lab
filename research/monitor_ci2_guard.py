#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os, json, glob

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))

TOP_REQUIRED = ["aggregate_heat_pct", "cost_model", "lanes", "alerts"]
LANE_SCALARS = ["fund_pnl_pct", "turnover_per1000", "implied_leverage", "significant"]
LANE_NESTED  = {
    "full":       ["total", "sharpe", "maxdd"],
    "recent90":   ["sharpe", "maxdd"],
    "stored_oos": ["ev", "maxdd"],
}
_MISSING_CAP = 60


def check_ci2(monitor):
    try:
        if not isinstance(monitor, dict):
            return {"ok": False, "missing": ["<root:not-a-dict>"], "n_lanes": 0,
                    "reason": "monitor-not-dict"}
        missing = [k for k in TOP_REQUIRED if k not in monitor]
        lanes = monitor.get("lanes")
        if not isinstance(lanes, list) or len(lanes) == 0:
            missing.append("lanes:empty-or-missing")
            return {"ok": False, "missing": missing, "n_lanes": 0, "reason": "no-lanes"}
        for i, lane in enumerate(lanes):
            if not isinstance(lane, dict):
                missing.append("lanes[%d]:not-a-dict" % i)
                continue
            for k in LANE_SCALARS:
                if k not in lane:
                    missing.append("lanes[%d].%s" % (i, k))
            for parent, subs in LANE_NESTED.items():
                block = lane.get(parent)
                if not isinstance(block, dict):
                    missing.append("lanes[%d].%s" % (i, parent))
                    continue
                for s in subs:
                    if s not in block:
                        missing.append("lanes[%d].%s.%s" % (i, parent, s))
        ok = (len(missing) == 0)
        return {"ok": ok, "missing": missing, "n_lanes": len(lanes),
                "reason": "ok" if ok else "missing-ci2-metrics"}
    except Exception as e:
        return {"ok": False, "missing": ["<exception>"], "n_lanes": 0,
                "reason": "exception:%s" % type(e).__name__}


def load_latest_monitor(research_dir):
    files = glob.glob(os.path.join(research_dir, "lane_monitor_*.json"))
    if not files:
        return None, None
    f = max(files, key=os.path.getmtime)
    try:
        with open(f, encoding="utf-8") as fh:
            return f, json.load(fh)
    except Exception:
        return f, None


def _complete_lane():
    return {
        "id": "X",
        "fund_pnl_pct": 0.0, "turnover_per1000": 0.0,
        "implied_leverage": 0.0, "significant": False,
        "full":       {"total": 0.0, "sharpe": 0.0, "maxdd": 0.0, "ev": 0.0,
                       "n": 1, "sd": 0.0, "tstat": 0.0, "wr": 0.0},
        "recent90":   {"sharpe": 0.0, "maxdd": 0.0, "total": 0.0, "ev": 0.0,
                       "n": 1, "sd": 0.0, "tstat": 0.0, "wr": 0.0},
        "stored_oos": {"ev": 0.0, "maxdd": 0.0, "n": 1, "wr": 0.0,
                       "tstat": 0.0, "robust": 0.0, "total": 0.0},
    }


def _complete_monitor(nlanes=1):
    return {
        "generated_utc": "2026-01-01T00:00:00Z",
        "cost_model": {"taker": 0.0014, "maker": 0.0009, "funding": True, "slippage": 0.0005},
        "aggregate_heat_pct": 1.0,
        "lanes": [_complete_lane() for _ in range(nlanes)],
        "alerts": [],
    }


def _selftest():
    import copy
    checks = []

    def expect(name, cond):
        checks.append((name, bool(cond)))

    r = check_ci2(_complete_monitor(1))
    expect("complete_1lane_ok", r["ok"] and r["missing"] == [] and r["n_lanes"] == 1)
    r = check_ci2(_complete_monitor(3))
    expect("complete_3lane_ok", r["ok"] and r["n_lanes"] == 3)

    expect("none_failclosed", check_ci2(None)["ok"] is False)
    expect("list_failclosed", check_ci2([])["ok"] is False)
    expect("int_failclosed", check_ci2(123)["ok"] is False)
    expect("str_failclosed", check_ci2("x")["ok"] is False)
    expect("none_reason", check_ci2(None)["reason"] == "monitor-not-dict")

    expect("empty_dict_nolanes", check_ci2({})["reason"] == "no-lanes")
    m = _complete_monitor(1); m["lanes"] = []
    expect("empty_lanes_failclosed", check_ci2(m)["ok"] is False and check_ci2(m)["reason"] == "no-lanes")

    for k in TOP_REQUIRED:
        m = _complete_monitor(1); m.pop(k, None)
        r = check_ci2(m)
        if k == "lanes":
            expect("drop_top_%s" % k, r["ok"] is False)
        else:
            expect("drop_top_%s" % k, (r["ok"] is False) and (k in r["missing"]))

    for k in LANE_SCALARS:
        m = _complete_monitor(1); m["lanes"][0].pop(k, None)
        r = check_ci2(m)
        expect("drop_scalar_%s" % k, (r["ok"] is False) and ("lanes[0].%s" % k in r["missing"]))

    for parent in LANE_NESTED:
        m = _complete_monitor(1); m["lanes"][0].pop(parent, None)
        r = check_ci2(m)
        expect("drop_nested_parent_%s" % parent,
               (r["ok"] is False) and ("lanes[0].%s" % parent in r["missing"]))

    m = _complete_monitor(1); m["lanes"][0]["full"].pop("maxdd", None)
    expect("drop_full_maxdd", "lanes[0].full.maxdd" in check_ci2(m)["missing"])
    m = _complete_monitor(1); m["lanes"][0]["recent90"].pop("sharpe", None)
    expect("drop_recent90_sharpe", "lanes[0].recent90.sharpe" in check_ci2(m)["missing"])
    m = _complete_monitor(1); m["lanes"][0]["stored_oos"].pop("ev", None)
    expect("drop_stored_oos_ev", "lanes[0].stored_oos.ev" in check_ci2(m)["missing"])

    m = _complete_monitor(1); m["lanes"][0]["full"] = []
    expect("nested_wrongtype", "lanes[0].full" in check_ci2(m)["missing"])

    m = _complete_monitor(1); m["lanes"][0] = 123
    r = check_ci2(m)
    expect("lane_not_dict", (r["ok"] is False) and ("lanes[0]:not-a-dict" in r["missing"]))

    m = _complete_monitor(2); m["lanes"][1].pop("fund_pnl_pct", None)
    expect("second_lane_index", "lanes[1].fund_pnl_pct" in check_ci2(m)["missing"])

    m = _complete_monitor(1); m["lanes"][0].pop("fund_pnl_pct", None)
    expect("negative_control_not_always_true", check_ci2(m)["ok"] is False)

    npass = sum(1 for _, ok in checks if ok)
    ntot = len(checks)
    print("=" * 60)
    print(" monitor_ci2_guard --selftest(CI-2 完整性決策表回歸)")
    print("=" * 60)
    for name, ok in checks:
        if not ok:
            print("  [FAIL] %s" % name)
    print("  selftest: %d/%d 通過" % (npass, ntot))
    return 0 if npass == ntot else 1


def _run_real():
    research_dir = os.path.join(HERE, "research_out")
    f, mon = load_latest_monitor(research_dir)
    print("=" * 60)
    print(" monitor_ci2_guard — 對最新監控輸出做 CI-2 完整性檢查(alert)")
    print("=" * 60)
    if f is None:
        print("  [FAIL-CLOSED] research_out 無 lane_monitor_*.json → 無可驗(讀不到≠綠燈)")
        return 1
    if mon is None:
        print("  [FAIL-CLOSED] 最新監控檔無法解析:%s" % os.path.basename(f))
        return 1
    r = check_ci2(mon)
    print("  檔案     : %s" % os.path.basename(f))
    print("  lanes    : %d" % r["n_lanes"])
    if r["ok"]:
        print("  判決     : OK — CI-2 七族指標齊全,無消失")
        return 0
    print("  判決     : DEGRADED — 缺 %d 項 CI-2 指標:" % len(r["missing"]))
    for m in r["missing"][:_MISSING_CAP]:
        print("             - %s" % m)
    return 1


def main():
    if "--selftest" in sys.argv:
        return _selftest()
    return _run_real()


if __name__ == "__main__":
    sys.exit(main())
