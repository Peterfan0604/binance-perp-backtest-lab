#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os, json

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

REQUIRED_META = ("hypothesis", "expected_regime", "failure_regime")
MIN_LEN = {"hypothesis": 10, "expected_regime": 2, "failure_regime": 2}


def _field_ok(key, val):
    return isinstance(val, str) and len(val.strip()) >= MIN_LEN[key]


def promotion_ready(spec):
    spec = spec or {}
    missing = [k for k in REQUIRED_META if not _field_ok(k, spec.get(k))]
    return (len(missing) == 0, missing)


def gate_check(spec):
    if not isinstance(spec, dict):
        return ("ERROR", False, ["<spec-not-dict>"])
    ready, missing = promotion_ready(spec)
    return ("READY" if ready else "NOT-READY", ready, missing)


def _extract_lanes(obj):
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for k in ("portfolio", "lanes", "specs"):
            if isinstance(obj.get(k), list):
                return obj[k]
    return []


def scan_portfolio(path):
    try:
        obj = json.load(open(path, encoding="utf-8"))
    except Exception as e:
        return {"ok": False, "error": "read/parse: %s" % (str(e)[:160]), "rows": []}
    lanes = _extract_lanes(obj)
    rows = []
    for spec in lanes:
        sid = spec.get("id", spec.get("strategy", "?")) if isinstance(spec, dict) else "<bad>"
        verdict, ready, missing = gate_check(spec)
        rows.append((sid, verdict, missing))
    return {"ok": True, "error": None, "rows": rows}


def main_scan(path):
    print("=" * 66)
    print(" champion_promotion_gate — R-3 機制 C 晉升閘(advisory;不擋、不自動放行)")
    print("=" * 66)
    res = scan_portfolio(path)
    if not res["ok"]:
        print("  ERROR(fail-closed):%s" % res["error"])
        print("  結論: FAILED [X]")
        return 1
    n_ready = sum(1 for _sid, v, _m in res["rows"] if v == "READY")
    n_total = len(res["rows"])
    for sid, verdict, missing in res["rows"]:
        if verdict == "READY":
            print("  [OK  ] %-28s READY(假設 metadata 齊全)" % sid)
        elif verdict == "NOT-READY":
            print("  [warn] %-28s NOT-READY 缺:%s" % (sid, ", ".join(missing)))
        else:
            print("  [err ] %-28s ERROR:%s" % (sid, ", ".join(missing)))
    print("-" * 66)
    print("  候選晉升就緒:%d/%d(advisory;晉升仍由使用者 G1 核准,本閘只列缺項不自動放行/擋)" % (n_ready, n_total))
    print("  結論: OK [OK]")
    return 0


def selftest():
    good = {"strategy": "rsi2", "id": "RSI2_X",
            "hypothesis": "均值回歸:超賣後反彈,低波動時邊際更穩",
            "expected_regime": "range", "failure_regime": "strong-trend"}
    cases = []
    cases.append(("full→READY", gate_check(good), ("READY", True, [])))
    cases.append(("missing hypothesis→NOT-READY",
                  gate_check({k: v for k, v in good.items() if k != "hypothesis"}),
                  ("NOT-READY", False, ["hypothesis"])))
    cases.append(("empty failure_regime→NOT-READY",
                  gate_check(dict(good, failure_regime="   ")),
                  ("NOT-READY", False, ["failure_regime"])))
    cases.append(("short hypothesis→NOT-READY",
                  gate_check(dict(good, hypothesis="太短")),
                  ("NOT-READY", False, ["hypothesis"])))
    cases.append(("all-missing→NOT-READY 三缺",
                  gate_check({"strategy": "x"}),
                  ("NOT-READY", False, list(REQUIRED_META))))
    cases.append(("non-dict→ERROR (fail-closed)",
                  gate_check(None), ("ERROR", False, ["<spec-not-dict>"])))
    cases.append(("promotion_ready good", promotion_ready(good), (True, [])))
    cases.append(("promotion_ready missing regime",
                  promotion_ready({k: v for k, v in good.items() if k != "expected_regime"}),
                  (False, ["expected_regime"])))
    import tempfile
    tf = os.path.join(tempfile.gettempdir(), "cpg_selftest_cands.json")
    with open(tf, "w", encoding="utf-8") as f:
        json.dump({"portfolio": [good, {"strategy": "y", "id": "Y_lane"}]}, f, ensure_ascii=False)
    sp = scan_portfolio(tf)
    cases.append(("scan mixed rows",
                  (sp["ok"], [r[1] for r in sp["rows"]]),
                  (True, ["READY", "NOT-READY"])))
    os.remove(tf)
    cases.append(("scan missing file→fail-closed",
                  scan_portfolio(os.path.join(tempfile.gettempdir(), "cpg_no_such_file.json"))["ok"],
                  False))
    neg_ok = (gate_check(good)[0] != "NOT-READY")

    npass = 0
    print("champion_promotion_gate --selftest(決策表+斷言 %d + 負控 1)" % len(cases))
    for label, got, exp in cases:
        ok = (got == exp)
        npass += ok
        print("  [%s] %-34s got=%s" % ("PASS" if ok else "FAIL", label, got))
    print("  [%s] %-34s (full spec 期望翻 NOT-READY 必不等)" % ("PASS" if neg_ok else "FAIL", "neg-control"))
    total = len(cases) + 1
    allpass = (npass == len(cases)) and neg_ok
    print("champion_promotion_gate selftest: %d/%d 通過" % (npass + (1 if neg_ok else 0), total))
    print("  結論:", "OK [OK]" if allpass else "FAILED [X]")
    return 0 if allpass else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        return main_scan(args[0])
    return selftest()


if __name__ == "__main__":
    sys.exit(main())
