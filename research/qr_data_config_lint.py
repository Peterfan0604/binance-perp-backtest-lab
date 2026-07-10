#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os, ast

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = "qr_data.py"

BASELINE = {
    "monitor_btc_beta": True,
    "funding_fallback": 0.0000,
}
_FLOAT_TOL = 1e-12


def _values_equal(cur, base):
    if isinstance(base, bool):
        return isinstance(cur, bool) and cur == base
    if isinstance(base, (int, float)):
        try:
            return abs(float(cur) - float(base)) <= _FLOAT_TOL
        except (TypeError, ValueError):
            return False
    return cur == base


def extract_config(src):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return (False, False, {})
    monitored = set(BASELINE)
    values = {}
    config_found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "CONFIG" for t in node.targets):
            continue
        config_found = True
        v = node.value
        pairs = []
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "dict":
            for kw in v.keywords:
                if kw.arg in monitored:
                    pairs.append((kw.arg, kw.value))
        elif isinstance(v, ast.Dict):
            for k, val in zip(v.keys, v.values):
                if isinstance(k, ast.Constant) and k.value in monitored:
                    pairs.append((k.value, val))
        for key, valnode in pairs:
            try:
                values[key] = ast.literal_eval(valnode)
            except (ValueError, SyntaxError):
                pass
        break
    return (True, config_found, values)


def scan_source(src):
    parse_ok, config_found, values = extract_config(src)
    missing, drift, clean = [], [], []
    if parse_ok and config_found:
        for key, base in BASELINE.items():
            if key not in values:
                missing.append(key)
            elif not _values_equal(values[key], base):
                drift.append((key, values[key], base))
            else:
                clean.append(key)
    return {"parse_ok": parse_ok, "config_found": config_found,
            "values": values, "missing": missing, "drift": drift, "clean": clean}


def decide(parse_ok, config_found, n_missing, n_drift):
    if not parse_ok:
        return ("ERROR-UNPARSEABLE", True)
    if not config_found:
        return ("ERROR-NO-CONFIG", True)
    if n_missing > 0:
        return ("HARD-KEY-MISSING", True)
    if n_drift > 0:
        return ("WARN-DRIFT", False)
    return ("OK-CLEAN", False)


def scan_file(path):
    try:
        src = open(path, encoding="utf-8").read()
    except Exception:
        return {"parse_ok": False, "config_found": False,
                "values": {}, "missing": [], "drift": [], "clean": []}
    return scan_source(src)


def main_scan():
    path = os.path.join(HERE, TARGET)
    obs = scan_file(path)
    verdict, blocking = decide(obs["parse_ok"], obs["config_found"],
                               len(obs["missing"]), len(obs["drift"]))
    print("=" * 66)
    print(" qr_data_config_lint — 監控 CONFIG 漂移守門(離線/唯讀;只偵測不改)")
    print("=" * 66)
    print("  目標:%s   基準(上次使用者背書):%s" %
          (TARGET, {k: v for k, v in BASELINE.items()}))
    for key, base in BASELINE.items():
        cur = obs["values"].get(key, "<缺>")
        if key in obs["missing"]:
            print("  ❌ %-18s 現值=<缺>          基準=%s   HARD-KEY-MISSING" % (key, base))
        elif any(d[0] == key for d in obs["drift"]):
            print("  ⚠ %-18s 現值=%-14s 基準=%s   DRIFT(WARN)" % (key, cur, base))
        else:
            print("  ✅ %-18s 現值=%-14s 基準=%s   OK" % (key, cur, base))
    print("-" * 66)
    if not obs["parse_ok"]:
        print("  ERROR(fail-closed):%s 無法解析" % TARGET)
        print("  結論: FAILED [X]")
        return 1
    if not obs["config_found"]:
        print("  ERROR(fail-closed):%s 找不到 CONFIG 賦值" % TARGET)
        print("  結論: FAILED [X]")
        return 1
    n_hard = len(obs["missing"])
    n_warn = len(obs["drift"])
    print("  HARD=%d WARN=%d(HARD 判紅=監控鍵消失;WARN=漂移告警,不擋 gate,裁決後改基準即消)"
          % (n_hard, n_warn))
    if n_hard > 0:
        print("  ❌ 監控鍵消失:%s" % ", ".join(obs["missing"]))
        print("  結論: FAILED [X](監控鍵消失,守門無法驗證)")
        return 1
    if n_warn > 0:
        print("  ⚠ 漂移(待使用者裁決 A-9;本工具不改值、不決定對錯):")
        for key, cur, base in obs["drift"]:
            print("     %s: 現值 %s ≠ 基準 %s" % (key, cur, base))
    print("  結論: OK [OK](WARN 為告警非閘門紅)")
    return 0


FX_CLEAN = ("CONFIG = dict(monitor_btc_beta=True, funding_fallback=0.0000, other=1)\n")
FX_DRIFT_BOTH = ("CONFIG = dict(monitor_btc_beta=False, funding_fallback=0.0001, other=1)\n")
FX_DRIFT_ONE = ("CONFIG = dict(monitor_btc_beta=False, funding_fallback=0.0000)\n")
FX_MISSING = ("CONFIG = dict(funding_fallback=0.0000)\n")
FX_NO_CONFIG = ("X = dict(monitor_btc_beta=True)\n")
FX_DICT_FORM = ('CONFIG = {"monitor_btc_beta": True, "funding_fallback": 0.0}\n')
FX_DICT_DRIFT = ('CONFIG = {"monitor_btc_beta": False, "funding_fallback": 0.0001}\n')
FX_UNPARSE = ("def (:\n")


def selftest():
    def d_src(src):
        o = scan_source(src)
        return decide(o["parse_ok"], o["config_found"], len(o["missing"]), len(o["drift"]))

    cases = []
    dt = [
        ("parse_fail→ERROR",        decide(False, False, 0, 0), ("ERROR-UNPARSEABLE", True)),
        ("no_config→ERROR",         decide(True,  False, 0, 0), ("ERROR-NO-CONFIG", True)),
        ("key_missing→HARD",        decide(True,  True,  1, 0), ("HARD-KEY-MISSING", True)),
        ("missing+drift→HARD",      decide(True,  True,  1, 1), ("HARD-KEY-MISSING", True)),
        ("drift→WARN",              decide(True,  True,  0, 2), ("WARN-DRIFT", False)),
        ("clean→OK",                decide(True,  True,  0, 0), ("OK-CLEAN", False)),
    ]
    cases += dt
    cases.append(("FI clean→OK",           d_src(FX_CLEAN),      ("OK-CLEAN", False)))
    cases.append(("FI drift_both→WARN",    d_src(FX_DRIFT_BOTH), ("WARN-DRIFT", False)))
    cases.append(("FI drift_one→WARN",     d_src(FX_DRIFT_ONE),  ("WARN-DRIFT", False)))
    cases.append(("FI key_missing→HARD",   d_src(FX_MISSING),    ("HARD-KEY-MISSING", True)))
    cases.append(("FI no_config→ERROR",    d_src(FX_NO_CONFIG),  ("ERROR-NO-CONFIG", True)))
    cases.append(("FI dict_form→OK",       d_src(FX_DICT_FORM),  ("OK-CLEAN", False)))
    cases.append(("FI dict_drift→WARN",    d_src(FX_DICT_DRIFT), ("WARN-DRIFT", False)))
    cases.append(("FI unparse→ERROR",      d_src(FX_UNPARSE),    ("ERROR-UNPARSEABLE", True)))
    o_both = scan_source(FX_DRIFT_BOTH)
    cases.append(("FI drift_both n_drift=2",
                  (len(o_both["drift"]), len(o_both["missing"])), (2, 0)))
    neg_ok = (d_src(FX_DRIFT_BOTH) != ("OK-CLEAN", False))

    npass = 0
    print("qr_data_config_lint --selftest(決策表 %d + 失敗注入 9 + 負控 1)" % len(dt))
    for label, got, exp in cases:
        ok = (got == exp)
        npass += ok
        print("  [%s] %-26s got=%s" % ("PASS" if ok else "FAIL", label, got))
    print("  [%s] %-26s (漂移期望翻乾淨必不等)" % ("PASS" if neg_ok else "FAIL", "neg-control"))
    total = len(cases) + 1
    got_pass = npass + (1 if neg_ok else 0)
    allpass = (npass == len(cases)) and neg_ok
    print("qr_data_config_lint selftest: %d/%d 通過" % (got_pass, total))
    print("  結論:", "OK [OK]" if allpass else "FAILED [X]")
    return 0 if allpass else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    return main_scan()


if __name__ == "__main__":
    sys.exit(main())
