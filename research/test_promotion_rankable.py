#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import ast
import io
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from qr_portfolio import candidate_ok, numeric_gate_ok

BASE = os.path.dirname(os.path.abspath(__file__))
CFG = {"min_trades_oos": 20}
MIN_T = 1.0


def _res(status="VALID", reasons=(), n=28, ev=0.02578, t=2.09, total=0.7219, ci=True):
    return dict(validation_status=status, rejection_reasons=list(reasons),
                oos=dict(n=n, ev=ev, tstat=t, total=total, ci_excludes_zero=ci))


CASES = [
    ("FULL_SAMPLE_FIT + 漂亮數值 → 必須拒",
     _res("INVALID", ["FULL_SAMPLE_FIT", "MT_FAIL"]), False, "INVALID"),
    ("FULL_SAMPLE_FIT(無 MT_FAIL)→ 必須拒",
     _res("INVALID", ["FULL_SAMPLE_FIT"], n=21, ev=0.02819, t=3.73, total=0.592), False, "INVALID"),
    ("INSUFFICIENT_OOS_TRADES → 拒",
     _res("VALID", ["INSUFFICIENT_OOS_TRADES"], n=13), False, "INSUFFICIENT_OOS_TRADES"),
    ("NEGATIVE_OOS_TOTAL → 拒",
     _res("VALID", ["NEGATIVE_OOS_TOTAL"], ev=-0.014, total=-0.184), False, "NEGATIVE_OOS_TOTAL"),
    ("只有軟性 MT_FAIL → 放行(不得誤殺)", _res("VALID", ["MT_FAIL"]), True, "ok"),
    ("乾淨候選(無拒絕碼)→ 放行", _res("VALID", []), True, "ok"),
    ("n 不足 → 拒", _res("VALID", [], n=19), False, "INSUFFICIENT_OOS_TRADES"),
    ("ev≤0 → 拒", _res("VALID", [], ev=0.0), False, "NON_POSITIVE_EV"),
    ("t < MIN_TSTAT → 拒", _res("VALID", [], t=0.9), False, "TSTAT_BELOW_MIN"),
    ("CI 含 0 → 拒", _res("VALID", [], ci=False), False, "CI_INCLUDES_ZERO"),
    ("res 非 dict → fail-closed 拒", "not-a-dict", False, "NOT_A_RESULT"),
    ("res=None → fail-closed 拒", None, False, "NOT_A_RESULT"),
]


def run_decision_table():
    ok_all, n = True, 0
    print("── A. candidate_ok 決策表 ──")
    for name, res, want_ok, want_re in CASES:
        got_ok, got_re = candidate_ok(res, CFG, MIN_T)
        good = (got_ok == want_ok) and (want_re in got_re)
        ok_all &= good; n += good
        print(f"  {'PASS' if good else '*** FAIL ***'} {name:44s} → ok={got_ok} reason={got_re}")
    return ok_all, n, len(CASES)


def run_negative_control():
    print("\n── B. 負控(期望翻面必須紅)──")
    res = _res("INVALID", ["FULL_SAMPLE_FIT"])
    got_ok, _ = candidate_ok(res, CFG, MIN_T)
    trip = (got_ok is False)
    print(f"  {'PASS' if trip else '*** FAIL ***'} FULL_SAMPLE_FIT 若被放行,測試會紅(現為拒)")
    return trip


def run_numeric_gate():
    print("\n── C. numeric_gate_ok 只看數值(不得看 validation)──")
    inv = _res("INVALID", ["FULL_SAMPLE_FIT"])
    a = numeric_gate_ok(inv["oos"], CFG, MIN_T)
    b = candidate_ok(inv, CFG, MIN_T)[0]
    good = (a is True) and (b is False)
    print(f"  {'PASS' if good else '*** FAIL ***'} numeric_gate_ok={a}(只看數值)vs candidate_ok={b}(看 validation)")
    return good


def _calls_candidate_ok(path, func_name):
    try:
        tree = ast.parse(io.open(path, encoding="utf-8").read())
    except Exception as e:
        return None, f"parse fail: {type(e).__name__}"
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and getattr(sub.func, "id", None) == "candidate_ok":
                    return True, "ok"
            return False, f"{func_name}() 未呼叫 candidate_ok"
    return None, f"找不到 {func_name}()"


def run_wiring():
    print("\n── D. 佈線(AST):晉升路徑必須真的呼叫 candidate_ok ──")
    ok_all = True
    for f, fn in [("build_portfolio.py", "live"), ("run_options.py", "live")]:
        got, why = _calls_candidate_ok(os.path.join(BASE, f), fn)
        good = (got is True)
        ok_all &= good
        print(f"  {'PASS' if good else '*** FAIL ***'} {f}::{fn}() 呼叫 candidate_ok — {why}")
    return ok_all


def selftest():
    print("=" * 74)
    print(" test_promotion_rankable — C-4:晉升路徑不得放行『無真正樣本外』候選")
    print("=" * 74)
    a_ok, a_n, a_tot = run_decision_table()
    b_ok = run_negative_control()
    c_ok = run_numeric_gate()
    d_ok = run_wiring()
    passed = a_n + int(b_ok) + int(c_ok) + int(d_ok)
    total = a_tot + 3
    allok = a_ok and b_ok and c_ok and d_ok
    print("\n" + "=" * 74)
    print(f" selftest: {passed}/{total} 通過")
    print("=" * 74)
    if not allok:
        print("有測項未過 → 晉升閘可能又漏了 FULL_SAMPLE_FIT,請勿發佈。")
    return allok


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1)
