#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os, ast, glob

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
GUARD_MARK = 'reconfigure(encoding="utf-8"'


def _non_cp950(ch):
    try:
        ch.encode("cp950")
        return False
    except UnicodeEncodeError:
        return True


def _assert_codec():
    try:
        "a".encode("cp950")
    except LookupError:
        return False
    return True


def _has_main(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.If):
            t = n.test
            names = []
            if isinstance(t, ast.Compare):
                for sub in [t.left] + list(t.comparators):
                    if isinstance(sub, ast.Name):
                        names.append(sub.id)
                    elif isinstance(sub, ast.Constant):
                        names.append(sub.value)
                if "__name__" in names and "__main__" in names:
                    return True
    return False


def _printed_non_cp950(tree):
    hits = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print":
            for c in ast.walk(n):
                if isinstance(c, ast.Constant) and isinstance(c.value, str):
                    for ch in c.value:
                        if _non_cp950(ch):
                            hits.append((getattr(n, "lineno", -1), repr(ch), c.value[:40]))
                            break
    return hits


def scan_source(src):
    has_guard = GUARD_MARK in src
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {"parse_ok": False, "is_entrypoint": False,
                "prints_non_cp950": False, "has_guard": has_guard, "offending": []}
    off = _printed_non_cp950(tree)
    return {"parse_ok": True, "is_entrypoint": _has_main(tree),
            "prints_non_cp950": bool(off), "has_guard": has_guard, "offending": off}


def decide(parse_ok, is_entrypoint, prints_non_cp950, has_guard):
    if not parse_ok:
        return ("ERROR-UNPARSEABLE", True)
    if not prints_non_cp950:
        return ("OK-CLEAN", False)
    if has_guard:
        return ("OK-GUARDED", False)
    if is_entrypoint:
        return ("HARD", True)
    return ("OK-MODULE", False)


def scan_file(path):
    try:
        src = open(path, encoding="utf-8").read()
    except Exception as e:
        return {"parse_ok": False, "is_entrypoint": False, "prints_non_cp950": False,
                "has_guard": False, "offending": [], "read_error": str(e)}
    return scan_source(src)


def run_scan(pyfiles):
    rows = []
    for p in sorted(pyfiles):
        obs = scan_file(p)
        verdict, blocking = decide(obs["parse_ok"], obs["is_entrypoint"],
                                   obs["prints_non_cp950"], obs["has_guard"])
        rows.append((os.path.basename(p), verdict, blocking, obs))
    hard = [r for r in rows if r[1] == "HARD"]
    errors = [r for r in rows if r[1] == "ERROR-UNPARSEABLE"]
    info_modules = [r for r in rows if r[1] == "OK-MODULE"]
    return rows, hard, errors, info_modules


def main_scan():
    if not _assert_codec():
        print("[guard_lint] ERROR:此環境無 cp950 codec,無法判定 → fail-closed。")
        return 1
    pyfiles = [f for f in glob.glob(os.path.join(HERE, "*.py"))]
    rows, hard, errors, info_modules = run_scan(pyfiles)
    print("=" * 66)
    print(" guard_lint — 主控台 UTF-8 護欄回歸守門(R-8;離線/唯讀)")
    print("=" * 66)
    ep_np = [r for r in rows if r[3]["is_entrypoint"] and r[3]["prints_non_cp950"]]
    print("  進入點總數: %d | 其中印非 cp950: %d(皆須帶護欄)" %
          (sum(1 for r in rows if r[3]["is_entrypoint"]), len(ep_np)))
    for name, verdict, blocking, obs in ep_np:
        mark = "✅" if verdict == "OK-GUARDED" else "❌"
        print("    %s %-30s %s" % (mark, name, verdict))
    if info_modules:
        print("  INFO(imported-only 模組印非 cp950,由進入點 process-global 護欄覆蓋):")
        for name, verdict, blocking, obs in info_modules:
            ln = obs["offending"][0][0] if obs["offending"] else "?"
            print("    ⓘ %-30s L%s %s" % (name, ln, obs["offending"][0][1] if obs["offending"] else ""))
    print("-" * 66)
    if errors:
        for name, *_ , obs in [(r[0], r[3]) for r in errors]:
            pass
        print("  ERROR(fail-closed):", ", ".join(r[0] for r in errors))
        print("  結論: FAILED [X](有檔案無法解析/讀取)")
        return 1
    if hard:
        for name, verdict, blocking, obs in hard:
            print("  ❌ HARD:%s 印非 cp950 但無護欄 → %s" % (name, obs["offending"][:2]))
        print("  結論: FAILED [X](%d 個進入點缺護欄)" % len(hard))
        return 1
    print("  HARD=0 ✅ 全部印非 cp950 的進入點皆帶護欄。")
    print("  結論: OK [OK]")
    return 0


def selftest():
    cases = []
    dt = [
        ("parse_fail→ERROR",      decide(False, True,  False, False), ("ERROR-UNPARSEABLE", True)),
        ("parse_fail(mod)→ERROR", decide(False, False, True,  False), ("ERROR-UNPARSEABLE", True)),
        ("ep_clean→OK-CLEAN",     decide(True,  True,  False, False), ("OK-CLEAN", False)),
        ("mod_clean→OK-CLEAN",    decide(True,  False, False, False), ("OK-CLEAN", False)),
        ("ep_np_guard→GUARDED",   decide(True,  True,  True,  True),  ("OK-GUARDED", False)),
        ("mod_np_guard→GUARDED",  decide(True,  False, True,  True),  ("OK-GUARDED", False)),
        ("ep_np_noguard→HARD",    decide(True,  True,  True,  False), ("HARD", True)),
        ("mod_np_noguard→MODULE", decide(True,  False, True,  False), ("OK-MODULE", False)),
    ]
    for label, got, exp in dt:
        cases.append((label, got, exp))
    ep_bad = 'if __name__ == "__main__":\n    print("狀態❌未通過")\n'
    ep_good = ('import sys\ntry:\n    sys.stdout.reconfigure(encoding="utf-8", errors="replace")\n'
               'except Exception:\n    pass\nif __name__ == "__main__":\n    print("狀態❌未通過")\n')
    ep_ascii = 'if __name__ == "__main__":\n    print("all ok")\n'
    mod_bad = 'def f():\n    print("警示⚠")\n'
    unparse = 'def (:\n'
    def d(src):
        o = scan_source(src); return decide(o["parse_ok"], o["is_entrypoint"], o["prints_non_cp950"], o["has_guard"])
    cases.append(("FI ep_bad→HARD",        d(ep_bad),   ("HARD", True)))
    cases.append(("FI ep_good→GUARDED",    d(ep_good),  ("OK-GUARDED", False)))
    cases.append(("FI ep_ascii→OK-CLEAN",  d(ep_ascii), ("OK-CLEAN", False)))
    cases.append(("FI mod_bad→OK-MODULE",  d(mod_bad),  ("OK-MODULE", False)))
    cases.append(("FI unparse→ERROR",      d(unparse),  ("ERROR-UNPARSEABLE", True)))
    neg_ok = (d(ep_bad) != ("OK-CLEAN", False))
    npass = 0
    print("guard_lint --selftest(決策表 %d + 失敗注入 5 + 負控 1)" % len(dt))
    for label, got, exp in cases:
        ok = (got == exp)
        npass += ok
        print("  [%s] %-24s got=%s" % ("PASS" if ok else "FAIL", label, got))
    print("  [%s] %-24s (期望翻安全值必不等)" % ("PASS" if neg_ok else "FAIL", "neg-control"))
    total = len(cases) + 1
    allpass = (npass == len(cases)) and neg_ok
    print("guard_lint selftest: %d/%d 通過" % (npass + (1 if neg_ok else 0), total))
    print("  結論:", "OK [OK]" if allpass else "FAILED [X]")
    return 0 if allpass else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    return main_scan()


if __name__ == "__main__":
    sys.exit(main())
