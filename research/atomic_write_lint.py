#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os, ast, glob

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))

WHITELIST = {
    "qr_data.py":       {"_atomic_to_csv"},
    "monitor_lanes.py": {"_atomic_write_json"},
    "qr_registry.py":   {"write_manifest"},
}
LOCKED = set(WHITELIST)
EXEMPT_FN_PREFIXES = ("test", "selftest", "_selftest")


def _func_index(tree):
    out = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = max(getattr(n, "end_lineno", n.lineno), n.lineno)
            has_rep = any(
                isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                and c.func.attr == "replace" and isinstance(c.func.value, ast.Name)
                and c.func.value.id == "os"
                for c in ast.walk(n))
            out.append((n.lineno, end, n.name, has_rep))
    return out


def _enclosing(funcs, lineno):
    best = None
    for a, b, name, rep in funcs:
        if a <= lineno <= b and (best is None or a > best[0]):
            best = (a, b, name, rep)
    return best


def _write_calls(tree):
    hits = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        if isinstance(f, ast.Attribute) and f.attr == "to_csv":
            hits.append((n.lineno, "to_csv"))
        elif (isinstance(f, ast.Attribute) and f.attr == "dump"
              and isinstance(f.value, ast.Name) and f.value.id == "json"):
            hits.append((n.lineno, "json.dump"))
        elif isinstance(f, ast.Name) and f.id == "open":
            mode, nonconst = None, False
            if len(n.args) >= 2:
                if isinstance(n.args[1], ast.Constant):
                    mode = n.args[1].value
                else:
                    nonconst = True
            for kw in n.keywords:
                if kw.arg == "mode":
                    if isinstance(kw.value, ast.Constant):
                        mode = kw.value.value
                    else:
                        nonconst = True
            if nonconst or (isinstance(mode, str) and ("w" in mode or "x" in mode)):
                hits.append((n.lineno, "open(w)" if not nonconst else "open(?)"))
    return hits


def scan_source(src, basename):
    is_test = basename.startswith("test_")
    locked = basename in LOCKED
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {"parse_ok": False, "is_test": is_test, "locked": locked,
                "raw_writes": [], "helpers_ok": False, "inline_atomic": [], "exempt": []}
    funcs = _func_index(tree)
    wl = WHITELIST.get(basename, set())
    raw, inline_atomic, exempt = [], [], []
    for ln, kind in _write_calls(tree):
        enc = _enclosing(funcs, ln)
        fname = enc[2] if enc else "<module>"
        if enc and fname in wl:
            exempt.append((ln, kind, fname, "whitelisted-helper"))
        elif enc and fname.startswith(EXEMPT_FN_PREFIXES):
            exempt.append((ln, kind, fname, "test-fn"))
        elif enc and enc[3]:
            inline_atomic.append((ln, kind, fname))
        else:
            raw.append((ln, kind, fname))
    helpers_ok = True
    if locked:
        by_name = {name: rep for _, _, name, rep in funcs}
        for h in WHITELIST[basename]:
            if h not in by_name or not by_name[h]:
                helpers_ok = False
    return {"parse_ok": True, "is_test": is_test, "locked": locked,
            "raw_writes": raw, "helpers_ok": helpers_ok,
            "inline_atomic": inline_atomic, "exempt": exempt}


def decide(parse_ok, is_test, locked, has_raw, helpers_ok):
    if not parse_ok:
        return ("ERROR-UNPARSEABLE", True)
    if is_test:
        return ("OK-TEST", False)
    if locked and not helpers_ok:
        return ("HARD-HELPER-GUTTED", True)
    if locked and has_raw:
        return ("HARD-RAW-WRITE", True)
    if locked:
        return ("OK-LOCKED", False)
    if has_raw:
        return ("WARN", False)
    return ("OK-CLEAN", False)


def scan_file(path):
    try:
        src = open(path, encoding="utf-8").read()
    except Exception:
        return {"parse_ok": False, "is_test": False, "locked": os.path.basename(path) in LOCKED,
                "raw_writes": [], "helpers_ok": False, "inline_atomic": [], "exempt": []}
    return scan_source(src, os.path.basename(path))


def run_scan(pyfiles):
    rows = []
    for p in sorted(pyfiles):
        obs = scan_file(p)
        verdict, blocking = decide(obs["parse_ok"], obs["is_test"], obs["locked"],
                                   bool(obs["raw_writes"]), obs["helpers_ok"])
        rows.append((os.path.basename(p), verdict, blocking, obs))
    return rows


def main_scan(scan_dir, require_locked):
    pyfiles = glob.glob(os.path.join(scan_dir, "*.py"))
    rows = run_scan(pyfiles)
    names = {r[0] for r in rows}
    missing_locked = sorted(LOCKED - names) if require_locked else []
    hard = [r for r in rows if r[1].startswith("HARD")]
    errors = [r for r in rows if r[1] == "ERROR-UNPARSEABLE"]
    warns = [r for r in rows if r[1] == "WARN"]
    print("=" * 66)
    print(" atomic_write_lint — 生產寫入原子性回歸守門(離線/唯讀)")
    print("=" * 66)
    for name, verdict, blocking, obs in rows:
        if name in LOCKED:
            mark = "✅" if verdict == "OK-LOCKED" else "❌"
            print("  %s LOCKED %-22s %s" % (mark, name, verdict))
    if warns:
        print("  WARN(生產裸寫 worklist,不擋 gate;原子化後自動消項):")
        for name, verdict, blocking, obs in warns:
            for ln, kind, fname in obs["raw_writes"]:
                print("    ⚠ %-26s L%-5s %-10s in %s" % (name, ln, kind, fname))
    ia = [(r[0], x) for r in rows for x in r[3]["inline_atomic"]]
    if ia:
        print("  ⓘ inline-atomic(函式自帶 os.replace,豁免):%s" %
              ", ".join("%s:%s" % (n, x[2]) for n, x in ia))
    print("-" * 66)
    if missing_locked:
        print("  ERROR(fail-closed):LOCKED 檔缺失 → %s" % ", ".join(missing_locked))
        print("  結論: FAILED [X]")
        return 1
    if errors:
        print("  ERROR(fail-closed):%s" % ", ".join(r[0] for r in errors))
        print("  結論: FAILED [X](有檔案無法解析/讀取)")
        return 1
    print("  HARD=%d WARN=%d(HARD 判紅;WARN 為待原子化清單)" % (len(hard), len(warns)))
    if hard:
        for name, verdict, blocking, obs in hard:
            print("  ❌ %s:%s %s" % (verdict, name, obs["raw_writes"][:2] or "(helper)"))
        print("  結論: FAILED [X](LOCKED 原子寫不變量被破)")
        return 1
    print("  結論: OK [OK]")
    return 0


FX_LOCKED_OK = (
    "import os, json\n"
    "def _atomic_write_json(path, obj):\n"
    "    tmp = path + '.tmp'\n"
    "    with open(tmp, 'w', encoding='utf-8') as f:\n"
    "        json.dump(obj, f)\n"
    "    os.replace(tmp, path)\n")
FX_LOCKED_RAW = FX_LOCKED_OK + "json.dump({}, open('x.json', 'w'))\n"
FX_LOCKED_GUTTED = (
    "import json\n"
    "def _atomic_write_json(path, obj):\n"
    "    with open(path, 'w', encoding='utf-8') as f:\n"
    "        json.dump(obj, f)\n")
FX_UNLOCKED_RAW = "def main():\n    open('r.txt', 'w').write('x')\n"
FX_INLINE_ATOMIC = (
    "import os\n"
    "def save(p, s):\n"
    "    open(p + '.NEW', 'w').write(s)\n"
    "    os.replace(p + '.NEW', p)\n")
FX_TESTFN = "def selftest():\n    open('fixture.csv', 'w').write('a,b')\n"
FX_UNPARSE = "def (:\n"


def selftest():
    cases = []
    dt = [
        ("parse_fail→ERROR",        decide(False, False, True,  False, True),  ("ERROR-UNPARSEABLE", True)),
        ("parse_fail(test)→ERROR",  decide(False, True,  False, False, True),  ("ERROR-UNPARSEABLE", True)),
        ("testfile→OK-TEST",        decide(True,  True,  False, True,  True),  ("OK-TEST", False)),
        ("locked_clean→OK-LOCKED",  decide(True,  False, True,  False, True),  ("OK-LOCKED", False)),
        ("locked_raw→HARD-RAW",     decide(True,  False, True,  True,  True),  ("HARD-RAW-WRITE", True)),
        ("locked_gutted→HARD-GUT",  decide(True,  False, True,  False, False), ("HARD-HELPER-GUTTED", True)),
        ("locked_raw+gut→HARD-GUT", decide(True,  False, True,  True,  False), ("HARD-HELPER-GUTTED", True)),
        ("unlocked_raw→WARN",       decide(True,  False, False, True,  True),  ("WARN", False)),
        ("unlocked_clean→OK-CLEAN", decide(True,  False, False, False, True),  ("OK-CLEAN", False)),
    ]
    cases += dt
    def d(src, basename):
        o = scan_source(src, basename)
        return decide(o["parse_ok"], o["is_test"], o["locked"],
                      bool(o["raw_writes"]), o["helpers_ok"])
    cases.append(("FI locked_ok→OK-LOCKED",   d(FX_LOCKED_OK, "monitor_lanes.py"),     ("OK-LOCKED", False)))
    cases.append(("FI locked_raw→HARD-RAW",   d(FX_LOCKED_RAW, "monitor_lanes.py"),    ("HARD-RAW-WRITE", True)))
    cases.append(("FI locked_gut→HARD-GUT",   d(FX_LOCKED_GUTTED, "monitor_lanes.py"), ("HARD-HELPER-GUTTED", True)))
    cases.append(("FI unlocked_raw→WARN",     d(FX_UNLOCKED_RAW, "foo.py"),            ("WARN", False)))
    cases.append(("FI inline_atomic→OK",      d(FX_INLINE_ATOMIC, "foo.py"),           ("OK-CLEAN", False)))
    cases.append(("FI testfn_exempt→OK",      d(FX_TESTFN, "foo.py"),                  ("OK-CLEAN", False)))
    cases.append(("FI testfile→OK-TEST",      d(FX_UNLOCKED_RAW, "test_x.py"),         ("OK-TEST", False)))
    cases.append(("FI unparse→ERROR",         d(FX_UNPARSE, "foo.py"),                 ("ERROR-UNPARSEABLE", True)))
    neg_ok = (d(FX_LOCKED_RAW, "monitor_lanes.py") != ("OK-LOCKED", False))
    npass = 0
    print("atomic_write_lint --selftest(決策表 %d + 失敗注入 8 + 負控 1)" % len(dt))
    for label, got, exp in cases:
        ok = (got == exp)
        npass += ok
        print("  [%s] %-26s got=%s" % ("PASS" if ok else "FAIL", label, got))
    print("  [%s] %-26s (期望翻安全值必不等)" % ("PASS" if neg_ok else "FAIL", "neg-control"))
    total = len(cases) + 1
    allpass = (npass == len(cases)) and neg_ok
    print("atomic_write_lint selftest: %d/%d 通過" % (npass + (1 if neg_ok else 0), total))
    print("  結論:", "OK [OK]" if allpass else "FAILED [X]")
    return 0 if allpass else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    scan_dir, require_locked = HERE, True
    if "--dir" in sys.argv:
        i = sys.argv.index("--dir")
        if i + 1 >= len(sys.argv):
            print("--dir 需要路徑參數"); return 1
        scan_dir, require_locked = sys.argv[i + 1], False
    return main_scan(scan_dir, require_locked)


if __name__ == "__main__":
    sys.exit(main())
