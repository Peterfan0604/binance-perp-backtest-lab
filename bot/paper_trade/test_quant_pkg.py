# -*- coding: utf-8 -*-
import os
import re
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

_FAILS = []
_N = [0]


def ok(cond, msg):
    if cond:
        _N[0] += 1
    else:
        _FAILS.append(msg)


def _run(args, cwd):
    e = dict(os.environ)
    e["PYTHONIOENCODING"] = "utf-8"
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    p = subprocess.run([sys.executable] + args, cwd=cwd, env=e,
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=300)
    return p.returncode, (p.stdout or ""), (p.stderr or "")


rc, out, err = _run([os.path.join("paper_trade", "paper_trade_executor.py"), "--help"], cwd=REPO)
ok(rc == 0, "★A1 以啟動器的形式(cwd=repo 根)跑 executor --help 必須成功,rc=%d\n   %s" % (rc, err[-600:]))
ok("paper_trade_executor.py" in out, "A2 --help 應印出 usage")


rc, out, err = _run(["-c",
                     "import sys, os; sys.path.insert(0, os.path.join(os.getcwd(),'paper_trade'));"
                     "import quant, quant.strategy_v7_1m as v, quant.strategy_hf_1m as h;"
                     "print(quant.__file__);"
                     "print(v.AVMRStrategyV7_1m.__name__, h.HFExecutionAlphaShortMR.__name__)"],
                    cwd=REPO)
ok(rc == 0, "★B1 quant 套件應可 import,rc=%d\n   %s" % (rc, err[-600:]))
norm = out.replace("\\", "/")
ok("paper_trade/quant/__init__.py" in norm,
   "★B2 quant 必須載自 paper_trade/quant/,實得:%r" % out.splitlines()[:1])
ok("AVMRStrategyV7_1m" in out and "HFExecutionAlphaShortMR" in out,
   "B3 兩個實盤策略類別應可取用")

rc, out, err = _run(["-c",
                     "import sys, os; sys.path.insert(0, os.path.join(os.getcwd(),'paper_trade'));"
                     "import importlib.util as u;"
                     "print('GONE' if u.find_spec('quant.src') is None else 'STILL_THERE')"],
                    cwd=REPO)
ok("GONE" in out, "★B4 `quant.src` 命名空間必須已消失,實得:%r %s" % (out[:80], err[-300:]))
ok(not os.path.exists(os.path.join(REPO, "quant")), "B5 repo 根不該再有 quant/ 目錄")


_IMPORT_SRC = re.compile(r"^\s*(?:from|import)\s+quant\.src\b")
_SYSPATH_ROOT = re.compile(r"sys\.path\.insert\(\s*0\s*,\s*str\(\s*ROOT\s*\)\s*\)")
_ALLOW = "LINT-ALLOW-SYSPATH-HACK"
_SKIP = {".git", "__pycache__", "backups", "logs", "data_cache"}

bad_import, bad_hack, allow_files = [], [], set()
for root, dirs, files in os.walk(REPO):
    dirs[:] = [d for d in dirs if d not in _SKIP]
    for fn in files:
        if not fn.endswith(".py"):
            continue
        p = os.path.join(root, fn)
        rel = os.path.relpath(p, REPO)
        for line in open(p, encoding="utf-8", errors="replace").read().splitlines():
            if _ALLOW in line:
                allow_files.add(rel)
                continue
            if _IMPORT_SRC.search(line):
                bad_import.append(rel)
            if _SYSPATH_ROOT.search(line):
                bad_hack.append(rel)

ok(not bad_import, "★C1 不得有任何檔案 `import quant.src`,發現:%s" % sorted(set(bad_import)))
ok(not bad_hack, "★C2 塞 repo 根進 sys.path 的 hack 不該長回來,發現:%s" % sorted(set(bad_hack)))

exe = open(os.path.join(HERE, "paper_trade_executor.py"), encoding="utf-8", errors="replace").read()
ok("ROOT = Path(__file__).resolve().parents[1]" in exe,
   "★C3 executor 必須保留 ROOT(argparse 預設值靠它;誤刪會讓 --config 失去預設)")
ok(exe.count("ROOT /") >= 3, "C4 ROOT 應仍被 argparse 預設值使用(至少 3 處)")

ok(bool(_IMPORT_SRC.search("from quant.src.strategy_v7_1m import X")),
   "C5 負控:C1 的 regex 應抓到舊 import")
ok(not _IMPORT_SRC.search("# 舊寫法是 from quant.src... 已移除"),
   "C6 負控:C1 不該誤咬註解裡的說明(regex 要求行首是 from/import)")
ok(bool(_SYSPATH_ROOT.search("    sys.path.insert(0, str(ROOT))")),
   "C7 負控:C2 的 regex 應抓到 hack")

_self = os.path.relpath(os.path.abspath(__file__), REPO)
ok(allow_files <= {_self},
   "★C8 豁免標記 %s 只准出現在 %s,卻也出現在:%s" % (_ALLOW, _self, sorted(allow_files - {_self})))


if _FAILS:
    print("test_quant_pkg: FAIL (%d 不過 / %d 通過)" % (len(_FAILS), _N[0]))
    for f in _FAILS:
        print("  X " + f)
    sys.exit(1)
print("test_quant_pkg: %d/%d 通過" % (_N[0], _N[0]))
sys.exit(0)
