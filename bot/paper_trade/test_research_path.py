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
sys.path.insert(0, HERE)

import research_path

_FAILS = []
_N = [0]


def ok(cond, msg):
    if cond:
        _N[0] += 1
    else:
        _FAILS.append(msg)


def _run(args, env=None, cwd=HERE):
    e = dict(os.environ)
    e.pop("QR_RESEARCH_DIR", None)
    e["PYTHONIOENCODING"] = "utf-8"
    if env:
        e.update(env)
    p = subprocess.run([sys.executable] + args, cwd=cwd, env=e,
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=300)
    return p.returncode, (p.stdout or ""), (p.stderr or "")


rc, out, err = _run(["research_path.py", "--selftest"])
ok(rc == 0, "A1 research_path --selftest 應 rc=0,實際 %d\n%s%s" % (rc, out, err))
ok("通過" in out, "A2 selftest 應印出通過訊息,實得:%r" % out[:200])

ok(os.path.isabs(research_path.DEFAULT_RESEARCH_DIR), "A3 預設值應為絕對路徑")
ok("Users" not in os.path.relpath(research_path.DEFAULT_RESEARCH_DIR, research_path._COMMON),
   "A4 預設值相對共同祖先的部分不該含 Users(證明是從 __file__ 推導,非硬編家目錄)")


rc, out, err = _run(["-c", "import live_trader; print('IMPORT_OK', live_trader.RESEARCH_DIR)"])
ok(rc == 0, "★B1 乾淨環境下 import live_trader 必須成功(這是真 bot 的啟動路徑)\n"
            "   rc=%d\n   stdout=%s\n   stderr=%s" % (rc, out[-500:], err[-800:]))
ok("IMPORT_OK" in out, "★B2 應印出 IMPORT_OK")
ok("qr_core.py" in os.listdir(research_path.resolve(check=False)) if os.path.isdir(
    research_path.resolve(check=False)) else False,
   "B3 解析出的目錄應含錨點檔 qr_core.py")

rc, out, err = _run(["-c",
                     "import sys, live_trader as lt; "
                     "print('ON_PATH' if lt.RESEARCH_DIR in sys.path else 'MISSING')"])
ok("ON_PATH" in out, "B4 live_trader 應把 RESEARCH_DIR 插進 sys.path,實得:%r %s" % (out[:120], err[-300:]))

rc, out, err = _run(["-c", "import live_trader, qr_core; print(qr_core.__file__)"])
ok(rc == 0 and "backtst" in out.replace("\\", "/"),
   "B5 qr_core 應載自 research 端 backtst/,實得:%r" % out[:200])


bogus = os.path.join(REPO, "__no_such_research_dir__")
rc, out, err = _run(["-c", "import live_trader"], env={"QR_RESEARCH_DIR": bogus})
msg = out + err
ok(rc != 0, "★C1 research 端不存在時,import live_trader 必須失敗(rc!=0),實得 rc=%d" % rc)
ok("QR_RESEARCH_DIR" in msg, "★C2 失敗訊息必須告訴使用者設哪個環境變數,實得:%r" % msg[-400:])
ok("qr_core.py" in msg, "C3 失敗訊息應指出缺少的錨點檔")
ok("ImportError" not in msg and "ModuleNotFoundError" not in msg,
   "★C4 不得退化成裸 ImportError(那看不出需要另一個 repo),實得:%r" % msg[-400:])

rc, out, err = _run(["-c", "import live_trader"], env={"QR_RESEARCH_DIR": HERE})
msg2 = out + err
ok(rc != 0, "★C5 負控:目錄存在但無 qr_core.py 時仍須失敗(不得只檢查 isdir),實得 rc=%d" % rc)
ok("qr_core.py" in msg2, "C6 負控的失敗訊息應點名缺少 qr_core.py")

good = research_path.resolve(check=False)
rc, out, err = _run(["-c", "import live_trader; print('OK')"], env={"QR_RESEARCH_DIR": good})
ok(rc == 0 and "OK" in out,
   "★C7 正控:環境變數指向正確目錄時必須成功(否則 C1/C5 的紅是假紅)\n   %s%s" % (out[-300:], err[-500:]))


_ABS = re.compile(r"[A-Za-z]:[\\/]{1,2}Users", re.I)
_ALLOW = "LINT-ALLOW-ABSPATH"
_SKIP_DIRS = {".git", "__pycache__", "backups", "logs", "data_cache"}

offenders, allow_files = [], set()
for root, dirs, files in os.walk(REPO):
    dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
    for fn in files:
        if not fn.lower().endswith((".py", ".bat")):
            continue
        p = os.path.join(root, fn)
        rel = os.path.relpath(p, REPO)
        try:
            src = open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for i, line in enumerate(src.splitlines(), 1):
            if _ALLOW in line:
                allow_files.add(rel)
                continue
            if _ABS.search(line):
                offenders.append("%s:%d: %s" % (rel, i, line.strip()[:100]))

ok(not offenders,
   "★D1 本 repo 的 .py/.bat 不得硬編使用者家目錄絕對路徑,發現 %d 處:\n    %s"
   % (len(offenders), "\n    ".join(offenders)))

ok(bool(_ABS.search(r'PORT = r"C:\Users\x\y.json"')), "D2 負控:反斜線變體應被抓到")
ok(bool(_ABS.search('cd /d "C:/Users/x"')), "D3 負控:正斜線變體應被抓到")
ok(not _ABS.search("os.path.join(_COMMON, 'Documents')"), "D4 負控:lint 不該誤咬相對推導的寫法")

_self = os.path.relpath(os.path.abspath(__file__), REPO)
ok(allow_files <= {_self},
   "★D5 豁免標記 %s 只准出現在 %s,卻也出現在:%s" % (_ALLOW, _self, sorted(allow_files - {_self})))


if _FAILS:
    print("test_research_path: FAIL (%d 不過 / %d 通過)" % (len(_FAILS), _N[0]))
    for f in _FAILS:
        print("  X " + f)
    sys.exit(1)
print("test_research_path: %d/%d 通過" % (_N[0], _N[0]))
sys.exit(0)
