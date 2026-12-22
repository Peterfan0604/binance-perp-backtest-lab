# -*- coding: utf-8 -*-
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "g9_verify")); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
import vg9r2_4_mutants as R2
from vg9_9_mutants import M as OLD


def selftest(d, f):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); o = os.path.join(d, f + ".out")
    with open(o, "wb") as h:
        p = subprocess.Popen([sys.executable, f, "--selftest"], cwd=d, env=env, stdout=h, stderr=subprocess.STDOUT, creationflags=subprocess.IDLE_PRIORITY_CLASS); t, why = time.time(), ""
        while p.poll() is None:
            time.sleep(.2)
            if time.time() - t > 60 or R2.ws(p._handle) > 500:
                why = "逾時或記憶體超限"; p.kill(); p.wait()
    s = open(o, encoding="utf-8", errors="replace").read(); bad = [x[5:45] for x in s.splitlines() if x.startswith("FAIL")]
    return p.returncode != 0, bad or ([why or s.strip().splitlines()[-1][:80]] if p.returncode else [])


if __name__ == "__main__":
    L = [m for m in (R2.NEW if sys.argv[1] == "new" else OLD) if len(sys.argv) < 3 or m[0][:2] in sys.argv[2:]]; hit = n = 0
    for nm, fn, a, b in L:
        with tempfile.TemporaryDirectory() as d:
            for f in os.listdir(ROOT):
                if f.endswith(".py"):
                    shutil.copy(os.path.join(ROOT, f), d)
            if a is not None:
                q = os.path.join(d, fn); s = open(q, encoding="utf-8", newline="").read()
                if s.count(a) != 1:
                    print(nm, "→ 要改的字串出現 %d 次,沒有放成" % s.count(a), flush=True); n += 1; continue
                open(q, "w", encoding="utf-8", newline="").write(s.replace(a, b))
            r = [selftest(d, f) for f in ((R2.L3, R2.L4) if fn == R2.L3 or a is None else (R2.L4,))]
        ok = any(x[0] for x in r); base = a is None; n += not base; hit += ok and not base
        print(("(對照)" + ("**不該失敗**" if ok else "全過") if base else "抓到" if ok else "**沒抓到**"), nm, "|", "; ".join(sum((x[1] for x in r), []))[:120], flush=True)
    print("抓到 %d / %d" % (hit, n))
