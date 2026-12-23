# -*- coding: utf-8 -*-
import os, shutil, subprocess, sys, time
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
src, out, mode, a, n = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
OLD = 'step = 1500.0 if quiet and same and not (b.av.get("urgent") or b.av.get("near")) else A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 60)'
NEW = {"never": 'step = A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 60)',
       "always": 'step = 1500.0 if quiet else A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 60)', "asis": OLD, "noclose": OLD}
NEW["noclose2"] = OLD
NEW["strict"] = NEW["never"]
NEW = NEW[mode]
COV_OLD, COV_NEW = 'was = covered(w, b) or bool(b.av.get("closing"))', 'was = covered(w, b)'
d = os.path.join(out, "fuzzvar_" + mode)
if not os.path.exists(os.path.join(d, "test_soxl_avg.py")):
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(src, d, ignore=shutil.ignore_patterns("__pycache__", "logs", "*.log"))
    t = open(os.path.join(d, "test_soxl_avg.py"), "rb").read().decode("utf-8")
    assert t.count(OLD) == 1, t.count(OLD)
    t = t.replace(OLD, NEW)
    if mode in ("noclose", "strict", "noclose2"):
        assert t.count(COV_OLD) == 1, t.count(COV_OLD)
        t = t.replace(COV_OLD, COV_NEW)
    if mode == "noclose2":
        v_old = 'viol.append((seed, "沒有停損太久", naked, dict(w.pos), stops(w))); break'
        assert t.count(v_old) == 1
        t = t.replace(v_old, 'viol.append((seed, "沒有停損太久", naked, dict(w.pos), stops(w))); print("DETAIL", seed, naked, dict(w.pos), stops(w), b.av.get("closing"), '
                             '[(o["kind"], o["st"], o.get("err", "")[:60]) for o in list(b.av["orders"].values())[-6:]]); break')
    old2 = '    chk(f"隨機測試:'
    assert t.count(old2) == 1
    t = t.replace(old2, '    print("VIOL", len(viol), [(v[0], v[1], (round(v[2]) if isinstance(v[2], float) else str(v[2])[:60])) for v in viol])\n' + old2)
    open(os.path.join(d, "test_soxl_avg.py"), "wb").write(t.encode("utf-8"))
env = {**os.environ, "AVG_ONLY": "隨機", "AVG_FUZZ": str(n), "AVG_FUZZ_FROM": str(a), "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
t0 = time.time()
try:
    r = subprocess.run([sys.executable, "-X", "utf8", "test_soxl_avg.py"], cwd=d, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=280, env=env,
                       creationflags=getattr(subprocess, "IDLE_PRIORITY_CLASS", 0))
    lines = [l for l in r.stdout.splitlines() if l.startswith("VIOL") or l.startswith("DETAIL") or "隨機測試" in l]
    print(f"[{mode}] 種子 {a} ~ {a + n - 1}: rc={r.returncode} {time.time() - t0:.0f}s")
    for l in lines:
        print("   ", l[:700])
    if r.returncode and not lines:
        print("   ", (r.stderr or "")[-400:])
except subprocess.TimeoutExpired:
    print(f"[{mode}] 種子 {a} ~ {a + n - 1}: 逾時({time.time() - t0:.0f}s)")
