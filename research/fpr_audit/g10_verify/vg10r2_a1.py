# -*- coding: utf-8 -*-
import os, sys, subprocess, types, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
import soxl_lab5 as N
def show(p): return subprocess.run(["git", "show", p], capture_output=True).stdout
old = types.ModuleType("old"); old.__file__ = "old"; exec(compile(show("06bf84f:soxl_lab5.py").decode("utf-8"), "old", "exec"), old.__dict__)
fr = N.frames(); fo = old.frames(); bad = 0
for f, g in zip(fr, fo): assert f.drop(columns=[]).equals(g[f.columns]), "frames 不同"
for t in ("^NDX", "XLU", "^RUT"): fr.append(N.build(t, None, "1990-01-02", "2026-12-21"))
for f in fr:
    a, b = N.averages(f); c, d = old.averages(f); print(len(f), "a 位元相同", np.array_equal(a, c), "b 位元相同", np.array_equal(b, d), "最大差 %.1e %.1e" % (np.abs(a - c).max(), np.abs(b - d).max()), "core 位元相同", all(np.array_equal(u, v) for u, v in zip(N.core(f), old.core(f))))
import io
for p in ("g10_daily.csv", "g10_perp_daily.csv"):
    u = pd.read_csv(io.BytesIO(show("06bf84f:research_out/soxl_lab/" + p))); v = pd.read_csv(os.path.join("research_out/soxl_lab", p)); k = [c for c in u.columns if c in v.columns and u[c].dtype != object]; print(p, "欄", [c for c in v.columns if c not in u.columns], "新增;共同欄最大差 %.1e" % max(np.nanmax(np.abs(u[c] - v[c])) for c in k))
def flat(d, p=""):
    for k, v in (d.items() if isinstance(d, dict) else enumerate(d)):
        if isinstance(v, (dict, list)): yield from flat(v, p + "/" + str(k))
        else: yield p + "/" + str(k), v
for p in ("g10_results.json", "g10_null.json", "g10_external.json", "g10_perp.json", "g10_robust.json"):
    u, v = dict(flat(json.loads(show("06bf84f:research_out/soxl_lab/" + p)))), dict(flat(json.load(open("research_out/soxl_lab/" + p, encoding="utf-8")))); m = [abs(u[k] - v[k]) for k in u if k in v and isinstance(u[k], (int, float)) and u[k] == u[k] and v[k] == v[k] and abs(u[k]) != float("inf")]; print(p, "舊鍵 %d 新鍵 %d 少了 %d;共同數值最大差 %.1e" % (len(u), len(v), sum(k not in v for k in u), max(m)))
