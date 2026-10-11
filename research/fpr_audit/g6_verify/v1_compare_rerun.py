# -*- coding: utf-8 -*-
import json, sys, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
BT = HERE.parents[1]
orig = json.loads((HERE / "orig" / "results.json").read_text(encoding="utf-8"))
new = json.loads((HERE / "rerun" / "results.json").read_text(encoding="utf-8"))
SKIP = {"generated_utc", "seconds"}
diffs, n = [], [0]

def walk(a, b, path):
    if isinstance(a, dict):
        ka, kb = set(a) - SKIP, set(b) - SKIP
        if ka != kb:
            diffs.append((path, "keys", sorted(ka ^ kb)))
        for k in sorted(ka & kb):
            walk(a[k], b[k], path + "/" + str(k))
    elif isinstance(a, list):
        if len(a) != len(b):
            diffs.append((path, "len", (len(a), len(b))))
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, path + "[%d]" % i)
    else:
        n[0] += 1
        same = (a == b) or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
        if not same:
            diffs.append((path, a, b))

walk(orig, new, "")
ro = (HERE / "orig" / "report.md").read_text(encoding="utf-8").splitlines()
rn = (HERE / "rerun" / "report.md").read_text(encoding="utf-8").splitlines()
rep_d = [(i, x, y) for i, (x, y) in enumerate(zip(ro, rn)) if x != y]
out = dict(leaf_values_compared=n[0], json_diffs=diffs, report_lines=(len(ro), len(rn)),
           report_line_diffs=[(i, x[:120], y[:120]) for i, x, y in rep_d],
           orig_generated=orig["generated_utc"], new_generated=new["generated_utc"],
           orig_seconds=orig["seconds"], new_seconds=new["seconds"])
(HERE / "v1_compare_rerun.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
