# -*- coding: utf-8 -*-
import json
import sys
from pathlib import Path

import numpy as np

from g6common import HERE
from evalcore import wilson

tags = sys.argv[1:] or sorted(p.stem[3:] for p in HERE.glob("ss_*.jsonl"))
summary = {}
for tag in tags:
    p = HERE / ("ss_%s.jsonl" % tag)
    if not p.exists():
        continue
    recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    n = len(recs)
    if n == 0:
        continue
    cells = list(recs[0]["cells"].keys())
    vc = {"通過": 0, "邊緣": 0, "不成立": 0}
    for r in recs:
        vc[r["best"]] += 1
    Z = np.array([[r["cells"][nm]["z"] for nm in cells] for r in recs])
    best_i = np.argmax(Z, axis=1)
    per = {}
    for j, nm in enumerate(cells):
        cz = [r["cells"][nm] for r in recs]
        per[nm] = dict(zc_mean=float(Z[:, j].mean()), zc_sd=float(Z[:, j].std(ddof=1)) if n > 1 else None,
                       ann_net_mean=float(np.mean([c["ann_net"] for c in cz])),
                       ann_gross_mean=float(np.mean([c["ann_gross"] for c in cz])),
                       p_net_pos=float(np.mean([c["ann_net"] > 0 for c in cz])),
                       p_R1=float(np.mean([c["R1"] for c in cz])), p_R2=float(np.mean([c["R2"] for c in cz])),
                       p_R3=float(np.mean([c["R3"] for c in cz])), p_R5=float(np.mean([c["R5"] for c in cz])),
                       p_R4_false=float(np.mean([c.get("R4") is False for c in cz])),
                       verdicts={v: int(sum(c["verdict"] == v for c in cz)) for v in ("通過", "邊緣")},
                       zc_se_mean=float(np.mean([c["zc_se"] for c in cz])))
    vr = [r["vr"] for r in recs if r.get("vr")]
    summary[tag] = dict(n=n, verdicts=vc, pass_rate=vc["通過"] / n, pass_ci=wilson(vc["通過"], n),
                        marg_or_better=(vc["通過"] + vc["邊緣"]) / n, marg_or_better_ci=wilson(vc["通過"] + vc["邊緣"], n),
                        best_cell_counts={cells[k]: int(np.sum(best_i == k)) for k in set(best_i.tolist())},
                        best_zc_median=float(np.median(Z.max(axis=1))), best_zc_q=[float(np.quantile(Z.max(axis=1), q)) for q in (0.1, 0.5, 0.9)],
                        vr_mean={k: float(np.mean([v[k] for v in vr])) for k in vr[0]} if vr else None,
                        cells=per)
    s = summary[tag]
    print("== %s n=%d verdicts %s  pass %.3f [%.3f,%.3f]  >=marg %.3f [%.3f,%.3f]  best z_c median %.2f (q10 %.2f q90 %.2f)  VR %s" % (
        tag, n, vc, s["pass_rate"], *s["pass_ci"], s["marg_or_better"], *s["marg_or_better_ci"], s["best_zc_median"],
        s["best_zc_q"][0], s["best_zc_q"][2], {k: round(v, 3) for k, v in (s["vr_mean"] or {}).items()}))
    for nm in cells:
        c = per[nm]
        print("   %-12s z_c %+6.2f (sd %s)  gross %+.3f net %+.3f  P(net>0) %.2f R1 %.2f R2 %.2f R3 %.2f R5 %.2f R4fail %.2f  通過 %d 邊緣 %d" % (
            nm, c["zc_mean"], ("%.2f" % c["zc_sd"]) if c["zc_sd"] is not None else "-", c["ann_gross_mean"], c["ann_net_mean"],
            c["p_net_pos"], c["p_R1"], c["p_R2"], c["p_R3"], c["p_R5"], c["p_R4_false"], c["verdicts"]["通過"],
            c["verdicts"]["邊緣"]))
(HERE / "ss_analyze.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
