# -*- coding: utf-8 -*-
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BT = HERE.parents[1]
sys.path.insert(0, str(BT))
sys.path.insert(0, str(HERE))
import v2_indep_grid as V

RS = json.loads((HERE / "orig" / "results.json").read_text(encoding="utf-8"))
NF = json.loads((BT / "research_out" / "grid_lab" / "null_maxz.json").read_text(encoding="utf-8"))
IND = json.loads((HERE / "v2_indep_result.json").read_text(encoding="utf-8"))
cells = {c["cell"]: c for c in RS["cells"]}

reps = [NF["reps"][k] for k in sorted(NF["reps"], key=int)]


def mu_of(nm, key):
    return float(np.mean([r[nm][key] for r in reps]))


def sd_of(nm, key):
    return float(np.std([r[nm][key] for r in reps], ddof=1))


def rel(a, b):
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(b), 1e-300)


rows = {}
for K, nm in ((8, "d2.00%_K8"), (16, "d2.00%_K16")):
    me = IND["hd_main"][str(K)]
    mb = IND["hd_orderB"][str(K)]
    tr = IND["hd_trim_mean_G"][str(K)]
    pc = IND["perp"]["CLUSDT"]["res"][str(K)]
    pz = IND["perp"]["BZUSDT"]["res"][str(K)]
    g = cells[nm]
    m_mean, s_mean = mu_of(nm, "mean_G"), sd_of(nm, "mean_G")
    zc = (me["mean_G"] - m_mean) / s_mean
    z_rec = (me["recent"] - mu_of(nm, "recent")) / sd_of(nm, "recent")
    z_perp = (pc["mean_G"] - mu_of(nm, "perp_mean_G")) / sd_of(nm, "perp_mean_G")
    mine = {
        "z": zc,
        "ann_gross": me["ann_gross"],
        "ann_gross_adj": 12 * (me["mean_G"] - m_mean),
        "ann_net": me["ann_net"],
        "ep_per_month": me["ep_per_month"],
        "fills_per_month": me["fills_per_month"],
        "cost_per_year": me["cost_per_year"],
        "worst_month_net": me["worst_month_net"],
        "mdd_net": me["mdd_net"],
        "half1_G_adj": 12 * (me["h1"] - mu_of(nm, "h1")),
        "half2_G_adj": 12 * (me["h2"] - mu_of(nm, "h2")),
        "recent_z_c": z_rec,
        "recent_ann_net": me["recent_ann_net"],
        "trim_G_adj": 12 * (tr - mu_of(nm, "trim")),
        "orderB_net": mb["ann_net"],
        "stress_net": me["ann_net_stress"],
        "null_drag": 12 * m_mean,
        "null_sd_ann": 12 * s_mean,
        "perps/CLUSDT/mean_G": pc["mean_G"],
        "perps/CLUSDT/ann_gross": pc["ann_gross"],
        "perps/CLUSDT/ann_net": pc["ann_net"],
        "perps/CLUSDT/ann_fund": pc["ann_fund"],
        "perps/CLUSDT/ep_per_week": pc["ep_per_week"],
        "perps/CLUSDT/z_c": z_perp,
        "perps/BZUSDT/mean_G": pz["mean_G"],
        "perps/BZUSDT/ann_net": pz["ann_net"],
        "perps/BZUSDT/ann_fund": pz["ann_fund"],
    }
    comp = {}
    for k, v in mine.items():
        ref = g
        for part in k.split("/"):
            ref = ref[part]
        comp[k] = dict(mine=v, gl=ref, rel=rel(v, ref))
    R = dict(R1=mine["half1_G_adj"] > 0 and mine["half2_G_adj"] > 0, R2=z_rec > -1 and z_perp > -1,
             R3=mine["trim_G_adj"] > 0, R4=mine["orderB_net"] > 0, R5=mine["stress_net"] > 0)
    rows[nm] = dict(compare=comp, max_rel=max(c["rel"] for c in comp.values()),
                    max_rel_field=max(comp, key=lambda x: comp[x]["rel"]), R_mine=R,
                    R_gl={k: g[k] for k in R}, ep_per_month_all_mine=me["ep_per_month_all"])

out = dict(four_phase=rows)

import grid_lab as GL

t0 = time.time()
hd = GL.load_hd_wti()
wms, _ = GL.roll_windows_wti(hd)
Wgl = GL.windows_to_bars(hd["t"], wms)
Wme = V.bars_from_windows(hd["t"], wms)
out["windows_equal"] = (Wgl == Wme)
keys = sorted(set(V.month_of(hd["t"]).tolist()))
out["months_equal"] = keys == sorted(set(GL.month_key(hd["t"]).tolist()))
per_phase = {}
for ph in V.PHASES:
    M, st = V.run_engine(hd["t"], hd["o"], hd["h"], hd["l"], hd["c"], 0.02, ph, (8, 16), Wme)
    gl = GL.run_series(hd, cells=[(0.02, 8), (0.02, 16)], phases=(ph,), windows=Wgl)
    for m in M:
        E = V.episodes_frame(m, hd["t"])
        P = V.period_table(E, keys, V.month_of)
        s = gl["cells"]["main"][GL.cell_name(0.02, m.K)]
        d = dict(
            G=float(np.max(np.abs(P.G.to_numpy() - s["G"]))),
            adv=float(np.max(np.abs(P.adv.to_numpy() - s["adv"]))),
            fee=float(np.max(np.abs(V.MAKER * P.fnot.to_numpy() - s["fee"]))),
            stop=float(np.max(np.abs((V.TAKER + V.SLIP) * P.cnot.to_numpy() - s["stop"]))),
            n_ep=float(np.max(np.abs(P.n_ep.to_numpy() - s["n_ep"]))),
            n_fill=float(np.max(np.abs(P.n_fill.to_numpy() - s["n_fill"]))),
            net_direct_vs_GL_net=float(np.max(np.abs(P.N.to_numpy() - (s["G"] - s["adv"] - s["fee"] - s["stop"])))),
        )
        kinds = E.kind.value_counts().to_dict()
        cost_split = dict(
            adv_per_year=12 * float(P.adv.mean()),
            maker_per_year=12 * V.MAKER * float(P.fnot.mean()),
            stop_cost_per_year=12 * (V.TAKER + V.SLIP) * float(E[E.kind == 0].cnot.sum()) / len(keys),
            roll_close_cost_per_year=12 * (V.TAKER + V.SLIP) * float(E[E.kind == 1].cnot.sum()) / len(keys),
        )
        per_phase["%.2f_K%d" % (ph, m.K)] = dict(
            max_abs_diff_monthly=d, ann_gross=12 * float(P.G.mean()), ann_net=12 * float(P.N.mean()),
            gl_ann_gross=12 * float(np.mean(s["G"])), kinds={str(k): int(v) for k, v in kinds.items()},
            empty_restart=int(E.empty_restart.sum()), cost_split=cost_split,
            stop_episodes_mean_G=float(E[E.kind == 0].G.mean()) if (E.kind == 0).any() else None,
            roll_episodes_mean_G=float(E[E.kind == 1].G.mean()))
    print("  相位 %.2f 完成 %.0f 秒" % (ph, time.time() - t0), flush=True)
out["per_phase"] = per_phase
(HERE / "v2b_compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for nm, r in rows.items():
    print(nm, "max_rel=%.3g (%s)" % (r["max_rel"], r["max_rel_field"]), "R mine", r["R_mine"], "R GL", r["R_gl"])
print("windows_equal", out["windows_equal"], "months_equal", out["months_equal"])
for k, v in per_phase.items():
    print(k, "maxdiff", {a: "%.1e" % b for a, b in v["max_abs_diff_monthly"].items()}, "gross %.4f net %.4f" % (
        v["ann_gross"], v["ann_net"]), v["kinds"], "empty", v["empty_restart"],
          {a: round(b, 5) for a, b in v["cost_split"].items()})
