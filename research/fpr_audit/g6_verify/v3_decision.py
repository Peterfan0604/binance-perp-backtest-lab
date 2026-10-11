# -*- coding: utf-8 -*-
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
BT = HERE.parents[1]
NF = json.loads((BT / "research_out" / "grid_lab" / "null_maxz.json").read_text(encoding="utf-8"))
RS = json.loads((HERE / "orig" / "results.json").read_text(encoding="utf-8"))

reps = [NF["reps"][k] for k in sorted(NF["reps"], key=int)]
cells = list(reps[0].keys())
out = dict(n_reps=len(reps), version=NF["version"], phases=NF["phases"], cells=cells)

def arr(nm, key):
    return np.array([r[nm].get(key, np.nan) if r[nm].get(key) is not None else np.nan for r in reps], dtype=float)

mu, sd, share, maxnet = {}, {}, {}, {}
for nm in cells:
    mu[nm] = {k: float(np.nanmean(arr(nm, k))) for k in ("mean_G", "h1", "h2", "recent", "trim", "perp_mean_G")}
    sd[nm] = {k: float(np.nanstd(arr(nm, k), ddof=1)) for k in ("mean_G", "recent", "perp_mean_G")}
    an = arr(nm, "ann_net")
    share[nm] = float(np.mean(an > 0))
    maxnet[nm] = float(np.max(an))
    out.setdefault("nan_counts", {})[nm] = {k: int(np.isnan(arr(nm, k)).sum()) for k in
                                           ("mean_G", "h1", "h2", "recent", "trim", "perp_mean_G", "ann_net")}
family = [nm for nm in cells if share[nm] >= 0.01] or list(cells)
out["share_net_pos"] = share
out["max_ann_net"] = maxnet
out["family"] = family

def zc_of(x, nm, key="mean_G"):
    return (x - mu[nm][key]) / sd[nm][key]

Z = np.array([[zc_of(r[nm]["mean_G"], nm) for nm in cells] for r in reps])
fi = [cells.index(nm) for nm in family]
mz = Z[:, fi].max(axis=1)
q = {}
for meth in ("linear", "lower", "higher", "nearest", "midpoint", "hazen", "weibull", "median_unbiased"):
    q[meth] = (float(np.quantile(mz, 0.80, method=meth)), float(np.quantile(mz, 0.95, method=meth)))
z80, z95s = q["linear"]
z_bonf = NormalDist().inv_cdf(1 - 0.05 / len(family))
z95 = max(z_bonf, z95s)
out["z80"], out["z95_sim"], out["z_bonf"], out["z95"] = z80, z95s, z_bonf, z95
out["quantile_methods(z80,z95_sim)"] = q
out["per_cell_zc_mean_sd"] = {nm: (float(Z[:, i].mean()), float(Z[:, i].std(ddof=1))) for i, nm in enumerate(cells)}

fm = fp = 0
for r in reps:
    hm = hp = False
    for nm in family:
        x = r[nm]
        zc = zc_of(x["mean_G"], nm)
        r1 = (x["h1"] - mu[nm]["h1"] > 0) and (x["h2"] - mu[nm]["h2"] > 0)
        zr = zc_of(x["recent"], nm, "recent")
        zp = zc_of(x["perp_mean_G"], nm, "perp_mean_G") if x.get("perp_mean_G") is not None else float("nan")
        r2 = (zr > -1) and (zp > -1)
        r3 = x["trim"] - mu[nm]["trim"] > 0
        core = x["ann_net"] > 0 and r1 and r2
        hm = hm or (zc >= z80 and core)
        hp = hp or (zc >= z95 and core and r3)
    fm += hm
    fp += hp
out["fpr_marginal"], out["fpr_pass_upper"] = fm / len(reps), fp / len(reps)

th_r = RS["thresholds"]
th_n = NF["thresholds"]
out["compare_thresholds"] = {
    k: dict(mine=out[k], results_json=th_r.get(k), null_file=th_n.get(k),
            reldiff_results=(abs(out[k] - th_r[k]) / max(abs(th_r[k]), 1e-300)) if isinstance(th_r.get(k), float) else None)
    for k in ("z80", "z95", "z_bonf", "fpr_marginal", "fpr_pass_upper")}
out["compare_family"] = dict(mine=family, results_json=th_r["family"], null_file=th_n["family"])
mu_file = th_n["mu"]
out["compare_mu_sd_vs_nullfile_maxreldiff"] = max(
    abs(mu[nm][k] - mu_file[nm][k]) / max(abs(mu_file[nm][k]), 1e-300) for nm in cells for k in mu[nm])
out["compare_sd_vs_nullfile_maxreldiff"] = max(
    abs(sd[nm][k] - mu_file[nm]["sd_" + k]) / abs(mu_file[nm]["sd_" + k]) for nm in cells for k in sd[nm])

dec = {}
for c in RS["cells"]:
    nm = c["cell"]
    m = mu[nm]
    mean_G = m["mean_G"] + c["ann_gross_adj"] / 12.0
    mean_G2 = c["ann_gross"] / 12.0
    zc = zc_of(mean_G2, nm)
    h1 = c["half1_G_adj"] / 12.0
    h2 = c["half2_G_adj"] / 12.0
    r1 = h1 > 0 and h2 > 0
    zr = c["recent_z_c"]
    zp = c["perps"]["CLUSDT"]["z_c"]
    zp_mine = zc_of(c["perps"]["CLUSDT"]["mean_G"], nm, "perp_mean_G")
    r2 = zr > -1 and zp_mine > -1
    r3 = c["trim_G_adj"] / 12.0 > 0
    r4 = c["orderB_net"] > 0
    r5 = c["stress_net"] > 0
    net = c["ann_net"]
    if nm in family:
        full = zc >= z95 and net > 0 and r1 and r2 and r3 and r4 and r5
        core = zc >= z80 and net > 0 and r1 and r2
        v = "通過" if full else ("邊緣" if core else "不成立")
        gap = dict(zc_minus_z80=zc - z80, zc_minus_z95=zc - z95,
                   ann_gross_needed_for_z80=12 * (m["mean_G"] + z80 * sd[nm]["mean_G"]),
                   extra_gross_needed_per_year_for_z80=12 * (z80 - zc) * sd[nm]["mean_G"],
                   net_shortfall=-net)
    else:
        v = "意外(需新登記)" if (zc >= 2.638 and net > 0) else "診斷"
        gap = dict(zc_minus_2638=zc - 2.638, net=net)
    dec[nm] = dict(z_c_mine=zc, z_c_json=c["z"], reldiff=abs(zc - c["z"]) / max(abs(c["z"]), 1e-12),
                   z_c_from_adj=zc_of(mean_G, nm), R1=r1, R2=r2, R3=r3, R4=r4, R5=r5,
                   R_json=[c["R1"], c["R2"], c["R3"], c["R4"], c["R5"]], z_recent_c=zr, z_perp_c_json=zp,
                   z_perp_c_mine=zp_mine, ann_net=net, verdict_mine=v, verdict_json=c["verdict"],
                   match=(v == c["verdict"] and [r1, r2, r3, r4, r5] == [c["R1"], c["R2"], c["R3"], c["R4"], c["R5"]]),
                   gap=gap)
out["decisions"] = dec
best = "通過" if any(dec[nm]["verdict_mine"] == "通過" for nm in family) else (
    "邊緣" if any(dec[nm]["verdict_mine"] == "邊緣" for nm in family) else "不成立")
out["overall_mine"], out["overall_json"] = best, RS["overall"]
out["surprises_mine"] = [nm for nm in cells if dec[nm]["verdict_mine"].startswith("意外")]
out["surprises_json"] = RS["surprises"]

mz12 = Z.max(axis=1)
out["ref_12cell_family"] = dict(z80=float(np.quantile(mz12, 0.8)), z95=max(float(np.quantile(mz12, 0.95)), 2.638),
                               best_real_zc=max(c["z"] for c in RS["cells"]),
                               any_cell_net_pos=any(c["ann_net"] > 0 for c in RS["cells"]))
out["real_zc_percentile_in_null"] = {nm: float(np.mean(Z[:, cells.index(nm)] <= dec[nm]["z_c_mine"])) for nm in family}
out["real_maxzc_family_percentile"] = float(np.mean(mz <= max(dec[nm]["z_c_mine"] for nm in family)))
(HERE / "v3_decision.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("family", "z80", "z95_sim", "z_bonf", "z95", "fpr_marginal", "fpr_pass_upper",
                                      "compare_thresholds", "compare_family", "compare_mu_sd_vs_nullfile_maxreldiff",
                                      "compare_sd_vs_nullfile_maxreldiff", "overall_mine", "overall_json",
                                      "surprises_mine", "surprises_json", "share_net_pos", "max_ann_net",
                                      "quantile_methods(z80,z95_sim)", "ref_12cell_family",
                                      "real_zc_percentile_in_null", "real_maxzc_family_percentile")},
                 ensure_ascii=False, indent=1))
for nm, d in dec.items():
    print(nm, "zc %.4f (json %.4f) R %s json %s verdict %s/%s match %s" % (
        d["z_c_mine"], d["z_c_json"], [d["R1"], d["R2"], d["R3"], d["R4"], d["R5"]], d["R_json"],
        d["verdict_mine"], d["verdict_json"], d["match"]))
