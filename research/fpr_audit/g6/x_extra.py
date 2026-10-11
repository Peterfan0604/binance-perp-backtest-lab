# -*- coding: utf-8 -*-
import json
import math

import numpy as np
from scipy.stats import norm

from g6common import GL, HERE, null_from_file
from evalcore import wilson

reps, th = null_from_file(min_reps=300)
keys = sorted(reps)
cells = list(reps[keys[0]].keys())
out = {}

a, b = keys[:150], keys[150:]
mua = GL.null_centers({k: reps[k] for k in a})
mub = GL.null_centers({k: reps[k] for k in b})
out["mu_half_split_diff_in_sd"] = {nm: float((mua[nm]["mean_G"] - mub[nm]["mean_G"]) / th["mu"][nm]["sd_mean_G"]) for nm in cells}
out["mu_mc_error_in_sd"] = 1 / math.sqrt(len(keys))
out["sd_half_split_ratio"] = {nm: float(mua[nm]["sd_mean_G"] / mub[nm]["sd_mean_G"]) for nm in cells}

mu = th["mu"]
r2 = {}
for nm in cells:
    c = [GL.centered(reps[k][nm], mu[nm]) for k in keys]
    zr = np.array([x["z_recent_c"] for x in c]); zp = np.array([x["z_perp_c"] for x in c])
    r2[nm] = dict(p_recent=float(np.mean(zr > -1)), p_perp=float(np.mean(zp > -1)), p_both=float(np.mean((zr > -1) & (zp > -1))),
                  perp_skew=float(np.mean(((zp - zp.mean()) / zp.std()) ** 3)))
out["R2_components_null"] = r2

live = [nm for nm in cells if np.mean([reps[k][nm]["ann_net"] > 0 for k in keys]) > 0]
out["live_cells"] = live


def fam_th(sub_keys, fam):
    sub = {k: reps[k] for k in sub_keys}
    t = GL.null_thresholds(sub)
    Z = np.array([[GL.centered(sub[k][nm], t["mu"][nm])["zc"] for nm in fam] for k in sub_keys])
    mz = Z.max(axis=1)
    bonf = float(norm.isf(0.05 / len(fam)))
    return t["mu"], float(np.quantile(mz, .8)), max(bonf, float(np.quantile(mz, .95))), bonf


def judge(v, mu_, z80, z95, fam):
    m = f = False
    for nm in fam:
        c = GL.centered(v[nm], mu_[nm])
        ok = v[nm]["ann_net"] > 0 and c["R1"] and c["R2"]
        m |= bool(c["zc"] >= z80 and ok)
        f |= bool(c["zc"] >= z95 and ok and c["R3"])
    return m, f


for fam_name, fam in (("all12", cells), ("live", live), ("coarse_d2", [c for c in cells if c.startswith("d2.00")])):
    mu_, z80, z95, bonf = fam_th(keys, fam)
    mm = ff = 0
    for k in keys:
        mu_k, z80k, z95k, _ = fam_th([x for x in keys if x != k], fam)
        m, f = judge(reps[k], mu_k, z80k, z95k, fam)
        mm += m
        ff += f
    out["family_" + fam_name] = dict(cells=fam, z80=z80, z95=z95, bonf_floor=bonf, marginal_loo=mm / len(keys),
                                     marginal_ci=wilson(mm, len(keys)), pass_loo_upper=ff / len(keys),
                                     pass_ci=wilson(ff, len(keys)))
    print(fam_name, json.dumps(out["family_" + fam_name], ensure_ascii=False))

ss = {}
for p in sorted(HERE.glob("ss_*.jsonl")):
    tag = p.stem[3:]
    recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not recs:
        continue
    row = {}
    for fam_name in ("all12", "live", "coarse_d2"):
        f = out["family_" + fam_name]
        cnt = {"通過": 0, "邊緣": 0, "不成立": 0}
        for r in recs:
            best = "不成立"
            for nm in f["cells"]:
                c = r["cells"][nm]
                ok = c["ann_net"] > 0 and c["R1"] and c["R2"]
                full = c["z"] >= f["z95"] and ok and c["R3"] and c["R5"] and (c.get("R4") is not False)
                marg = c["z"] >= f["z80"] and ok
                if full:
                    best = "通過"
                elif marg and best != "通過":
                    best = "邊緣"
            cnt[best] += 1
        row[fam_name] = dict(n=len(recs), **cnt)
    ss[tag] = row
    print(tag, row)
out["ss_by_family"] = ss
(HERE / "x_extra.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("mu_half_split_diff_in_sd", "mu_mc_error_in_sd", "sd_half_split_ratio")}, indent=0))
print(json.dumps(out["R2_components_null"], indent=0))
