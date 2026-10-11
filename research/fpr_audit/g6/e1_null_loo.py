# -*- coding: utf-8 -*-
import json
import math

import numpy as np

from g6common import GL, HERE, null_from_file
from evalcore import wilson

reps, th_all = null_from_file(min_reps=1)
keys = sorted(reps)
cells = list(reps[keys[0]].keys())
n = len(keys)
print("null reps:", n)


def judge(v, th, use="zc"):
    mu = th["mu"]
    marg = full = False
    hits = []
    for nm in cells:
        c = GL.centered(v[nm], mu[nm])
        z = c[use]
        a = v[nm]["ann_net"] > 0
        if z >= th["z80"] and a and c["R1"] and c["R2"]:
            marg = True
            hits.append(nm)
        if z >= th["z95"] and a and c["R1"] and c["R2"] and c["R3"]:
            full = True
    return marg, full, hits


res = {}
for use in ("zc", "zc_se"):
    m_in = f_in = m_loo = f_loo = 0
    hit_cells = {}
    for r in keys:
        v = reps[r]
        mi, fi, _ = judge(v, th_all, use)
        m_in += mi
        f_in += fi
        th = GL.null_thresholds({k: reps[k] for k in keys if k != r})
        if use == "zc_se":
            mu = th["mu"]
            zz = np.array([[GL.centered(reps[k][nm], mu[nm])["zc_se"] for nm in cells] for k in keys if k != r])
            mz = np.nanmax(zz, axis=1)
            th = dict(th, z80=float(np.quantile(mz, .8)), z95=max(GL.Z_BONF, float(np.quantile(mz, .95))))
        ml, fl, hits = judge(v, th, use)
        m_loo += ml
        f_loo += fl
        for h in hits:
            hit_cells[h] = hit_cells.get(h, 0) + 1
    res[use] = dict(n=n, marginal_in_sample=m_in / n, pass_in_sample_upper=f_in / n,
                    marginal_loo=m_loo / n, marginal_loo_ci=wilson(m_loo, n),
                    pass_loo_upper=f_loo / n, pass_loo_ci=wilson(f_loo, n), marginal_hit_cells=hit_cells)
    print(use, json.dumps(res[use], ensure_ascii=False))

mu = th_all["mu"]
Z = np.array([[GL.centered(reps[k][nm], mu[nm])["zc"] for nm in cells] for k in keys])
AN = np.array([[reps[k][nm]["ann_net"] for nm in cells] for k in keys])
per = {}
for j, nm in enumerate(cells):
    z = Z[:, j]
    zs = (z - z.mean()) / z.std()
    c = [GL.centered(reps[k][nm], mu[nm]) for k in keys]
    r1 = np.array([x["R1"] for x in c]); r2 = np.array([x["R2"] for x in c]); r3 = np.array([x["R3"] for x in c])
    hi = z >= th_all["z80"]
    per[nm] = dict(drag_ann=12 * mu[nm]["mean_G"], sd_ann=12 * mu[nm]["sd_mean_G"],
                   drag_over_sd=mu[nm]["mean_G"] / mu[nm]["sd_mean_G"],
                   mu_mc_error_in_sd=1 / math.sqrt(n),
                   rel_drag_error_for_1sd=abs(mu[nm]["sd_mean_G"] / mu[nm]["mean_G"]),
                   skew=float(np.mean(zs ** 3)), exkurt=float(np.mean(zs ** 4) - 3),
                   p_ge_z80=float(np.mean(hi)), p_ge_z95=float(np.mean(z >= th_all["z95"])),
                   p_annnet_pos=float(np.mean(AN[:, j] > 0)), max_annnet=float(AN[:, j].max()),
                   p_annnet_pos_given_z80=float(np.mean(AN[hi, j] > 0)) if hi.any() else None,
                   p_R1=float(r1.mean()), p_R2=float(r2.mean()), p_R3=float(r3.mean()),
                   p_R1_given_z80=float(r1[hi].mean()) if hi.any() else None,
                   p_R2_given_z80=float(r2[hi].mean()) if hi.any() else None,
                   recent_drag_over_sd=mu[nm]["recent"] / mu[nm]["sd_recent"],
                   perp_drag_over_sd=mu[nm]["perp_mean_G"] / mu[nm]["sd_perp_mean_G"])
corr = np.corrcoef(Z.T)
mz = Z.max(axis=1)
out = dict(th=dict(n=th_all["n"], z80=th_all["z80"], z95=th_all["z95"], z95_sim=th_all["z95_sim"],
                   fpr_marginal_insample=th_all["fpr_marginal"]),
           loo=res, per_cell=per, corr_min=float(corr[np.triu_indices(12, 1)].min()),
           corr_median=float(np.median(corr[np.triu_indices(12, 1)])),
           corr_coarse=dict((cells[i] + "~" + cells[j], round(float(corr[i, j]), 3))
                            for i in range(12) for j in range(i + 1, 12) if i >= 6 and j >= 6),
           maxz_quantiles={q: float(np.quantile(mz, q)) for q in (0.5, 0.8, 0.9, 0.95, 0.99)},
           which_cell_is_max={nm: int(np.sum(np.argmax(Z, axis=1) == j)) for j, nm in enumerate(cells)})
(HERE / "e1_null_loo.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
for nm, p in per.items():
    print("%-12s drag/sd %+6.1f  sd %.3f/yr  skew %+.2f exk %+.2f  P(z>=z80) %.3f  P(net>0) %.3f  maxnet %+.3f  P(net>0|z80) %s  P(R1|z80) %s P(R2|z80) %s" % (
        nm, p["drag_over_sd"], p["sd_ann"], p["skew"], p["exkurt"], p["p_ge_z80"], p["p_annnet_pos"], p["max_annnet"],
        p["p_annnet_pos_given_z80"], p["p_R1_given_z80"], p["p_R2_given_z80"]))
print("maxz quantiles", out["maxz_quantiles"])
print("which cell is max", out["which_cell_is_max"])
print("corr median %.3f min %.3f" % (out["corr_median"], out["corr_min"]))
