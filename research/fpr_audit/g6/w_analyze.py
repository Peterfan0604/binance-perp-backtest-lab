# -*- coding: utf-8 -*-
import json
import sys

import numpy as np

from g6common import GL, HERE, null_from_file
from evalcore import wilson


def load(name):
    recs = [json.loads(x) for x in (HERE / ("w1_fpr_%s.jsonl" % name)).read_text(encoding="utf-8").splitlines() if x.strip()]
    return recs


def pseudo_null(recs, side="f", pside="fp"):
    reps = {}
    for r in recs:
        v = {}
        for nm, x in r[side].items():
            v[nm] = dict(z=0.0, mean_G=x["mean_G"], se=x.get("se", float("nan")), ann_net=x["ann_net"], h1=x["h1"],
                         h2=x["h2"], recent=x["recent"], se_recent=float("nan"), trim=x["trim"],
                         perp_mean_G=r[pside][nm]["perp_mean_G"], perp_se=float("nan"))
        reps[r["i"]] = v
    return reps


def as_x(r, side="X", pside="Xp"):
    out = {}
    for nm, x in r[side].items():
        out[nm] = dict(x, perp_mean_G=r[pside][nm]["perp_mean_G"])
    return out


def judge_all(xs, th, z80=None, z95=None):
    z80 = th["z80"] if z80 is None else z80
    z95 = th["z95"] if z95 is None else z95
    nm_ = nf_ = 0
    hit_m, hit_f = {}, {}
    for x in xs:
        m = f = False
        for nm, v in x.items():
            c = GL.centered(v, th["mu"][nm])
            a = v["ann_net"] > 0
            if c["zc"] >= z80 and a and c["R1"] and c["R2"]:
                m = True
                hit_m[nm] = hit_m.get(nm, 0) + 1
            if c["zc"] >= z95 and a and c["R1"] and c["R2"] and c["R3"] and v["stress_net"] > 0:
                f = True
                hit_f[nm] = hit_f.get(nm, 0) + 1
        nm_ += m
        nf_ += f
    n = len(xs)
    return dict(n=n, marginal=nm_, marginal_rate=nm_ / n, marginal_ci=wilson(nm_, n), pass_=nf_, pass_rate=nf_ / n,
                pass_ci=wilson(nf_, n), hit_marginal=hit_m, hit_pass=hit_f)


def main(name):
    recs = load(name)
    n = len(recs)
    cells = list(recs[0]["X"].keys())
    _, th_off = null_from_file(min_reps=1)
    out = dict(world=name, n_paths=n, cells={})
    rng = np.random.default_rng(1)
    for nm in cells:
        X = np.array([r["X"][nm]["mean_G"] for r in recs])
        F = np.array([r["f"][nm]["mean_G"] for r in recs])
        D = X - F
        sdF = F.std(ddof=1)
        bs = []
        for _ in range(2000):
            k = rng.integers(0, n, n)
            bs.append(X[k].std(ddof=1) / F[k].std(ddof=1))
        sdo = th_off["mu"][nm]["sd_mean_G"]
        out["cells"][nm] = dict(
            bias_in_sdF=float(D.mean() / sdF), bias_t=float(D.mean() / (D.std(ddof=1) / np.sqrt(n))),
            bias_in_official_sd=float(D.mean() / sdo),
            scale_ratio=float(X.std(ddof=1) / sdF), scale_ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            corr_XF=float(np.corrcoef(X, F)[0, 1]), sdF_ann=float(12 * sdF), sd_official_ann=float(12 * sdo),
            drag_ann_F=float(12 * F.mean()), drag_ann_X=float(12 * X.mean()),
            annnet_X_max=float(max(r["X"][nm]["ann_net"] for r in recs)))
        c = out["cells"][nm]
        print("%-12s bias %+.3f sdF (t %+.2f)  scale %.3f [%.2f,%.2f]  corr %.2f  sdF %.3f/yr (official %.3f)  drag F %+.3f X %+.3f" % (
            nm, c["bias_in_sdF"], c["bias_t"], c["scale_ratio"], c["scale_ci"][0], c["scale_ci"][1], c["corr_XF"],
            c["sdF_ann"], c["sd_official_ann"], c["drag_ann_F"], c["drag_ann_X"]), flush=True)
    reps = pseudo_null(recs)
    th = GL.null_thresholds(reps)
    xs = [as_x(r) for r in recs]
    fs = [as_x(r, "f", "fp") for r in recs]
    out["pseudo_null"] = dict(z80=th["z80"], z95=th["z95"], z95_sim=th["z95_sim"])
    out["fpr_X_own_null"] = judge_all(xs, th)
    out["fpr_f_in_sample"] = judge_all(fs, th)
    out["fpr_X_official_thresholds"] = judge_all(xs, th, z80=th_off["z80"], z95=th_off["z95"])
    Z = np.array([[GL.centered(x[nm], th["mu"][nm])["zc"] for nm in cells] for x in xs])
    out["zc_X_mean"] = dict(zip(cells, Z.mean(axis=0).round(3).tolist()))
    out["zc_X_sd"] = dict(zip(cells, Z.std(axis=0, ddof=1).round(3).tolist()))
    out["maxz_X_q"] = {q: float(np.quantile(Z.max(axis=1), q)) for q in (0.5, 0.8, 0.95)}
    print(json.dumps({k: out[k] for k in ("pseudo_null", "fpr_X_own_null", "fpr_f_in_sample",
                                         "fpr_X_official_thresholds", "zc_X_mean", "zc_X_sd", "maxz_X_q")},
                     ensure_ascii=False, indent=0, default=float))
    (HERE / ("w_analyze_%s.json" % name)).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float),
                                                       encoding="utf-8")


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        main(nm)
