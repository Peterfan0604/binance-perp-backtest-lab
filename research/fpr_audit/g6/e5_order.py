# -*- coding: utf-8 -*-
import json
import math
import time

import numpy as np

from g6common import GL, load_hd_cached, low_priority, HERE, null_from_file, tnow
from worlds import envelope, session_gap_mag, gen_w
from evalcore import run_hd

low_priority()
reps, th = null_from_file(min_reps=1)
bars, W = load_hd_cached()
NB = 330_000
sub_b = dict(t=bars["t"][:NB], o=bars["o"][:NB], h=bars["h"][:NB], l=bars["l"][:NB], c=bars["c"][:NB])
env = envelope(bars)[:NB]
gm = session_gap_mag(bars)[0][:NB]
M = 20
years = (sub_b["t"][-1] - sub_b["t"][0]) / (365.25 * 86400e3)


def annG(r):
    return {nm: float(p["main"]["G"].sum()) / years for nm, p in r["cells"].items()}


def order_check(w):
    sub = w["sub"]
    o, h, l, c = w["o"], w["h"], w["l"], w["c"]
    ih = np.argmax(sub, axis=1)
    il = np.argmin(sub, axis=1)
    det_h = (h == o) | (l == c)
    det_l = ~det_h & ((l == o) | (h == c))
    amb = ~det_h & ~det_l & (h > l)
    near_h = (h - o) <= (o - l)
    il_last = M - 1 - np.argmin(sub[:, ::-1], axis=1)
    ih_last = M - 1 - np.argmax(sub[:, ::-1], axis=1)
    ok_h = np.all((ih[det_h] <= il_last[det_h]))
    ok_l = np.all((il[det_l] <= ih_last[det_l]))
    true_first_high = ih < il
    return dict(det_h_consistent=bool(ok_h), det_l_consistent=bool(ok_l), amb_share=float(amb.mean()),
                near_correct=float(np.mean(near_h[amb] == true_first_high[amb])))


out = {}
for world, ou in (("W1", None), ("W1+OU_0.15_30", (0.15, 30.0)), ("W1+OU_0.15_240", (0.15, 240.0))):
    rows = []
    for k in range(4):
        rng = np.random.default_rng(880_000 + 10 * k + (0 if ou is None else int(ou[1])))
        kw = dict(M=M, df=4.0, rho=0.0, scale=0.80, return_sub=True)
        if ou:
            kw.update(ou_phi=ou[0], ou_hl=ou[1])
        w = gen_w(sub_b["t"], env, gm, rng, p0=float(sub_b["o"][0]), **kw)
        sub = w.pop("sub")
        oc = order_check(dict(w, sub=sub))
        ts = (w["t"][:, None] + (np.arange(M) * 3000)[None, :]).ravel()
        px = sub.ravel()
        tb = dict(t=ts, o=px, h=px, l=px, c=px)
        t0 = time.time()
        g_true = annG(run_hd(tb, want_trim=False))
        g_A = annG(run_hd(w, want_trim=False, order="near"))
        g_B = annG(run_hd(w, want_trim=False, order="fewest"))
        rows.append(dict(true=g_true, A=g_A, B=g_B, order=oc))
        print(tnow(), world, k, "%.0fs" % (time.time() - t0), oc, flush=True)
    summ = {}
    for nm in rows[0]["true"]:
        sd = 12 * th["mu"][nm]["sd_mean_G"]
        dA = np.array([r["A"][nm] - r["true"][nm] for r in rows])
        dB = np.array([r["B"][nm] - r["true"][nm] for r in rows])
        summ[nm] = dict(true_ann=float(np.mean([r["true"][nm] for r in rows])),
                        A_minus_true_ann=float(dA.mean()), B_minus_true_ann=float(dB.mean()),
                        A_minus_true_in_null13y_sd=float(dA.mean() / sd), B_minus_A_in_null13y_sd=float((dB - dA).mean() / sd),
                        sd_of_diff_A=float(dA.std(ddof=1)))
    out[world] = dict(cells=summ, order=[r["order"] for r in rows])
    for nm, s in summ.items():
        print("   %-12s true %+.3f  A−true %+.4f (%+.2fσ)  B−A %+.2fσ" % (nm, s["true_ann"], s["A_minus_true_ann"],
                                                                         s["A_minus_true_in_null13y_sd"],
                                                                         s["B_minus_A_in_null13y_sd"]), flush=True)
(HERE / "e5_order.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
