# -*- coding: utf-8 -*-
import json
import sys
import time

import numpy as np

from g6common import GL, load_hd_cached, load_perp_cached, flip_with_signs, low_priority, HERE, tnow
from worlds import envelope, session_gap_mag, gen_w
from evalcore import run_hd, hd_fields
from w1_fpr import WORLDS


def main(name, n_paths, B, seed0=7_000_000):
    low_priority()
    prm = WORLDS[name]
    bars, W = load_hd_cached()
    perp = load_perp_cached("CLUSDT")
    env, (gm, _) = envelope(bars), session_gap_mag(bars)
    envp, (gmp, _) = envelope(perp), session_gap_mag(perp)
    stored = {}
    p = HERE / ("w1_fpr_%s.jsonl" % name)
    for ln in p.read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        stored[r["i"]] = r
    out = HERE / ("w3_block_%s_B%d.jsonl" % (name, B))
    done = set()
    if out.exists():
        for ln in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(ln)["i"])
            except Exception:
                pass
    t0 = time.time()
    for i in range(n_paths):
        if i not in stored or i in done:
            continue
        rng = np.random.default_rng(seed0 + {"W1": 0, "W2": 1000, "W3": 2000}[name] + i)
        X = gen_w(bars["t"], env, gm, rng, p0=float(bars["o"][0]), **prm)
        if i == 0:
            fx = hd_fields(run_hd(X, windows=W))
            chk = max(abs(fx[nm]["mean_G"] - stored[i]["X"][nm]["mean_G"]) for nm in fx)
            print("regen check path 0: max |ΔmeanG| = %.3e" % chk, flush=True)
        rb = np.random.default_rng(31_000_000 + i)
        nblk = -(-len(X["o"]) // B)
        s = np.repeat(np.where(rb.random(nblk) < 0.5, 1.0, -1.0), B)[:len(X["o"])]
        fb = hd_fields(run_hd(flip_with_signs(X, s), windows=W))
        rec = dict(i=i, world=name, B=B, fB={nm: dict(mean_G=v["mean_G"]) for nm, v in fb.items()})
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print("%s %s B=%d path %d (%.0fs)" % (tnow(), name, B, i, time.time() - t0), flush=True)
    recs = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
    res = {}
    for nm in recs[0]["fB"]:
        X = np.array([stored[r["i"]]["X"][nm]["mean_G"] for r in recs])
        F = np.array([stored[r["i"]]["f"][nm]["mean_G"] for r in recs])
        FB = np.array([r["fB"][nm]["mean_G"] for r in recs])
        sdF = np.array([stored[k]["f"][nm]["mean_G"] for k in stored]).std(ddof=1)
        d1, d2 = X - F, X - FB
        res[nm] = dict(n=len(recs), bias_bar_flip=float(d1.mean() / sdF), t_bar=float(d1.mean() / (d1.std(ddof=1) / np.sqrt(len(d1)))),
                       bias_block_flip=float(d2.mean() / sdF), t_block=float(d2.mean() / (d2.std(ddof=1) / np.sqrt(len(d2)))),
                       sd_ratio_block_vs_bar=float(FB.std(ddof=1) / F.std(ddof=1)))
        print("%-12s bar-flip bias %+.2f sd (t %+.1f)   block-flip bias %+.2f sd (t %+.1f)  sd(fB)/sd(f) %.2f" % (
            nm, res[nm]["bias_bar_flip"], res[nm]["t_bar"], res[nm]["bias_block_flip"], res[nm]["t_block"],
            res[nm]["sd_ratio_block_vs_bar"]), flush=True)
    (HERE / ("w3_block_%s_B%d.json" % (name, B))).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
