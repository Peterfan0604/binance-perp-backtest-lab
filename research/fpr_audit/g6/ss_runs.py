# -*- coding: utf-8 -*-
import json
import math
import sys
import time
import zlib

import numpy as np

from g6common import GL, load_hd_cached, load_perp_cached, flip_with_signs, low_priority, HERE, tnow, null_from_file
from worlds import bar_net, ss_signs
from evalcore import run_hd, hd_fields, perp_fields, decide_path, orderB_netfn


def vr_stats(bars, horizons=(60, 1380, 6900)):
    y = np.log(bars["c"])
    r1 = np.diff(y)
    v1 = np.var(r1)
    out = {}
    for hh in horizons:
        rh = y[hh:] - y[:-hh]
        out[str(hh)] = float(np.var(rh) / (hh * v1))
    return out


def main(specs):
    low_priority()
    reps, th = null_from_file(min_reps=300)
    bars, W = load_hd_cached()
    perp = load_perp_cached("CLUSDT")
    v_hd, v_p = bar_net(bars), bar_net(perp)
    print("%s null n=%d z80 %.3f z95 %.3f" % (tnow(), th["n"], th["z80"], th["z95"]), flush=True)
    for spec in specs:
        parts = spec.split(":")
        model = parts[0]
        if model == "ssnull":
            prm, n_paths, tag = dict(model="null"), int(parts[1]), "ssnull"
        elif model in ("ou", "ouv"):
            phi, hl, n_paths = float(parts[1]), float(parts[2]), int(parts[3])
            prm, tag = dict(model=model, phi=phi, hl=hl), "%s_%g_%g" % (model, phi, hl)
        elif model == "mom":
            beta, hl, n_paths = float(parts[1]), float(parts[2]), int(parts[3])
            prm, tag = dict(model="mom", beta=beta, hl=hl), "mom_%g_%g" % (beta, hl)
        else:
            raise ValueError(spec)
        out = HERE / ("ss_%s.jsonl" % tag)
        done = set()
        if out.exists():
            for ln in out.read_text(encoding="utf-8").splitlines():
                try:
                    done.add(json.loads(ln)["i"])
                except Exception:
                    pass
        seed_base = zlib.crc32(tag.encode()) % 10_000_000 + 5_000_000
        t0 = time.time()
        for i in range(n_paths):
            if i in done:
                continue
            rng = np.random.default_rng(seed_base + i)
            s = ss_signs(v_hd, rng=rng, **prm)
            X = flip_with_signs(bars, s)
            sp = ss_signs(v_p, rng=rng, **prm)
            Xp = flip_with_signs(perp, sp)
            fx = hd_fields(run_hd(X, windows=W), boot=True)
            fp = perp_fields(run_hd(Xp, key="week", want_trim=False))
            rows, best = decide_path(fx, fp, th, orderB_fn=orderB_netfn(X, W))
            zse = {nm: ((fx[nm]["mean_G"] - th["mu"][nm]["mean_G"]) / fx[nm]["se"]) for nm in fx}
            rec = dict(i=i, tag=tag, best=best, cells={nm: dict(rows[nm], **{k: fx[nm][k] for k in
                                                                         ("mean_G", "ann_gross", "ann_net", "h1", "h2",
                                                                          "recent", "trim", "stress_net", "cost_year")},
                                                                 zc_se=zse[nm], perp_mean_G=fp[nm]["perp_mean_G"])
                                                       for nm in rows},
                       vr=vr_stats(X) if model != "ssnull" else None)
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=float) + "\n")
            zz = [rows[nm]["z"] for nm in rows]
            print("%s %s path %d best=%s max z_c %.2f (%.0fs)" % (tnow(), tag, i, best, max(zz), time.time() - t0),
                  flush=True)
        print("END %s" % tag, flush=True)
    print("exit=0", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
