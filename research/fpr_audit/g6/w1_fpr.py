# -*- coding: utf-8 -*-
import json
import sys
import time

import numpy as np

from g6common import GL, load_hd_cached, load_perp_cached, flip_with_signs, low_priority, HERE, tnow
from worlds import envelope, session_gap_mag, gen_w
from evalcore import run_hd, hd_fields, perp_fields

WORLDS = {
    "W1": dict(M=20, df=4.0, rho=0.0, scale=0.80),
    "W2": dict(M=20, df=4.0, rho=0.5, scale=0.48),
    "W3": dict(M=20, df=4.0, rho=-0.5, scale=1.30),
}


def main(name, n_paths, seed0=7_000_000):
    low_priority()
    prm = WORLDS[name]
    bars, W = load_hd_cached()
    perp = load_perp_cached("CLUSDT")
    env, (gm, _) = envelope(bars), session_gap_mag(bars)
    envp, (gmp, _) = envelope(perp), session_gap_mag(perp)
    out = HERE / ("w1_fpr_%s.jsonl" % name)
    done = set()
    if out.exists():
        for ln in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(ln)["i"])
            except Exception:
                pass
    t0 = time.time()
    for i in range(n_paths):
        if i in done:
            continue
        rng = np.random.default_rng(seed0 + {"W1": 0, "W2": 1000, "W3": 2000}[name] + i)
        X = gen_w(bars["t"], env, gm, rng, p0=float(bars["o"][0]), **prm)
        Xp = gen_w(perp["t"], envp, gmp, rng, p0=float(perp["o"][0]), **prm)
        rX = run_hd(X, windows=W)
        fX = hd_fields(rX, boot=True)
        rP = run_hd(Xp, key="week", want_trim=False)
        pX = perp_fields(rP)
        s = np.where(rng.random(len(X["o"])) < 0.5, 1.0, -1.0)
        f = flip_with_signs(X, s)
        rf = run_hd(f, windows=W)
        ff = hd_fields(rf, boot=True)
        sp = np.where(rng.random(len(Xp["o"])) < 0.5, 1.0, -1.0)
        fp = flip_with_signs(Xp, sp)
        pf = perp_fields(run_hd(fp, key="week", want_trim=False))
        rec = dict(i=i, world=name, X=fX, Xp=pX, f=ff, fp=pf, diag=dict(steps=rX["diag"], last_px=float(X["c"][-1])))
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print("%s %s path %d done (%.0fs total)" % (tnow(), name, i, time.time() - t0), flush=True)
    print("END %s" % name, flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    for k in range(0, len(args), 2):
        main(args[k], int(args[k + 1]))
    print("exit=0", flush=True)
