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
import grid_lab as GL

SEED = 20261011
BLOCK = 60
NF = json.loads((BT / "research_out" / "grid_lab" / "null_maxz.json").read_text(encoding="utf-8"))


def my_flip(t, o, h, l, c, seed):
    n = len(o)
    rng = np.random.default_rng(seed)
    s = np.repeat(rng.choice(np.array([-1.0, 1.0]), size=-(-n // BLOCK)), BLOCK)[:n]
    g = np.zeros(n)
    g[1:] = np.log(o[1:]) - np.log(c[:-1])
    hu, ld, co = np.log(h) - np.log(o), np.log(l) - np.log(o), np.log(c) - np.log(o)
    g2, co2 = s * g, s * co
    hu2 = np.where(s > 0, hu, -ld)
    ld2 = np.where(s > 0, ld, -hu)
    lclose = math.log(o[0]) + np.cumsum(g2 + co2)
    lopen = lclose - co2
    return dict(t=t, o=np.exp(lopen), h=np.exp(lopen + hu2), l=np.exp(lopen + ld2), c=np.exp(lclose))


def main(rep_list):
    out = {}
    t0 = time.time()
    hd = GL.load_hd_wti()
    wms, _ = GL.roll_windows_wti(hd)
    W = GL.windows_to_bars(hd["t"], wms)
    perp = GL.load_perp("CLUSDT")
    pw = GL.perp_reset_windows(perp["t"])
    GL._null_init(hd, W, perp, pw)
    keys = sorted(set(V.month_of(hd["t"]).tolist()))
    k = np.asarray(keys)
    pbars, _ = V.load_perp_own("CLUSDT")
    pw_me = V.bars_from_windows(pbars["t"], [(a, b) for a, b, _ in V.perp_windows_ms(int(pbars["t"][0]), int(pbars["t"][-1]))])
    out["perp_windows_equal_GL"] = (pw == pw_me)
    wk = sorted(set(V.week_of(pbars["t"]).tolist()))
    for rep in rep_list:
        stored = NF["reps"][str(rep)]
        _, fresh = GL._null_rep((rep, tuple(GL.PHASES)))
        diffs = []
        for nm in stored:
            for key in stored[nm]:
                a, b = stored[nm][key], fresh[nm].get(key)
                if not (a == b or (isinstance(a, float) and isinstance(b, float) and abs(a - b) <= 1e-12 * max(1, abs(a)))):
                    diffs.append((nm, key, a, b))
        n_vals = sum(len(v) for v in stored.values())
        print("rep %d (a) GL 重跑:%d 個值、不同 %d 個(%.0f 秒)" % (rep, n_vals, len(diffs), time.time() - t0), flush=True)
        fb = my_flip(hd["t"], hd["o"], hd["h"], hd["l"], hd["c"], SEED + 1000 + rep)
        acc, _, _, _ = V.hd_family(bars=fb, wins=W, verbose=False)
        pf = my_flip(pbars["t"], pbars["o"], pbars["h"], pbars["l"], pbars["c"], SEED + 5000 + rep)
        pacc = {}
        for ph in V.PHASES:
            M, _ = V.run_engine(pf["t"], pf["o"], pf["h"], pf["l"], pf["c"], 0.02, ph, (8, 16), pw_me)
            for m in M:
                E = V.episodes_frame(m, pf["t"])
                P = V.period_table(E, wk, V.week_of) / len(V.PHASES)
                pacc[m.K] = P if m.K not in pacc else pacc[m.K] + P
        mine = {}
        for K in (8, 16):
            nm = "d2.00%%_K%d" % K
            P, Pt = acc[K]["main"], acc[K]["trim"]
            G, N = P.G.to_numpy(), P.N.to_numpy()
            mine[nm] = dict(mean_G=float(G.mean()), ann_net=12 * float(N.mean()), h1=float(G[k < V.HALF].mean()),
                            h2=float(G[k >= V.HALF].mean()), recent=float(G[k >= V.RECENT].mean()),
                            trim=float(Pt.G.mean()), perp_mean_G=float(pacc[K].G.mean()))
        cmpb = {nm: {key: dict(mine=v, stored=stored[nm][key],
                               rel=abs(v - stored[nm][key]) / max(abs(stored[nm][key]), 1e-300))
                     for key, v in mine[nm].items()} for nm in mine}
        maxrel = max(x["rel"] for d in cmpb.values() for x in d.values())
        print("rep %d (b) 獨立引擎:最大相對差 %.2e(%.0f 秒)" % (rep, maxrel, time.time() - t0), flush=True)
        out[str(rep)] = dict(gl_rerun_n_values=n_vals, gl_rerun_diffs=diffs[:50], gl_rerun_n_diffs=len(diffs),
                             indep=cmpb, indep_max_rel=maxrel)
    p = HERE / ("v4_null_check_%s.json" % "_".join(str(r) for r in rep_list))
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or [0])
