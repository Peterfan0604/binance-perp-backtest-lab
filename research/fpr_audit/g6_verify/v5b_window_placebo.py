# -*- coding: utf-8 -*-
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BT = HERE.parents[1]
sys.path.insert(0, str(BT))
sys.path.insert(0, str(HERE))
import v2_indep_grid as V
import grid_lab as GL
from v4_null_check import my_flip, SEED

n_null = int(sys.argv[1]) if len(sys.argv) > 1 else 40
t0 = time.time()
hd = GL.load_hd_wti()
wms, _ = GL.roll_windows_wti(hd)
t = hd["t"]
et = pd.to_datetime(t, unit="ms", utc=True).tz_convert("America/New_York").tz_localize(None)
hm = et.hour * 60 + et.minute
sel = (hm >= 14 * 60 + 15) & (hm <= 14 * 60 + 29)
snap = pd.DataFrame(dict(day=et[sel].normalize(), t=t[sel])).groupby("day").last()
st_all = np.sort(snap.t.to_numpy(np.int64))


def ext_windows(before, after):
    out = []
    for s_ms, e_ms in wms:
        i1 = int(np.searchsorted(st_all, s_ms - 60_000))
        i2 = int(np.searchsorted(st_all, e_ms - 60_000))
        assert st_all[i1] == s_ms - 60_000 and st_all[i2] == e_ms - 60_000
        out.append((int(st_all[max(i1 - before, 0)]) + 60_000, int(st_all[min(i2 + after, len(st_all) - 1)]) + 60_000))
    out.sort()
    m = []
    for s, e in out:
        if m and s <= m[-1][1]:
            m[-1] = (m[-1][0], max(m[-1][1], e))
        else:
            m.append((s, e))
    return V.bars_from_windows(t, m)


CFG = {"orig": (0, 0), "before1": (1, 0), "after1": (0, 1), "ext1": (1, 1), "ext2": (2, 2)}
WIN = {k: ext_windows(*v) for k, v in CFG.items()}
keys = sorted(set(V.month_of(t).tolist()))


def gross_net(bars, W):
    acc, _, _, _ = V.hd_family(bars=bars, wins=W, verbose=False)
    return {K: dict(G=acc[K]["main"].G.to_numpy(), N=acc[K]["main"].N.to_numpy()) for K in acc}


out = dict(config=CFG, share_in_windows={k: sum(be - bs for bs, be in W) / len(t) for k, W in WIN.items()})
real = {k: gross_net(hd, W) for k, W in WIN.items()}
out["real"] = {k: {K: dict(ann_gross=12 * float(v[K]["G"].mean()), ann_net=12 * float(v[K]["N"].mean()))
                   for K in v} for k, v in real.items()}
print("真實:", json.dumps(out["real"], indent=0), "%.0f 秒" % (time.time() - t0), flush=True)
dec = {}
for K in (8, 16):
    d = real["orig"][K]["G"] - real["ext1"][K]["G"]
    order = np.argsort(d)
    dec[K] = dict(total_ann=12 * float(d.mean()),
                  top_neg=[(int(keys[i]), float(d[i])) for i in order[:8]],
                  top_pos=[(int(keys[i]), float(d[i])) for i in order[-5:]],
                  share_of_total_from_top5_neg=float(d[order[:5]].sum() / d.sum()))
out["real_month_decomp_orig_minus_ext1"] = dec
print("逐月:", json.dumps(dec, indent=0), flush=True)

nul = {K: dict(orig=[], ext1=[], before1=[], after1=[]) for K in (8, 16)}
for rep in range(n_null):
    fb = my_flip(t, hd["o"], hd["h"], hd["l"], hd["c"], SEED + 1000 + rep)
    for k in ("orig", "ext1", "before1", "after1"):
        r = gross_net(fb, WIN[k])
        for K in (8, 16):
            nul[K][k].append(12 * float(r[K]["G"].mean()))
    if (rep + 1) % 5 == 0:
        print("null %d/%d %.0f 秒" % (rep + 1, n_null, time.time() - t0), flush=True)
summ = {}
for K in (8, 16):
    a = np.array(nul[K]["orig"])
    res = {}
    for k in ("ext1", "before1", "after1"):
        dlt = np.array(nul[K][k]) - a
        real_d = out["real"][k][K]["ann_gross"] - out["real"]["orig"][K]["ann_gross"]
        res[k] = dict(null_delta_mean=float(dlt.mean()), null_delta_sd=float(dlt.std(ddof=1)),
                      real_delta=real_d, z_real_vs_null=float((real_d - dlt.mean()) / dlt.std(ddof=1)),
                      pct_null_ge_real=float(np.mean(dlt >= real_d)))
    summ[K] = dict(null_orig_ann_gross_mean=float(a.mean()), null_orig_ann_gross_sd=float(a.std(ddof=1)), deltas=res)
out["null"] = dict(n=n_null, summary=summ, raw=nul)
(HERE / "v5b_window_placebo.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(summ, indent=1))
print("完成 %.0f 秒" % (time.time() - t0))
