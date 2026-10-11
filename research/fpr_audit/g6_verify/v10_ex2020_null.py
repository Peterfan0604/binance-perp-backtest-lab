# -*- coding: utf-8 -*-
import json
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
from v4_null_check import my_flip, SEED

N_REP = int(sys.argv[1]) if len(sys.argv) > 1 else 60
t0 = time.time()
hd = GL.load_hd_wti()
wms, _ = GL.roll_windows_wti(hd)
W = V.bars_from_windows(hd["t"], wms)
acc, keys, _, _ = V.hd_family(bars=hd, wins=W, verbose=False)
k = np.asarray(keys)
masks = {"full": np.ones(len(k), bool), "ex2020": (k // 100) != 2020,
         "ex2020_03_05": ~np.isin(k, [202003, 202004, 202005])}


def stats(acc_):
    o = {}
    for K in (8, 16):
        G = acc_[K]["main"].G.to_numpy()
        N = acc_[K]["main"].N.to_numpy()
        o[K] = {m: dict(mean_G=float(G[mk].mean()), ann_net=12 * float(N[mk].mean())) for m, mk in masks.items()}
    return o


real = stats(acc)
nul = []
for rep in range(N_REP):
    fb = my_flip(hd["t"], hd["o"], hd["h"], hd["l"], hd["c"], SEED + 1000 + rep)
    a, _, _, _ = V.hd_family(bars=fb, wins=W, verbose=False)
    nul.append(stats(a))
    if (rep + 1) % 10 == 0:
        print("null %d/%d %.0f 秒" % (rep + 1, N_REP, time.time() - t0), flush=True)
out = dict(n_null=N_REP, cells={})
for K in (8, 16):
    out["cells"][K] = {}
    for m in masks:
        xs = np.array([n[K][m]["mean_G"] for n in nul])
        nets = np.array([n[K][m]["ann_net"] for n in nul])
        mu, sd = float(xs.mean()), float(xs.std(ddof=1))
        out["cells"][K][m] = dict(real_ann_gross=12 * real[K][m]["mean_G"], real_ann_net=real[K][m]["ann_net"],
                                  null_drag_ann=12 * mu, null_sd_ann=12 * sd,
                                  z_c=(real[K][m]["mean_G"] - mu) / sd,
                                  null_share_net_pos=float(np.mean(nets > 0)))
(HERE / "v10_ex2020_null.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
print("完成 %.0f 秒" % (time.time() - t0))
