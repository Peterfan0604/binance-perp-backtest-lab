# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
BT = HERE.parent.parent
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))
import grid_lab as GL

CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)


def low_priority():
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def load_hd_cached():
    p = CACHE / "hd.npz"
    if p.exists():
        z = np.load(p)
        bars = dict(t=z["t"], o=z["o"], h=z["h"], l=z["l"], c=z["c"])
        W = [tuple(x) for x in z["W"].tolist()]
        return bars, W
    bars = GL.load_hd_wti()
    wins_ms, _ = GL.roll_windows_wti(bars)
    W = GL.windows_to_bars(bars["t"], wins_ms)
    np.savez(p, t=bars["t"], o=bars["o"], h=bars["h"], l=bars["l"], c=bars["c"], W=np.asarray(W, dtype=np.int64))
    return dict(t=bars["t"], o=bars["o"], h=bars["h"], l=bars["l"], c=bars["c"]), W


def load_perp_cached(sym="CLUSDT"):
    p = CACHE / ("%s.npz" % sym)
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in z.files}
    b = GL.load_perp(sym)
    b = {k: v for k, v in b.items() if k != "fixed"}
    np.savez(p, **b)
    return b


def signs_like_null(n, seed):
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0]), size=n)


def flip_with_signs(bars, s, exact=False):
    o, h, l, c = bars["o"], bars["h"], bars["l"], bars["c"]
    n = len(o)
    g = np.zeros(n)
    g[1:] = np.log(o[1:] / c[:-1])
    ho, lo, co = np.log(h / o), np.log(l / o), np.log(c / o)
    g2 = s * g
    ho2 = np.where(s > 0, ho, -lo)
    lo2 = np.where(s > 0, lo, -ho)
    co2 = s * co
    lc = math.log(o[0]) + np.cumsum(g2 + co2)
    lop = lc - co2
    out = dict(bars)
    O2, H2, L2, C2 = np.exp(lop), np.exp(lop + ho2), np.exp(lop + lo2), np.exp(lc)
    if exact:
        pos = s > 0
        hi_eq_o = np.where(pos, h == o, l == o)
        lo_eq_o = np.where(pos, l == o, h == o)
        hi_eq_c = np.where(pos, h == c, l == c)
        lo_eq_c = np.where(pos, l == c, h == c)
        H2 = np.where(hi_eq_o, O2, np.where(hi_eq_c, C2, H2))
        L2 = np.where(lo_eq_o, O2, np.where(lo_eq_c, C2, L2))
        H2 = np.maximum(H2, np.maximum(O2, C2))
        L2 = np.minimum(L2, np.minimum(O2, C2))
    out.update(o=O2, h=H2, l=L2, c=C2)
    return out


def null_from_file(path=None, min_reps=1):
    path = Path(path) if path else GL.NULL_FILE
    nf = json.loads(path.read_text(encoding="utf-8"))
    reps = {int(k): v for k, v in nf.get("reps", {}).items()}
    if len(reps) < min_reps:
        raise RuntimeError("null reps %d < %d" % (len(reps), min_reps))
    th = GL.null_thresholds(reps)
    return reps, th


def cell_stats_month(sums, keys, seed=GL.SEED):
    full = GL.summarize(sums, keys, GL.BOOT_BLOCK_M, 12, seed=seed)
    h1 = GL.summarize(sums, keys, GL.BOOT_BLOCK_M, 12, mask=keys < GL.HALF_SPLIT, seed=seed)
    h2 = GL.summarize(sums, keys, GL.BOOT_BLOCK_M, 12, mask=keys >= GL.HALF_SPLIT, seed=seed)
    rc = GL.summarize(sums, keys, GL.BOOT_BLOCK_M, 12, mask=keys >= GL.HD_RECENT, seed=seed)
    return dict(z=full["z"], mean_G=full["mean_G"], se=full["se"], ann_net=full["ann_net"], ann_gross=full["ann_gross"],
                h1=h1["mean_G"], h2=h2["mean_G"], recent=rc["mean_G"], se_recent=rc["se"])


def quick_stats(sums, keys):
    G = sums["G"]
    N = GL.net_of(sums)
    return dict(mean_G=float(G.mean()), ann_net=float(N.mean()) * 12,
                h1=float(G[keys < GL.HALF_SPLIT].mean()), h2=float(G[keys >= GL.HALF_SPLIT].mean()),
                recent=float(G[keys >= GL.HD_RECENT].mean()))


def tnow():
    return time.strftime("%H:%M:%S")
