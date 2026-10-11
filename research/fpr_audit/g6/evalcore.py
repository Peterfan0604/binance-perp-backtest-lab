# -*- coding: utf-8 -*-
from __future__ import annotations

import math

import numpy as np

from g6common import GL
from fastgrid import skeleton_fast, run_series_fast

STRESS_FEE_X = GL.STRESS_MAKER / GL.MAKER
STRESS_STOP_X = (GL.TAKER + GL.STRESS_SLIP) / (GL.TAKER + GL.SLIP)


def run_hd(bars, windows=(), cells=GL.CELLS, phases=GL.PHASES, order="near", key="month", want_trim=True,
           want_pos=False, skel=None):
    skel = skel or skeleton_fast
    key_fn = GL.month_key if key == "month" else GL.week_key
    keys_all = sorted(set(key_fn(bars["t"]).tolist()))
    out = {}
    diag = {}
    for d in sorted(set(d for d, _ in cells)):
        ks = [k for dd, k in cells if dd == d]
        acc = {}
        nsteps = 0
        for ph in phases:
            A = float(bars["o"][0]) * math.exp(-ph * d)
            sk = skel(bars, A, d, order=order)
            nsteps += len(sk["sbar"])
            for k in ks:
                ep = GL.walk(sk, k, bars, A, d, windows=windows, want_pos=want_pos)
                fund = GL.funding_pnl(ep, bars) if want_pos else None
                s = GL.period_sums(keys_all, ep, bars, key_fn, fund=fund)
                parts = {"main": s}
                if want_trim:
                    parts["trim"] = GL.period_sums(keys_all, ep, bars, key_fn, trim=GL.TRIM_TOP, fund=fund)
                for v, sv in parts.items():
                    a = acc.setdefault((v, k), {nm: np.zeros_like(x) for nm, x in sv.items()})
                    for nm, x in sv.items():
                        a[nm] += x / len(phases)
        for k in ks:
            nm = GL.cell_name(d, k)
            out[nm] = {v: acc[(v, k)] for v in (("main", "trim") if want_trim else ("main",))}
            m = out[nm]["main"]
            out[nm]["stress"] = dict(m, fee=m["fee"] * STRESS_FEE_X, stop=m["stop"] * STRESS_STOP_X)
        diag["d%.2f%%" % (d * 100)] = nsteps / len(phases)
    return dict(keys=np.asarray(keys_all), cells=out, diag=diag)


def hd_fields(r, boot=False, seed=GL.SEED):
    keys = r["keys"]
    res = {}
    for nm, parts in r["cells"].items():
        s = parts["main"]
        G = s["G"]
        N = GL.net_of(s)
        x = dict(mean_G=float(G.mean()), ann_net=float(N.mean()) * 12, ann_gross=float(G.mean()) * 12,
                 h1=float(G[keys < GL.HALF_SPLIT].mean()), h2=float(G[keys >= GL.HALF_SPLIT].mean()),
                 recent=float(G[keys >= GL.HD_RECENT].mean()),
                 stress_net=float(GL.net_of(parts["stress"]).mean()) * 12,
                 n_ep_month=float(s["n_ep"].mean()), cost_year=float((s["adv"] + s["fee"] + s["stop"]).mean()) * 12)
        if "trim" in parts:
            x["trim"] = float(parts["trim"]["G"].mean())
        if boot:
            z = GL.zstat(G, GL.BOOT_BLOCK_M, seed=seed)
            x["se"] = z["se"]
        res[nm] = x
    return res


def perp_fields(r):
    res = {}
    for nm, parts in r["cells"].items():
        s = parts["main"]
        res[nm] = dict(perp_mean_G=float(s["G"].mean()), perp_ann_net=float(GL.net_of(s).mean()) * 52.18)
    return res


def decide_path(hd, perp, th, orderB_fn=None):
    mu = th["mu"]
    z80, z95 = th["z80"], th["z95"]
    rows = {}
    need_B = []
    for nm, x in hd.items():
        xx = dict(x)
        if perp is not None:
            xx.update(perp[nm])
        cz = GL.centered(xx, mu[nm])
        c = dict(z=cz["zc"], ann_net=x["ann_net"], R1=cz["R1"], R2=cz["R2"], R3=cz["R3"], R4=True,
                 R5=bool(x["stress_net"] > 0), z_recent_c=cz["z_recent_c"], z_perp_c=cz["z_perp_c"])
        rows[nm] = c
        pre = (c["z"] >= z95 and c["ann_net"] > 0 and c["R1"] and c["R2"] and c["R3"] and c["R5"])
        if pre:
            need_B.append(nm)
    if need_B and orderB_fn is not None:
        ob = orderB_fn()
        for nm in need_B:
            rows[nm]["R4"] = bool(ob[nm] > 0)
            rows[nm]["orderB_net"] = ob[nm]
    elif need_B:
        for nm in need_B:
            rows[nm]["R4"] = None
    for nm, c in rows.items():
        cc = dict(c, R4=(True if c["R4"] is None else c["R4"]))
        c["verdict"] = GL.decide(cc, z95, z80)
    best = "通過" if any(c["verdict"] == "通過" for c in rows.values()) else (
        "邊緣" if any(c["verdict"] == "邊緣" for c in rows.values()) else "不成立")
    return rows, best


def orderB_netfn(bars, windows):
    def f():
        r = run_hd(bars, windows=windows, order="fewest", want_trim=False)
        return {nm: float(GL.net_of(p["main"]).mean()) * 12 for nm, p in r["cells"].items()}
    return f


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, cen - half), min(1.0, cen + half))
