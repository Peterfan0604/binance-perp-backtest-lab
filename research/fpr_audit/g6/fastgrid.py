# -*- coding: utf-8 -*-
from __future__ import annotations

import math

import numpy as np

from g6common import GL


_PREP = {}


def prep(bars, gap_ms=GL.GAP_MS):
    key = (id(bars["o"]), id(bars["h"]), id(bars["l"]), id(bars["c"]), gap_ms)
    P = _PREP.get(key)
    if P is not None:
        return P
    t, o, h, l, c = bars["t"], bars["o"], bars["h"], bars["l"], bars["c"]
    n = len(o)
    gapf = np.empty(n, dtype=bool)
    gapf[0] = True
    gapf[1:] = np.diff(t) > gap_ms
    det_h = (h == o) | (l == c)
    P = dict(lo=np.log(o), lh=np.log(h), ll=np.log(l), lc=np.log(c), gapf=gapf, near_h=(h - o) <= (o - l),
             det_h=det_h, det_l=~det_h & ((l == o) | (h == c)))
    _PREP.clear()
    _PREP[key] = P
    return P


def _up(lnp, la, lu, delta):
    x = lnp - la
    x -= lu
    x /= delta
    np.floor(x, out=x)
    return x.astype(np.int64)


def _dn(lnp, la, ld, delta):
    x = lnp - la
    x -= ld
    x /= delta
    np.ceil(x, out=x)
    return x.astype(np.int64)


def skeleton_fast(bars, A, delta, eps=GL.EPS, gap_ms=GL.GAP_MS, order="near"):
    o = bars["o"]
    n = len(o)
    P = prep(bars, gap_ms)
    la, lu, ld = math.log(A), math.log1p(eps), math.log1p(-eps)
    o_up, o_dn = _up(P["lo"], la, lu, delta), _dn(P["lo"], la, ld, delta)
    h_up, l_dn = _up(P["lh"], la, lu, delta), _dn(P["ll"], la, ld, delta)
    c_up, c_dn = _up(P["lc"], la, lu, delta), _dn(P["lc"], la, ld, delta)
    gapf, near_h, det_h, det_l = P["gapf"], P["near_h"], P["det_h"], P["det_l"]
    j = int(math.floor(math.log(o[0] / A) / delta + 0.5))
    j0 = j
    cand = np.ones(n, dtype=bool)
    cand[1:] = (h_up[1:] > c_up[:-1]) | (l_dn[1:] < c_dn[:-1])
    idx = np.flatnonzero(cand)
    HU = h_up[idx].tolist()
    LD = l_dn[idx].tolist()
    OU = o_up[idx].tolist()
    OD = o_dn[idx].tolist()
    CU = c_up[idx].tolist()
    CD = c_dn[idx].tolist()
    GP = gapf[idx].tolist()
    DH = det_h[idx].tolist()
    DL = det_l[idx].tolist()
    NH = near_h[idx].tolist()
    IB = idx.tolist()
    sb, sd, sl, sg = [], [], [], []
    amb_b = amb_s = 0
    fewest = order == "fewest"
    for r in range(len(IB)):
        hu = HU[r]
        ld = LD[r]
        if hu <= j and ld >= j:
            continue
        b = IB[r]
        ou = OU[r]
        if ou > j:
            g = GP[r]
            for k in range(j + 1, ou + 1):
                sb.append(b); sd.append(1); sl.append(k); sg.append(g)
            j = ou
        else:
            od = OD[r]
            if od < j:
                g = GP[r]
                for k in range(j - 1, od - 1, -1):
                    sb.append(b); sd.append(-1); sl.append(k); sg.append(g)
                j = od
        a1 = hu if hu > j else j
        b1 = ld if ld < a1 else a1
        cu = CU[r]
        c1 = cu if cu > b1 else b1
        n_h = (a1 - j) + (a1 - b1) + (c1 - b1)
        a2 = ld if ld < j else j
        b2 = hu if hu > a2 else a2
        cd = CD[r]
        c2 = cd if cd < b2 else b2
        n_l = (j - a2) + (b2 - a2) + (b2 - c2)
        if n_h == 0 and n_l == 0:
            continue
        if DH[r]:
            use_h = True
        elif DL[r]:
            use_h = False
        else:
            use_h = NH[r]
            if n_h != n_l or c1 != c2:
                amb_b += 1
                amb_s += max(n_h, n_l)
                if fewest and n_h != n_l:
                    use_h = n_h < n_l
        if use_h:
            for k in range(j + 1, a1 + 1):
                sb.append(b); sd.append(1); sl.append(k); sg.append(False)
            for k in range(a1 - 1, b1 - 1, -1):
                sb.append(b); sd.append(-1); sl.append(k); sg.append(False)
            for k in range(b1 + 1, c1 + 1):
                sb.append(b); sd.append(1); sl.append(k); sg.append(False)
            j = c1
        else:
            for k in range(j - 1, a2 - 1, -1):
                sb.append(b); sd.append(-1); sl.append(k); sg.append(False)
            for k in range(a2 + 1, b2 + 1):
                sb.append(b); sd.append(1); sl.append(k); sg.append(False)
            for k in range(b2 - 1, c2 - 1, -1):
                sb.append(b); sd.append(-1); sl.append(k); sg.append(False)
            j = c2
    return dict(sbar=sb, sdir=sd, slev=sl, sgap=sg, j0=j0, n_amb_bars=amb_b, n_amb_steps=amb_s)


def run_series_fast(bars, cells=GL.CELLS, phases=GL.PHASES, order="near", windows=(), key="month", want_pos=False,
                    variants=None, skel=None):
    skel = skel or skeleton_fast
    variants = variants or GL.VARIANTS_MAIN
    key_fn = GL.month_key if key == "month" else GL.week_key
    keys_all = sorted(set(key_fn(bars["t"]).tolist()))
    res = {v: {} for v in variants}
    diag = {}
    deltas = sorted(set(d for d, _ in cells))
    for d in deltas:
        ks = [k for dd, k in cells if dd == d]
        acc = {(v, k): None for v in variants for k in ks}
        steps = amb_b = amb_s = 0
        for ph in phases:
            A = float(bars["o"][0]) * math.exp(-ph * d)
            sk = skel(bars, A, d, order=order)
            steps += len(sk["sbar"])
            amb_b += sk["n_amb_bars"]
            amb_s += sk["n_amb_steps"]
            for k in ks:
                for v, cfg in variants.items():
                    ep = GL.walk(sk, k, bars, A, d, maker=cfg["maker"], slip=cfg["slip"], windows=windows,
                                 want_pos=want_pos)
                    fund = GL.funding_pnl(ep, bars) if want_pos else None
                    s = GL.period_sums(keys_all, ep, bars, key_fn, trim=cfg["trim"], fund=fund)
                    if acc[(v, k)] is None:
                        acc[(v, k)] = {nm: x / len(phases) for nm, x in s.items()}
                    else:
                        for nm, x in s.items():
                            acc[(v, k)][nm] = acc[(v, k)][nm] + x / len(phases)
        for v in variants:
            for k in ks:
                res[v][GL.cell_name(d, k)] = acc[(v, k)]
        diag["d%.2f%%" % (d * 100)] = dict(steps_per_phase=steps / len(phases),
                                           amb_bars_per_phase=amb_b / len(phases),
                                           amb_step_share=(amb_s / steps if steps else 0.0))
    return dict(keys=keys_all, cells=res, diag=diag)
