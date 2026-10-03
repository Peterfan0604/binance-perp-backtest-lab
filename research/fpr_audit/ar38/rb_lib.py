# -*- coding: utf-8 -*-
import numpy as np
from rb_common import *

FIX = 0.0007
COEF = 0.02


def l_candidates(P, skip=24, min_fd=1e6):
    fh, lh, qv = P["fh"], P["lh"], P["qv"]
    T = int(P["T"])
    out = []
    for j in range(len(fh)):
        a = int(fh[j])
        if a <= 0 or lh[j] < a + skip + 1:
            continue
        v = float(np.nansum(qv[a:a + 24, j]))
        if v >= min_fd:
            out.append((a + skip, j, v))
    t = np.array([x[0] for x in out], np.int64); j = np.array([x[1] for x in out], np.int64)
    fd = np.array([x[2] for x in out])
    return t, j, fd


def entry_max(P, block=168):
    T = int(P["T"]); lh = P["lh"]
    dead = lh < T - 24
    return np.where(dead, lh - 1 - block, lh - 1).astype(np.int64), dead


def keep_entry(P, t, j, block=168):
    em, _ = entry_max(P, block)
    return t <= em[j]


def simulate(P, t, j, d, H, wmode="cw", nmin=10, beta=None, fixed_w=None, cap=None):
    T = int(P["T"]); N = int(P["N"]); lh = P["lh"]
    R = P["retp"]; rg = P["rng"]
    t = np.asarray(t, np.int64); j = np.asarray(j, np.int64); d = np.asarray(d, float)
    b = np.minimum(t + int(H) - 1, lh[j] - 1)
    ok = b >= t
    t, j, d, b = t[ok], j[ok], d[ok], b[ok]
    beta = np.ones(len(t)) if beta is None else np.asarray(beta, float)[ok]
    E = len(t)
    n = np.zeros(T)
    for i in range(E):
        n[t[i]:b[i] + 1] += 1
    gross = np.zeros(T); cfix = np.zeros(T); crng = np.zeros(T); fund = np.zeros(T)
    bexp = np.zeros(T); netexp = np.zeros(T); gexp = np.zeros(T)
    fk = P["_fkeys"]; fr = P["_frates"]
    ev = []
    for i in range(E):
        rows = np.arange(t[i], b[i] + 1)
        r1 = np.nan_to_num(R[rows + 1, j[i]].astype(float))
        if wmode == "cw":
            w = d[i] / np.maximum(n[rows], nmin)
            stop_at = None
        else:
            w0 = d[i] / max(n[t[i]], nmin) if fixed_w is None else d[i] * fixed_w
            px = np.concatenate([[1.0], np.cumprod(1.0 + r1)])[:-1]
            w = w0 * px
            stop_at = None
            if cap is not None:
                pnl_cum = np.cumsum(w * r1)
                lossfrac = -pnl_cum / abs(w0)
                hit = np.nonzero(lossfrac >= cap)[0]
                if len(hit):
                    k = int(hit[0])
                    rows = rows[:k + 1]; r1 = r1[:k + 1]; w = w[:k + 1]
                    stop_at = int(rows[-1])
        g = w * r1
        gross[rows] += g
        turn = np.empty(len(rows))
        turn[0] = abs(w[0])
        if len(rows) > 1:
            turn[1:] = np.abs(w[1:] - w[:-1] * (1.0 + r1[:-1]))
        cfix[rows] += turn * FIX
        crng[rows] += turn * np.nan_to_num(rg[rows, j[i]].astype(float))
        xr = min(int(rows[-1]) + 1, T - 1)
        tx = abs(w[-1] * (1.0 + r1[-1]))
        cfix[xr] += tx * FIX
        crng[xr] += tx * float(np.nan_to_num(rg[xr, j[i]]))
        keys = (rows + 1) * N + j[i]
        pos = np.minimum(np.searchsorted(fk, keys), len(fk) - 1)
        rate = np.where(fk[pos] == keys, fr[pos], 0.0)
        f = -w * rate
        fund[rows] += f
        bexp[rows] += w * beta[i]
        netexp[rows] += w
        gexp[rows] += np.abs(w)
        ev.append(dict(t=int(t[i]), j=int(j[i]), d=float(d[i]), b=int(rows[-1]), gross=float(g.sum()), cost_fix=float((turn * FIX).sum() + tx * FIX),
                       cost_rng=float((turn * np.nan_to_num(rg[rows, j[i]].astype(float))).sum() + tx * float(np.nan_to_num(rg[xr, j[i]]))),
                       fund=float(f.sum()), w0=float(w[0]), stop=stop_at))
    return dict(gross=gross, cfix=cfix, crng=crng, fund=fund, bexp=bexp, netexp=netexp, gexp=gexp, n=n, ev=ev, t=t, j=j, d=d, b=b)


def prep_fund(P):
    T = int(P["T"]); N = int(P["N"])
    fbar = P["fund_h"].astype(np.int64) - 1
    ok = (fbar >= 0) & (fbar < T)
    keys = fbar[ok] * N + P["fund_j"][ok].astype(np.int64)
    o = np.argsort(keys, kind="stable")
    P["_fkeys"] = keys[o]; P["_frates"] = P["fund_r"][ok][o]
    P["_fiv_by_key"] = P["fund_iv"][ok][o]


def series_stats(P, sim, H, coef=COEF, s0=None, hedge_mode="std"):
    T = int(P["T"])
    if s0 is None:
        act = np.nonzero(sim["gexp"][:T - 1] > 0)[0]
        s0 = int(act[0])
    sl = slice(s0, T - 1)
    g = sim["gross"][sl]; net = g - sim["cfix"][sl] - coef * sim["crng"][sl]
    btcp, ewp, ewrp = P["btcp"], P["ewp"], P["ew_residp"]
    hedge = np.zeros(T)
    hedge[:-1] = sim["bexp"][:-1] * btcp[1:] + sim["netexp"][:-1] * ewrp[1:]
    h = hedge[sl]
    x1 = btcp[1:][sl.start:sl.stop]; x2 = ewp[1:][sl.start:sl.stop]
    out = dict(s0=s0, n=len(net), ann=float(net.mean() * ANN), ann_gross=float(g.mean() * ANN),
               ann_fund=float(sim["fund"][sl].mean() * ANN), ann_net_fund=float((net + sim["fund"][sl]).mean() * ANN),
               t=resid_t(net - h, [x1, x2], H), t_gross=resid_t(g - h, [x1, x2], H), t_plain=nw_t(net, H),
               sharpe=float(net.mean() / net.std(ddof=1) * np.sqrt(ANN)), maxdd=maxdd(net), maxdd_fund=maxdd(net + sim["fund"][sl]),
               gexp=float(sim["gexp"][sl].mean()))
    return out, net, sl
