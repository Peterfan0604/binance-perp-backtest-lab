#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os, json, math, time, hashlib, argparse, warnings
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from datetime import datetime, timezone
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hourly_panel as hp
from xs_lab import (nw_t, null_stats, threshold_interval, _atomic_write_text, _atomic_write_json, _atomic_write_df, _pct, _num, _yn)

ANN = 8760
FEE, SLIP, RANGE_COEF = 0.0005, 0.0002, 0.02
N_MIN = 10
RANK_LO, RANK_HI, MIN_QVOL_H = 21, 150, 100_000.0
LISTED_MIN_H = 14 * 24
UNIV_WIN_H, UNIV_MIN_OBS = 720, 240
SIG_WIN, SIG_MIN = 168, 100
VOLMED_WIN, VOL_MULT = 168, 3.0
BETA_WIN_H, BETA_MIN_H = 720, 240
L_SKIP, L_MIN_FIRSTDAY = 24, 1_000_000.0
ROT_MIN = 168
MIN_EVENTS = 100
DELIST_BLOCK_H = 168
VOL_MULT_ALT = (2.0, 5.0)
C8_T = 2.0
METHOD_VERSION = "hourly_lab-3"
PREREG = dict(n_runs=300, seed=777,
              panel_sha256="72c5c99658ce5d606cb50ab7045aeedadf628d5fa6db980437040dd287032bba")

FAMILIES = {
    "F": dict(grid=[dict(q=q, H=H) for q in (0.001, 0.002) for H in (8, 24, 72)], primary=dict(q=0.001, H=24), min_grid_pos=5,
              label="資金費極端(反向)"),
    "R": dict(grid=[dict(k=k, H=H) for k in (4.0, 6.0) for H in (4, 12, 24)], primary=dict(k=4.0, H=12), min_grid_pos=5,
              label="衝擊反轉"),
    "L": dict(grid=[dict(H=H) for H in (72, 168, 336)], primary=dict(H=168), min_grid_pos=3, label="新上市做空"),
}


def cfg_id(fam, p):
    if fam == "F":
        return "F_q%g_H%d" % (p["q"] * 100, p["H"])
    if fam == "R":
        return "R_k%g_H%d" % (p["k"], p["H"])
    return "L_H%d" % p["H"]


def all_configs(fams=None):
    return [dict(family=f, id=cfg_id(f, g), **g) for f, s in FAMILIES.items() if not fams or f in fams for g in s["grid"]]


def primary_configs(fams=None):
    return [dict(family=f, id=cfg_id(f, s["primary"]), **s["primary"]) for f, s in FAMILIES.items() if not fams or f in fams]


def _log(log, msg):
    if log:
        log(msg)


def fill_returns(opn, close, alive):
    o = np.asarray(opn, dtype=np.float32)
    c = np.asarray(close, dtype=np.float32)
    nxt = np.full(o.shape, np.nan, dtype=np.float32)
    nxt[:-1] = o[1:]
    lastbar = alive.copy()
    lastbar[:-1] &= ~alive[1:]
    nxt[lastbar] = c[lastbar]
    with np.errstate(divide="ignore", invalid="ignore"):
        rp = (nxt / o - 1.0).astype(np.float32)
    rp[~alive] = np.nan
    rp[~np.isfinite(rp)] = np.nan
    return rp


def prepare(panel, rank_lo=RANK_LO, rank_hi=RANK_HI, min_qvol=MIN_QVOL_H, log=None):
    t_start = time.time()
    close = np.asarray(panel["close"], dtype=np.float32)
    T, N = close.shape
    alive = np.asarray(panel["alive"], dtype=bool)
    fh = np.asarray(panel["first_hour"], dtype=np.int64)
    lh = np.asarray(panel["last_hour"], dtype=np.int64)
    ret = np.full((T, N), np.nan, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret[1:] = close[1:] / close[:-1] - 1.0
    ret[~alive] = np.nan
    ret[1:][~alive[:-1]] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        rng = ((np.asarray(panel["high"], dtype=np.float32) - np.asarray(panel["low"], dtype=np.float32)) / close).astype(np.float32)
    rng[~np.isfinite(rng)] = np.nan
    qvol = np.asarray(panel["qvol"], dtype=np.float32)
    opn = panel.get("open")
    if opn is None:
        opn = np.full((T, N), np.nan, dtype=np.float32)
        opn[1:] = close[:-1]
        opn[0] = close[0]
    retp = fill_returns(opn, close, alive)
    D = (T + 23) // 24
    _log(log, "  報酬 / 振幅(%.0f 秒)" % (time.time() - t_start))
    U = np.zeros((D, N), dtype=bool)
    rank_d = np.zeros((D, N), dtype=np.int16)
    for d in range(D):
        h = d * 24
        if h < UNIV_MIN_OBS:
            continue
        X = qvol[max(0, h - UNIV_WIN_H):h]
        cnt = np.isfinite(X).sum(axis=0)
        elig = (fh >= 0) & (fh <= h) & (lh >= h) & ((h - fh) >= LISTED_MIN_H) & (cnt >= UNIV_MIN_OBS)
        if not elig.any():
            continue
        m = np.full(N, np.nan, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m[elig] = np.nanmedian(X[:, elig], axis=0)
        ok = elig & np.isfinite(m)
        order = np.argsort(-np.where(ok, m, -np.inf), kind="stable")
        rank = np.empty(N, dtype=np.int64)
        rank[order] = np.arange(1, N + 1)
        rank = np.where(ok, rank, 0)
        rank_d[d] = np.minimum(rank, 32000)
        U[d] = ok & (rank >= rank_lo) & (rank <= rank_hi) & (m >= min_qvol)
    _log(log, "  universe(%.0f 秒;每日平均 %.0f 檔)" % (time.time() - t_start, U.sum(axis=1)[U.any(axis=1)].mean() if U.any() else 0))
    bi = int(panel["btc_index"])
    btc = ret[:, bi].astype(np.float64) if bi >= 0 else np.zeros(T)
    btc0 = np.nan_to_num(btc)
    btcp = np.nan_to_num(retp[:, bi].astype(np.float64)) if bi >= 0 else np.zeros(T)
    ew = np.zeros(T)
    ewp = np.zeros(T)
    nmem = np.zeros(T, dtype=np.int64)
    for d in range(D):
        mem = np.nonzero(U[d])[0]
        if len(mem) == 0:
            continue
        a, b = d * 24, min(T, d * 24 + 24)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ew[a:b] = np.nan_to_num(np.nanmean(ret[a:b][:, mem].astype(np.float64), axis=1))
            ewp[a:b] = np.nan_to_num(np.nanmean(retp[a:b][:, mem].astype(np.float64), axis=1))
        nmem[a:b] = len(mem)
    B = np.ones((D, N), dtype=np.float32)
    b_ew = np.zeros(D)
    for d in range(D):
        h = d * 24
        if h < BETA_MIN_H:
            continue
        lo = max(0, h - BETA_WIN_H)
        X = ret[lo:h].astype(np.float64)
        y = btc[lo:h]
        vy = np.isfinite(y)
        V = np.isfinite(X) & vy[:, None]
        n = V.sum(axis=0).astype(np.float64)
        Xc = np.where(V, X, 0.0)
        Y = np.where(V, np.where(vy, y, 0.0)[:, None], 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            sx, sy = Xc.sum(0), Y.sum(0)
            cov = (Xc * Y).sum(0) / n - sx * sy / (n * n)
            var = (Y * Y).sum(0) / n - (sy / n) ** 2
            beta = cov / var
        good = (n >= BETA_MIN_H) & np.isfinite(beta) & (var > 0)
        B[d] = np.where(good, beta, 1.0).astype(np.float32)
        e = ew[lo:h]
        ve = vy & (nmem[lo:h] > 0)
        if ve.sum() >= BETA_MIN_H:
            yy, ee = y[ve], e[ve]
            vv = yy.var()
            b_ew[d] = float(np.cov(ee, yy, ddof=0)[0, 1] / vv) if vv > 0 else 0.0
    ew_resid = ew - b_ew[np.arange(T) // 24] * btc0
    ew_residp = ewp - b_ew[np.arange(T) // 24] * btcp
    _log(log, "  beta / 等權(%.0f 秒)" % (time.time() - t_start))
    fbar = np.asarray(panel["fund_h"], dtype=np.int64) - 1
    fj = np.asarray(panel["fund_j"], dtype=np.int64)
    frate = np.asarray(panel["fund_rate"], dtype=np.float64)
    fiv = np.asarray(panel["fund_iv"], dtype=np.float64)
    okf = (fbar >= 0) & (fbar < T)
    keys = fbar[okf] * N + fj[okf]
    o = np.argsort(keys, kind="stable")
    fkeys, frates = keys[o], frate[okf][o]
    r8 = frate[okf] * 8.0 / np.maximum(fiv[okf], 1.0)
    s_all, j_all = fbar[okf], fj[okf]
    qmin = min(g["q"] for g in FAMILIES["F"]["grid"])
    mF = (np.abs(r8) >= qmin) & (s_all <= T - 2)
    s_c, j_c, r8_c = s_all[mF], j_all[mF], r8[mF]
    inU = U[s_c // 24, j_c] & np.isfinite(close[s_c, j_c]) & alive[s_c, j_c]
    candF = dict(t=s_c[inU], j=j_c[inU], r8=r8_c[inU])
    kmin = min(g["k"] for g in FAMILIES["R"]["grid"])
    tt_l, jj_l, zz_l, rr_l = [], [], [], []
    for c0 in range(0, N, 48):
        cols = np.arange(c0, min(N, c0 + 48))
        R = pd.DataFrame(ret[:, cols].astype(np.float64))
        sig = R.rolling(SIG_WIN, min_periods=SIG_MIN).std().shift(1).values
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.abs(R.values) / sig
        hit = np.isfinite(z) & (z >= kmin)
        ti, ci = np.nonzero(hit)
        tt_l.append(ti); jj_l.append(cols[ci]); zz_l.append(z[ti, ci]); rr_l.append(R.values[ti, ci])
    tR = np.concatenate(tt_l).astype(np.int64) if tt_l else np.zeros(0, dtype=np.int64)
    jR = np.concatenate(jj_l).astype(np.int64) if jj_l else np.zeros(0, dtype=np.int64)
    zR = np.concatenate(zz_l) if zz_l else np.zeros(0)
    rR = np.concatenate(rr_l) if rr_l else np.zeros(0)
    keepR = (tR <= T - 2) & (tR >= VOLMED_WIN) & U[tR // 24, jR]
    tR, jR, zR, rR = tR[keepR], jR[keepR], zR[keepR], rR[keepR]
    vr = np.full(len(tR), np.nan)
    for c0 in range(0, len(tR), 20000):
        sl = slice(c0, min(len(tR), c0 + 20000))
        idx = tR[sl][:, None] - np.arange(VOLMED_WIN, 0, -1)[None, :]
        W = qvol[idx, jR[sl][:, None]].astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(W, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            vr[sl] = qvol[tR[sl], jR[sl]] / med
    candR = dict(t=tR, j=jR, z=zR, ret=rR, vr=vr)
    tL, jL, fdv = [], [], []
    for j in range(N):
        a = int(fh[j])
        if a <= 0 or lh[j] < a + L_SKIP + 1:
            continue
        v = float(np.nansum(qvol[a:a + 24, j]))
        if v >= L_MIN_FIRSTDAY:
            tL.append(a + L_SKIP); jL.append(j); fdv.append(v)
    candL = dict(t=np.array(tL, dtype=np.int64), j=np.array(jL, dtype=np.int64), fdv=np.array(fdv))
    with np.errstate(invalid="ignore"):
        big = np.abs(ret[1:-1]) > 0.30
        rev = (np.sign(ret[2:]) == -np.sign(ret[1:-1])) & (np.abs(ret[2:]) > 0.5 * np.abs(ret[1:-1]) / (1.0 + ret[1:-1]))
    spikes = int((big & rev).sum())
    days_cat, days_off, days_len = [], np.zeros(N, dtype=np.int64), np.zeros(N, dtype=np.int64)
    off = 0
    for j in range(N):
        dj = np.nonzero(U[:, j])[0]
        days_off[j], days_len[j] = off, len(dj)
        days_cat.append(dj)
        off += len(dj)
    days_cat = np.concatenate(days_cat).astype(np.int64) if days_cat else np.zeros(0, dtype=np.int64)
    btc30 = np.full(T, np.nan)
    cb = np.asarray(panel["close"][:, bi], dtype=np.float64) if bi >= 0 else np.full(T, np.nan)
    btc30[720:] = cb[720:] / cb[:-720] - 1.0
    dead = lh < T - 24
    entry_max = np.where(dead, lh - 1 - DELIST_BLOCK_H, lh - 1).astype(np.int64)
    syms = [str(x) for x in panel["symbols"]]
    settled_bases = set()
    for x in syms:
        if "SETTLED" in x:
            b0 = x
            while b0.endswith("SETTLED"):
                b0 = b0[:-len("SETTLED")].rstrip("_")
            settled_bases.add(b0)
    relisted = np.array([x in settled_bases for x in syms], dtype=bool)
    _log(log, "  候選事件 F %d / R %d / L %d;尖刺 %d(%.0f 秒)" % (len(candF["t"]), len(candR["t"]), len(candL["t"]), spikes, time.time() - t_start))
    return dict(T=T, N=N, hours=np.asarray(panel["hours"]), symbols=np.array([str(s) for s in panel["symbols"]], dtype=object),
                ret=ret, retp=retp, rng=rng, close=close, qvol=qvol, alive=alive, first_hour=fh, last_hour=lh, U=U, rank_d=rank_d,
                btc=btc0, ew=ew, ew_resid=ew_resid, btcp=btcp, ewp=ewp, ew_residp=ew_residp, B=B, fkeys=fkeys, frates=frates,
                candF=candF, candR=candR, candL=candL, dead=dead, entry_max=entry_max, relisted=relisted,
                days_cat=days_cat, days_off=days_off, days_len=days_len, spikes=spikes, btc30=btc30,
                rank_lo=int(rank_lo), rank_hi=int(rank_hi))


def dedupe(t, j, d, H, last_hour, entry_max=None):
    t = np.asarray(t, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    d = np.asarray(d, dtype=np.int64)
    if len(t) == 0:
        return t, j, d
    o = np.lexsort((t, j))
    t, j, d = t[o], j[o], d[o]
    lhj = last_hour[j]
    emj = (last_hour - 1)[j] if entry_max is None else entry_max[j]
    keep = np.zeros(len(t), dtype=bool)
    pj, pb = -1, -(1 << 62)
    H = int(H)
    for i in range(len(t)):
        ji = j[i]
        if ji != pj:
            pj, pb = ji, -(1 << 62)
        ti = t[i]
        if ti > pb and ti <= emj[i]:
            keep[i] = True
            pb = min(ti + H - 1, lhj[i] - 1)
    return t[keep], j[keep], d[keep]


def events_for(prep, fam, p, vol_filter=True, delay=0, direction=None, vol_mult=VOL_MULT):
    if fam == "F":
        c = prep["candF"]
        m = np.abs(c["r8"]) >= p["q"]
        t, j, d = c["t"][m], c["j"][m], -np.sign(c["r8"][m]).astype(np.int64)
    elif fam == "R":
        c = prep["candR"]
        m = c["z"] >= p["k"]
        if vol_filter:
            m &= np.nan_to_num(c["vr"]) >= float(vol_mult)
        t, j, d = c["t"][m], c["j"][m], -np.sign(c["ret"][m]).astype(np.int64)
    else:
        c = prep["candL"]
        t, j, d = c["t"], c["j"], -np.ones(len(c["t"]), dtype=np.int64)
    if direction is not None:
        d = np.full(len(t), int(direction), dtype=np.int64)
    t = t + int(delay)
    ok = d != 0
    return dedupe(t[ok], j[ok], d[ok], p["H"], prep["last_hour"], prep.get("entry_max"))


def fund_lookup(prep, bars, jj):
    fk, fr = prep["fkeys"], prep["frates"]
    if len(fk) == 0:
        return np.zeros(len(bars))
    keys = bars.astype(np.int64) * prep["N"] + jj
    pos = np.minimum(np.searchsorted(fk, keys), len(fk) - 1)
    return np.where(fk[pos] == keys, fr[pos], 0.0)


def simulate(prep, t, j, d, H, fee=FEE, slip=SLIP):
    T, N = prep["T"], prep["N"]
    lh = prep["last_hour"]
    t = np.asarray(t, dtype=np.int64); j = np.asarray(j, dtype=np.int64); d = np.asarray(d, dtype=np.float64)
    b = np.minimum(t + int(H) - 1, lh[j] - 1)
    ok = b >= t
    t, j, d, b = t[ok], j[ok], d[ok], b[ok]
    E = len(t)
    if E == 0:
        return None
    lens = (b - t + 1).astype(np.int64)
    M = int(lens.sum())
    eid = np.repeat(np.arange(E), lens)
    starts = np.cumsum(lens) - lens
    offs = np.arange(M, dtype=np.int64) - np.repeat(starts, lens)
    rows = np.repeat(t, lens) + offs
    jj = np.repeat(j, lens)
    n = np.bincount(rows, minlength=T).astype(np.float64)
    w = np.repeat(d, lens) / np.maximum(n[rows], N_MIN)
    R = prep.get("retp", prep["ret"])
    rg = prep["rng"]
    rnext = np.nan_to_num(R[rows + 1, jj].astype(np.float64))
    gross = np.bincount(rows, weights=w * rnext, minlength=T)
    key = rows * N + jj
    uk, inv = np.unique(key, return_inverse=True)
    W = np.bincount(inv, weights=w)
    rk, ck = uk // N, uk % N
    o = np.lexsort((rk, ck))
    rk, ck, W = rk[o], ck[o], W[o]
    contig = np.zeros(len(rk), dtype=bool)
    contig[1:] = (ck[1:] == ck[:-1]) & (rk[1:] == rk[:-1] + 1)
    prevW = np.zeros(len(rk))
    ci = np.nonzero(contig)[0]
    prevW[ci] = W[ci - 1]
    rcur = np.nan_to_num(R[rk, ck].astype(np.float64))
    turn = np.abs(W - prevW * (1.0 + rcur))
    endrun = np.ones(len(rk), dtype=bool)
    endrun[:-1] = ~contig[1:]
    xr, xc = np.minimum(rk[endrun] + 1, T - 1), ck[endrun]
    rx = np.nan_to_num(R[xr, xc].astype(np.float64))
    tx = np.abs(W[endrun] * (1.0 + rx))
    rh = np.nan_to_num(rg[rk, ck].astype(np.float64))
    rxg = np.nan_to_num(rg[xr, xc].astype(np.float64))
    cost_fix = np.bincount(rk, weights=turn * (fee + slip), minlength=T) + np.bincount(xr, weights=tx * (fee + slip), minlength=T)
    cost_rng = np.bincount(rk, weights=turn * rh, minlength=T) + np.bincount(xr, weights=tx * rxg, minlength=T)
    fund = np.bincount(rows, weights=-w * fund_lookup(prep, rows + 1, jj), minlength=T)
    beta_e = prep["B"][t // 24, j].astype(np.float64)
    bexp = np.bincount(rows, weights=w * beta_e[eid], minlength=T)
    netexp = np.bincount(rows, weights=w, minlength=T)
    gexp = np.bincount(rows, weights=np.abs(w), minlength=T)
    bx = prep.get("btcp", prep["btc"])
    ex = prep.get("ew_residp", prep["ew_resid"])
    hedge = np.zeros(T)
    hedge[:-1] = bexp[:-1] * bx[1:] + netexp[:-1] * ex[1:]
    contrib = np.bincount(jj, weights=w * rnext, minlength=N)
    return dict(gross=gross, cost_fix=cost_fix, cost_rng=cost_rng, fund=fund, hedge=hedge, netexp=netexp, gexp=gexp, n=n, E=E, M=M,
                t=t, j=j, d=d, b=b, contrib=contrib)


def resid_t2(y, x1, x2, lag):
    y, x1, x2 = np.asarray(y, dtype=float), np.asarray(x1, dtype=float), np.asarray(x2, dtype=float)
    m = np.isfinite(y) & np.isfinite(x1) & np.isfinite(x2)
    if m.sum() < 100:
        return nw_t(y[np.isfinite(y)], lag)
    X = np.column_stack([np.ones(m.sum()), x1[m], x2[m]])
    try:
        bb, *_ = np.linalg.lstsq(X, y[m], rcond=None)
    except Exception:
        return nw_t(y[m], lag)
    return nw_t(y[m] - X[:, 1:] @ bb[1:], lag)


def alpha_of(y, x):
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    m = np.isfinite(y) & np.isfinite(x)
    if m.sum() < 100 or not (x[m].var() > 0):
        return float(np.nanmean(y) * ANN), 0.0
    b = float(np.cov(y[m], x[m], ddof=0)[0, 1] / x[m].var())
    return float((y[m] - b * x[m]).mean() * ANN), b


def max_drawdown(x):
    eq = np.cumprod(1.0 + np.asarray(x, dtype=float))
    peak = np.maximum.accumulate(eq)
    return float(np.max(1.0 - eq / peak)) if len(eq) else 0.0


def stat_from_sim(prep, sim, H, s0, coef=RANGE_COEF):
    T = prep["T"]
    sl = slice(int(s0), T - 1)
    x1, x2 = _factors(prep, sl)
    g = sim["gross"][sl]
    net = g - sim["cost_fix"][sl] - coef * sim["cost_rng"][sl]
    h = sim["hedge"][sl]
    return resid_t2(net - h, x1, x2, int(H)), resid_t2(g - h, x1, x2, int(H))


def _factors(prep, sl):
    bx = prep.get("btcp", prep["btc"])
    ex = prep.get("ewp", prep["ew"])
    return bx[1:][sl.start:sl.stop], ex[1:][sl.start:sl.stop]


def _years(prep, sl):
    hrs = prep["hours"][sl]
    return pd.to_datetime(hrs, unit="ms", utc=True).year.values


def evaluate(prep, fam, p, coef=RANGE_COEF, delay=0, vol_filter=True, direction=None, events=None, keep=None, with_series=False, s0=None,
             vol_mult=VOL_MULT):
    H = int(p["H"])
    if events is None:
        t, j, d = events_for(prep, fam, p, vol_filter=vol_filter, delay=delay, direction=direction, vol_mult=vol_mult)
    else:
        t, j, d = events
    if keep is not None:
        m = keep(t, j, d)
        t, j, d = t[m], j[m], d[m]
    out = dict(family=fam, id=cfg_id(fam, p), n_events=int(len(t)), **{k: p[k] for k in ("q", "k", "H") if k in p})
    sim = simulate(prep, t, j, d, H)
    if sim is None:
        out["active"] = False
        return out
    T = prep["T"]
    act = np.nonzero(sim["gexp"][:T - 1] > 0)[0]
    if s0 is None:
        s0 = int(act[0]) if len(act) else 0
    sl = slice(int(s0), T - 1)
    g = sim["gross"][sl]
    cf, cr = sim["cost_fix"][sl], sim["cost_rng"][sl]
    net = g - cf - coef * cr
    fund = sim["fund"][sl]
    x1, x2 = _factors(prep, sl)
    hdg = sim["hedge"][sl]
    n = len(net)
    half = n // 2
    sd = float(net.std(ddof=1)) if n > 2 else 0.0
    a_b, b_b = alpha_of(net, x1)
    a_e, b_e = alpha_of(net, x2)
    yrs = _years(prep, sl)
    by_year = {}
    for y in np.unique(yrs):
        mm = yrs == y
        by_year[int(y)] = dict(ann=float(net[mm].mean() * ANN), ann_fund=float((net[mm] + fund[mm]).mean() * ANN), t=float(nw_t(net[mm], H)),
                               n_events=int(((pd.to_datetime(prep["hours"][sim["t"]], unit="ms", utc=True).year.values) == y).sum()))
    out.update(active=True, s0=int(s0), n_hours=int(n), first=str(pd.to_datetime(prep["hours"][s0], unit="ms", utc=True))[:16],
               t_stat=resid_t2(net - hdg, x1, x2, H), t_gross=resid_t2(g - hdg, x1, x2, H), t_plain=float(nw_t(net, H)),
               ann_ret=float(net.mean() * ANN), ann_gross=float(g.mean() * ANN), ann_cost=float((cf + coef * cr).mean() * ANN),
               ann_cost_rng=float((coef * cr).mean() * ANN), ann_fund=float(fund.mean() * ANN), ann_net_fund=float((net + fund).mean() * ANN),
               ann_ret_cost2x=float((g - cf - 2 * coef * cr).mean() * ANN), ann_ret_cost3x=float((g - cf - 3 * coef * cr).mean() * ANN),
               ann_ret_fixedcost=float((g - cf).mean() * ANN),
               sharpe=float(net.mean() / sd * math.sqrt(ANN)) if sd > 0 else 0.0, ann_vol=float(sd * math.sqrt(ANN)), maxdd=max_drawdown(net),
               half1_ann=float(net[:half].mean() * ANN) if half > 0 else 0.0, half2_ann=float(net[half:].mean() * ANN) if half > 0 else 0.0,
               half_split=str(pd.to_datetime(prep["hours"][s0 + half], unit="ms", utc=True))[:10] if half > 0 else None,
               alpha_btc=a_b, beta_btc=b_b, alpha_ew=a_e, beta_ew=b_e,
               gross_exposure=float(sim["gexp"][sl].mean()), net_exposure=float(sim["netexp"][sl].mean()),
               in_market=float((sim["gexp"][sl] > 0).mean()), worst_hour=float(net.min()), best_hour=float(net.max()),
               by_year=by_year, n_long=int((sim["d"] > 0).sum()), n_short=int((sim["d"] < 0).sum()))
    if with_series:
        out.update(net_series=net, sim=sim, sl=sl)
    return out


def rotation_setup(prep, fam, t, j):
    t = np.asarray(t, dtype=np.int64); j = np.asarray(j, dtype=np.int64)
    if fam == "L":
        Lj = prep["last_hour"][j] - t
        return dict(kind="L", base=t, pos=np.zeros(len(t), dtype=np.int64), L=np.maximum(Lj, 0))
    day = t // 24
    off, ln = prep["days_off"][j], prep["days_len"][j]
    pos = np.full(len(t), -1, dtype=np.int64)
    dc = prep["days_cat"]
    for jj in np.unique(j):
        m = j == jj
        dj = dc[off[m][0]:off[m][0] + ln[m][0]]
        k = np.searchsorted(dj, day[m])
        k = np.minimum(k, max(len(dj) - 1, 0))
        good = (len(dj) > 0) & (dj[k] == day[m]) if len(dj) else np.zeros(m.sum(), dtype=bool)
        pos[np.nonzero(m)[0]] = np.where(good, k * 24 + t[m] % 24, -1)
    return dict(kind="U", pos=pos, L=ln * 24, off=off)


def rotate_events(prep, setup, t, j, d, u):
    t = np.asarray(t, dtype=np.int64)
    L = setup["L"]
    m = np.minimum(ROT_MIN, (L // 4) // 24 * 24)
    s = m + np.floor(float(u) * np.maximum(L - 2 * m + 1, 1)).astype(np.int64)
    s = np.maximum((s // 24) * 24, m)
    can = (m >= 24) & (L > 0) & (setup["pos"] >= 0)
    newpos = np.where(can, (setup["pos"] + s) % np.maximum(L, 1), setup["pos"])
    if setup["kind"] == "L":
        tn = np.where(can, setup["base"] + newpos, t)
    else:
        dc = prep["days_cat"]
        idx = np.clip(setup["off"] + newpos // 24, 0, max(len(dc) - 1, 0))
        tn = np.where(can, dc[idx] * 24 + newpos % 24, t) if len(dc) else t
    return tn, np.asarray(j), np.asarray(d)


def gross_id(cid):
    return cid + "#gross"


def run_null(prep, configs, n_runs, seed, start_index, log=None):
    rng = np.random.default_rng(int(seed))
    base, setups = {}, {}
    for c in configs:
        base[c["id"]] = events_for(prep, c["family"], c)
        setups[c["id"]] = rotation_setup(prep, c["family"], base[c["id"]][0], base[c["id"]][1])
    out = {}
    for c in configs:
        for k in ("@rot", "@flip"):
            out[c["id"] + k] = []
            out[gross_id(c["id"] + k)] = []
    t0 = time.time()
    for run in range(int(n_runs)):
        u = rng.random()
        for c in configs:
            t, j, d = base[c["id"]]
            H = int(c["H"])
            s0 = start_index[c["id"]]
            tr, jr, dr = rotate_events(prep, setups[c["id"]], t, j, d, u)
            tr, jr, dr = dedupe(tr, jr, dr, H, prep["last_hour"], prep.get("entry_max"))
            sim = simulate(prep, tr, jr, dr, H)
            nt, gt = stat_from_sim(prep, sim, H, s0) if sim is not None else (0.0, 0.0)
            out[c["id"] + "@rot"].append(nt); out[gross_id(c["id"] + "@rot")].append(gt)
            df = rng.choice(np.array([-1, 1], dtype=np.int64), size=len(d))
            sim = simulate(prep, t, j, df, H)
            nt, gt = stat_from_sim(prep, sim, H, s0) if sim is not None else (0.0, 0.0)
            out[c["id"] + "@flip"].append(nt); out[gross_id(c["id"] + "@flip")].append(gt)
        if log and ((run + 1) % 25 == 0 or run + 1 == n_runs):
            log("  null %d / %d(%.0f 秒)" % (run + 1, n_runs, time.time() - t0))
    return out


def null_center(stats, cid):
    st = stats[cid]
    g = stats.get(gross_id(cid))
    if g is None:
        return max(st["mean"], 0.0)
    return max(g["mean"], 0.0) + (st["mean"] - g["mean"])


def z_of(t, st, center):
    return float((t - center) / max(st.get("sd", 0.0), 1.0))


def max_z_threshold(null, ids, stats, pct=95.0):
    z = []
    for i in ids:
        g = stats[gross_id(i)]
        sd = float(g["sd"]) if g["sd"] > 0 else 1.0
        z.append((np.asarray(null[gross_id(i)], dtype=float) - max(float(g["mean"]), 0.0)) / sd)
    zmax = np.max(np.vstack(z), axis=0)
    return float(np.percentile(zmax, pct)), zmax


def threshold_floor(n_families, alpha=0.05):
    from statistics import NormalDist
    return NormalDist().inv_cdf(1.0 - alpha / max(1, int(n_families)))


def judge(real, null, fams, extra=None):
    prim = {f: cfg_id(f, FAMILIES[f]["primary"]) for f in fams}
    stats = null_stats(null, list(null.keys()))
    ids = [prim[f] + "@rot" for f in fams if real[prim[f]].get("active")]
    thr, zmax = max_z_threshold(null, ids, stats) if ids else (float("nan"), np.zeros(1))
    thr_raw = thr
    if ids:
        thr = max(thr, threshold_floor(len(ids)))
    out = {}
    for f in fams:
        spec = FAMILIES[f]
        r = real[prim[f]]
        grid_ids = [cfg_id(f, g) for g in spec["grid"]]
        grid_pos = sum(1 for g in grid_ids if real.get(g, {}).get("active") and real[g]["ann_ret"] > 0)
        if not r.get("active"):
            out[f] = dict(primary=prim[f], active=False, pass_prereg=False, grid_pos=grid_pos, grid_n=len(grid_ids), n_events=r.get("n_events", 0))
            continue
        cr, cf = prim[f] + "@rot", prim[f] + "@flip"
        gr = stats[gross_id(cr)]
        gf = stats[gross_id(cf)]
        zr = z_of(r["t_gross"], gr, max(gr["mean"], 0.0))
        zf = z_of(r["t_gross"], gf, max(gf["mean"], 0.0))
        enough = r["n_events"] >= MIN_EVENTS
        c1 = zr > thr and zf > thr
        c2 = r["half1_ann"] > 0 and r["half2_ann"] > 0
        c3 = grid_pos >= spec["min_grid_pos"]
        c4 = r["alpha_btc"] > 0 and r["alpha_ew"] > 0
        c5 = r["ann_ret_cost2x"] > 0
        ex_ = (extra or {}).get(f, {})
        c6 = True if f != "R" else bool(ex_.get("vol2_ann", -1.0) > 0 and ex_.get("vol5_ann", -1.0) > 0)
        c7 = r["ann_net_fund"] > 0
        c8 = True if f != "F" else bool((ex_.get("c8_t") or -99.0) > C8_T)
        out[f] = dict(primary=prim[f], active=True, enough=bool(enough), n_events=r["n_events"], z_rot=zr, z_flip=zf, threshold=thr,
                      c1_gate=bool(c1), c2_halves=bool(c2), c3_grid=bool(c3), c4_alpha=bool(c4), c5_cost2x=bool(c5), c6_volmult=bool(c6), c7_funding=bool(c7),
                      c8_increment=bool(c8), c8_t=ex_.get("c8_t"), c8_t_raw=ex_.get("c8_t_raw"),
                      grid_pos=int(grid_pos), grid_n=len(grid_ids), min_grid_pos=spec["min_grid_pos"],
                      null_rot_mean=stats[cr]["mean"], null_rot_sd=stats[cr]["sd"], null_rot_gross_mean=gr["mean"], null_rot_gross_sd=gr["sd"],
                      null_flip_gross_mean=gf["mean"], null_flip_gross_sd=gf["sd"],
                      null_flip_mean=stats[cf]["mean"], null_flip_sd=stats[cf]["sd"], null_flip_center=null_center(stats, cf),
                      pass_prereg=bool(enough and c1 and c2 and c3 and c4 and c5 and c6 and c7 and c8))
    for f in out:
        out[f]["threshold_raw"] = thr_raw
    return out, thr, zmax, stats


def f_increment_t(prep, t, j, d, H, control=True):
    T = prep["T"]
    R = prep.get("retp", prep["ret"])
    bx = prep.get("btcp", prep["btc"])
    t = np.asarray(t, dtype=np.int64); j = np.asarray(j, dtype=np.int64)
    if len(t) < 50:
        return None
    Bv = prep["B"][t // 24, j].astype(np.float64)
    y = np.zeros(len(t))
    for k in range(1, int(H) + 1):
        rr = np.minimum(t + k, T - 1)
        ok = (t + k) <= prep["last_hour"][j]
        y += np.where(ok, np.nan_to_num(R[rr, j].astype(np.float64)) - Bv * bx[rr], 0.0)
    cols = [np.ones(len(t)), np.asarray(d, dtype=np.float64)]
    if control:
        c = prep["close"]
        with np.errstate(divide="ignore", invalid="ignore"):
            r24 = c[t, j].astype(np.float64) / c[np.maximum(t - 24, 0), j].astype(np.float64) - 1.0
        ret = prep["ret"]
        idx = t[:, None] - np.arange(168, 0, -1)[None, :]
        idx = np.maximum(idx, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(ret[idx, j[:, None]].astype(np.float64), axis=1) * math.sqrt(24.0)
        cs = np.concatenate([[0.0], np.cumsum(prep["ew"])])
        ew24 = cs[t + 1] - cs[np.maximum(t - 23, 0)]
        with np.errstate(divide="ignore", invalid="ignore"):
            cols.append(-np.nan_to_num((r24 - ew24) / sd))
    X = np.column_stack(cols)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    X, y, cl = X[ok], y[ok], t[ok] // 24
    try:
        iXtX = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return None
    bb = iXtX @ (X.T @ y)
    e = y - X @ bb
    u = np.unique(cl, return_inverse=True)[1]
    G = np.zeros((u.max() + 1, X.shape[1]))
    np.add.at(G, u, X * e[:, None])
    V = iXtX @ (G.T @ G) @ iXtX
    return float(bb[1] / math.sqrt(V[1, 1])) if V[1, 1] > 0 else None


def event_curve(prep, t, j, d, H, pre=12):
    T = prep["T"]
    ks = np.arange(-pre, int(H) + 1)
    vals = []
    for k in ks:
        r = t + k
        ok = (r >= 1) & (r <= T - 1)
        x = prep["ret"][r[ok], j[ok]].astype(np.float64) * d[ok]
        vals.append(float(np.nanmean(x)) if ok.any() else float("nan"))
    vals = np.nan_to_num(np.array(vals))
    cum = np.cumsum(vals)
    base = cum[pre]
    return {int(k): float(c - base) for k, c in zip(ks, cum)}


def worst_events(prep, t, j, d, H, n=5):
    lh = prep["last_hour"]
    b = np.minimum(t + H, lh[j])
    c = prep["close"]
    with np.errstate(divide="ignore", invalid="ignore"):
        pnl = d * (c[b, j].astype(np.float64) / c[t, j].astype(np.float64) - 1.0)
    pnl = np.nan_to_num(pnl, nan=0.0)
    o = np.argsort(pnl)[:n]
    return [dict(symbol=str(prep["symbols"][j[i]]), time=str(pd.to_datetime(prep["hours"][t[i]], unit="ms", utc=True))[:16],
                 side="long" if d[i] > 0 else "short", ret=float(pnl[i])) for i in o]


def side_reports(prep, fam, p, real_primary):
    H = int(p["H"])
    out = {}
    for k in (1, 2, 4, 8):
        out["delay%d" % k] = evaluate(prep, fam, p, delay=k)
    t, j, d = events_for(prep, fam, p)
    T = prep["T"]
    if fam != "L":
        rk = prep["rank_d"][t // 24, j].astype(np.int64)
        lo, hi = prep["rank_lo"], prep["rank_hi"]
        span = (hi - lo + 1) / 3.0
        for name, a, b in (("liq_top", lo, lo + span), ("liq_mid", lo + span, lo + 2 * span), ("liq_low", lo + 2 * span, hi + 1)):
            out[name] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd, a=a, b=b, rk=rk: (rk >= a) & (rk < b))
    sim = real_primary.get("sim")
    if sim is not None:
        top = np.argsort(-sim["contrib"])[:5]
        out["ex_top5"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd, top=top: ~np.isin(jj, top))
        out["ex_top5"]["removed"] = [str(prep["symbols"][x]) for x in top]
    dead = prep["dead"]
    lh = prep["last_hour"]
    out["delisted_only"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd: dead[jj])
    out["alive_only"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd: ~dead[jj])
    out["ex_delist30"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd: ~(dead[jj] & (tt >= lh[jj] - 720)))
    fh = prep["first_hour"]
    yrs = pd.to_datetime(prep["hours"][np.minimum(t, T - 1)], unit="ms", utc=True).year.values
    out["years_2020_22"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd, yrs=yrs: yrs <= 2022)
    out["years_2023_26"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd, yrs=yrs: yrs >= 2023)
    if fam == "F":
        out["long_only"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd: dd > 0)
        out["short_only"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd: dd < 0)
        out["young_coins"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd: (tt - fh[jj]) < 90 * 24)
        out["older_coins"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd: (tt - fh[jj]) >= 90 * 24)
        out["c8_t"] = f_increment_t(prep, t, j, d, H, control=True)
        out["c8_t_raw"] = f_increment_t(prep, t, j, d, H, control=False)
    if fam == "R":
        shock = np.abs(np.nan_to_num(prep["ret"][t, j].astype(np.float64)))
        out["ex_shock30"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd, sh=shock: sh <= 0.30)
        for vm in VOL_MULT_ALT:
            out["vol%g" % vm] = evaluate(prep, fam, p, vol_mult=vm)
    if fam == "L":
        rl = prep["relisted"]
        out["ex_relisted"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd: ~rl[jj])
        cL = prep["candL"]
        for name, lag, HH in (("weeks2_4", 168, 504), ("months2_3", 720, 1440)):
            t2, j2, d2 = dedupe(cL["t"] + lag, cL["j"], -np.ones(len(cL["t"]), dtype=np.int64), HH, prep["last_hour"], prep.get("entry_max"))
            out[name] = evaluate(prep, fam, dict(H=HH), events=(t2, j2, d2))
    btc30 = prep["btc30"]
    out["btc_up"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd: np.nan_to_num(btc30[tt]) > 0)
    out["btc_down"] = evaluate(prep, fam, p, events=(t, j, d), keep=lambda tt, jj, dd: np.nan_to_num(btc30[tt]) <= 0)
    if fam == "L":
        out["long_control"] = evaluate(prep, fam, p, direction=+1)
    if fam == "R":
        out["no_volume_filter"] = evaluate(prep, fam, p, vol_filter=False)
    out["curve"] = event_curve(prep, t, j, d, H)
    out["worst"] = worst_events(prep, t, j, d, H)
    return out


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_hash():
    import xs_lab
    return "".join(_sha_file(os.path.abspath(m.__file__))[:32] for m in (sys.modules[__name__], hp, xs_lab))


def fingerprint(panel_sha, n_runs, seed, fams, univ):
    blob = json.dumps(dict(method=METHOD_VERSION, source=source_hash(), panel=panel_sha, n_runs=int(n_runs), seed=int(seed), fams=list(fams), univ=list(univ)),
                      sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def is_prereg(panel_sha, n_runs, seed):
    return bool(PREREG["panel_sha256"] and panel_sha == PREREG["panel_sha256"] and int(n_runs) == PREREG["n_runs"] and int(seed) == PREREG["seed"])


def _s(x):
    return "—" if not x or not x.get("active") else "%s(t %s,%d 件)" % (_pct(x["ann_ret"]), _num(x["t_stat"]), x["n_events"])


def render(ctx):
    fam, real, thr, iv = ctx["fam"], ctx["real"], ctx["threshold"], ctx["threshold_interval"]
    L = []
    L.append("# 小型幣永續小時級事件:資金費極端 / 衝擊反轉 / 新上市(G3)")
    L.append("")
    L.append("產生 %s;方法 %s;面板 sha256 `%s`;null %d 次(種子 %d);%s" % (
        ctx["generated_utc"], METHOD_VERSION, ctx["panel_sha"][:16] + "…", ctx["n_runs"], ctx["seed"],
        "**預先登記的正式設定**" if ctx["is_prereg"] else "**不是預先登記的正式設定(不算通過或未通過)**"))
    L.append("")
    L.append("面板:%d 小時(%s ~ %s)、%d 檔;universe 排名 %d ~ %d;候選事件 F %d / R %d / L %d;異常尖刺 %d 根" % (
        ctx["n_hours"], ctx["first_hour"], ctx["last_hour"], ctx["n_symbols"], ctx["rank_lo"], ctx["rank_hi"], ctx["candF"], ctx["candR"], ctx["candL"], ctx["spikes"]))
    L.append("")
    L.append("## 1. 主閘(主參數;門檻 z %.2f = max(p95 %.2f, Bonferroni 2.128),p95 抽樣區間 %.2f ~ %.2f)" % (
        thr, next(iter(fam.values())).get("threshold_raw", thr), iv[0], iv[1]))
    L.append("")
    L.append("| 家族 | 主參數 | 事件 | 價格淨年化(毛) | Sharpe | 扣市場後淨 t(毛 t) | z 旋轉 / 翻轉(都是毛對毛) | 兩半 | 格點為正 | alpha BTC / 等權 | 振幅成本 ×2 | 含資金費 | 判定 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f in ctx["fams"]:
        jg = fam[f]
        r = real[jg["primary"]]
        if not jg.get("active"):
            L.append("| `%s` | %s | %d | — | — | — | — | — | %d / %d | — | — | — | 無事件 |" % (f, jg["primary"], jg.get("n_events", 0), jg["grid_pos"], jg["grid_n"]))
            continue
        extra = ""
        if f == "R":
            extra = ";成交額 2 倍與 5 倍 %s" % _yn(jg["c6_volmult"])
        if f == "F":
            extra = ";c8 t %s(不控制 %s)%s" % (_num(jg.get("c8_t")), _num(jg.get("c8_t_raw")), _yn(jg["c8_increment"]))
        L.append("| `%s` | %s | %d | %s(%s) | %s | %s(%s) | **%.2f** %s / **%.2f** %s | %s / %s | %d / %d | %s / %s | %s | %s | %s%s |" % (
            f, jg["primary"], r["n_events"], _pct(r["ann_ret"]), _pct(r["ann_gross"]), _num(r["sharpe"]), _num(r["t_stat"]), _num(r["t_gross"]),
            jg["z_rot"], _yn(jg["z_rot"] > thr), jg["z_flip"], _yn(jg["z_flip"] > thr), _pct(r["half1_ann"]), _pct(r["half2_ann"]),
            jg["grid_pos"], jg["grid_n"], _pct(r["alpha_btc"]), _pct(r["alpha_ew"]), _pct(r["ann_ret_cost2x"]), _pct(r["ann_net_fund"]),
            ("**通過**" if jg["pass_prereg"] else ("樣本不足" if not jg["enough"] else "未通過")), extra))
    L.append("")
    L.append("條件:1 旋轉(時機)與翻轉(方向)兩個 null 的 z(扣成本前)都 > 門檻(p95 與 Bonferroni 2.128 取大);2 兩半皆正;3 格點 ≥ 75%(F / R 5 / 6、L 3 / 3)為正;"
             "4 對 BTC 與 universe 等權的 alpha 皆正;5 振幅滑價係數加倍仍正;6(R)成交額門檻 2 倍與 5 倍都正;7 含資金費仍正;"
             "8(F)控制事件前 24 小時(去共同成分)報酬後,資金費方向的事件層 t > 2。價格報酬為主統計量;成交 = 下一根開盤;z 的 null sd 低於 1 以 1 計。")
    L.append("")
    L.append("## 2. 格點")
    L.append("")
    L.append("| 設定 | 事件 | 價格淨年化 | 毛 | 成本(振幅部分) | 資金費 | Sharpe | 扣市場後 t | 最大回撤 | 曝險 / 淨曝險 | 在場 | 多 / 空 | 固定成本版 | 成本 ×3 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in ctx["configs"]:
        r = real[c["id"]]
        if not r.get("active"):
            L.append("| `%s` | %d | 無事件 |" % (c["id"], r.get("n_events", 0)))
            continue
        L.append("| `%s` | %d | %s | %s | %s(%s) | %s | %s | %s | %s | %.2f / %+.2f | %.0f%% | %d / %d | %s | %s |" % (
            c["id"], r["n_events"], _pct(r["ann_ret"]), _pct(r["ann_gross"]), _pct(-r["ann_cost"]), _pct(-r["ann_cost_rng"]), _pct(r["ann_fund"]),
            _num(r["sharpe"]), _num(r["t_stat"]), _pct(r["maxdd"], sign=False), r["gross_exposure"], r["net_exposure"], 100 * r["in_market"],
            r["n_long"], r["n_short"], _pct(r["ann_ret_fixedcost"]), _pct(r["ann_ret_cost3x"])))
    L.append("")
    L.append("## 3. 只報告、不進閘(主參數)")
    L.append("")
    rows = [("delay1", "延後 1 根"), ("delay2", "延後 2 根"), ("delay4", "延後 4 根"), ("delay8", "延後 8 根"), ("liq_top", "流動性前三分之一"),
            ("liq_mid", "中三分之一"), ("liq_low", "後三分之一"), ("ex_top5", "拿掉貢獻最大 5 檔"), ("delisted_only", "只算已下市的幣"),
            ("alive_only", "只算現在還在的幣"), ("ex_delist30", "拿掉下市前 30 天"), ("years_2020_22", "2020 ~ 2022"), ("years_2023_26", "2023 ~ 2026"),
            ("btc_up", "BTC 30 日上漲時"), ("btc_down", "BTC 30 日下跌時"),
            ("long_only", "只做多(F)"), ("short_only", "只做空(F)"), ("young_coins", "上市未滿 90 天的幣(F)"), ("older_coins", "上市滿 90 天(F)"),
            ("ex_shock30", "拿掉 |衝擊| > 30%(R)"), ("vol2", "成交額 2 倍(R)"), ("vol5", "成交額 5 倍(R)"), ("no_volume_filter", "無成交額條件(R)"),
            ("long_control", "做多對照(L)"), ("ex_relisted", "拿掉重新上市的名字(L)"), ("weeks2_4", "第 2 ~ 4 週做空(L,H 504)"),
            ("months2_3", "第 2 ~ 3 個月做空(L,H 1440)")]
    L.append("| 項目 | " + " | ".join("`%s`" % f for f in ctx["fams"]) + " |")
    L.append("|---|" + "---|" * len(ctx["fams"]))
    for key, name in rows:
        cells = []
        for f in ctx["fams"]:
            x = (ctx["side"].get(f) or {}).get(key)
            cells.append(_s(x) if isinstance(x, dict) else "—")
        if any(c != "—" for c in cells):
            L.append("| %s | %s |" % (name, " | ".join(cells)))
    for f in ctx["fams"]:
        x = (ctx["side"].get(f) or {}).get("ex_top5")
        if isinstance(x, dict) and x.get("removed"):
            L.append("")
            L.append("- `%s` 貢獻最大 5 檔:%s" % (f, ", ".join(x["removed"])))
    L.append("")
    L.append("### 事件時間曲線(帶方向的平均累積價格報酬,以事件那一根收盤為 0;正 = 往策略方向走)")
    L.append("")
    for f in ctx["fams"]:
        cv = (ctx["side"].get(f) or {}).get("curve") or {}
        if cv:
            H = int(FAMILIES[f]["primary"]["H"])
            pts = [-12, -4, -1, 0, 1, 2, 4, 8, H // 2, H]
            L.append("- `%s`:" % f + ";".join("%+d → %s" % (k, _pct(cv.get(k), d=2)) for k in pts if k in cv))
    L.append("")
    L.append("### 逐年(主參數,價格淨年化 / 含資金費)")
    L.append("")
    years = sorted({y for f in ctx["fams"] if real[fam[f]["primary"]].get("active") for y in real[fam[f]["primary"]]["by_year"]})
    L.append("| 年 | " + " | ".join("`%s`" % f for f in ctx["fams"]) + " |")
    L.append("|---|" + "---|" * len(ctx["fams"]))
    for y in years:
        cells = []
        for f in ctx["fams"]:
            by = real[fam[f]["primary"]].get("by_year") or {}
            cells.append(("%s / %s(t %.1f,%d 件)" % (_pct(by[y]["ann"]), _pct(by[y]["ann_fund"]), by[y]["t"], by[y]["n_events"])) if y in by else "—")
        L.append("| %d | %s |" % (y, " | ".join(cells)))
    L.append("")
    L.append("### 最差 5 個事件(價格,持有期間)")
    L.append("")
    for f in ctx["fams"]:
        w = (ctx["side"].get(f) or {}).get("worst") or []
        if w:
            L.append("- `%s`:" % f + ";".join("%s %s %s %s" % (x["symbol"], x["time"], x["side"], _pct(x["ret"])) for x in w))
    L.append("")
    L.append("## 4. 說明")
    L.append("")
    L.append("- 主統計量是價格報酬(方向預測);資金費另計,進條件 7。null:逐幣時間旋轉(整日倍數、至少 168 小時)與方向翻轉,各 %d 次,都扣成本前比(成本只進條件 2 / 3 / 5 / 7)。" % ctx["n_runs"])
    L.append("- 成交 = 事件那一根之後的下一根開盤;成本 = 0.05% + 0.02% + 2% × 決策那一根的振幅,每邊;換手以每根 × 每幣的淨權重計。已下市的幣最後 168 小時不開新部位。")
    L.append("- 小時 K 線收盤價當成交價;爆倉那一根的真實可成交價比收盤差,振幅滑價是估計(預先登記 §6)。")
    return "\n".join(L) + "\n"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if k not in ("sim", "net_series", "sl")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def run(out_dir, n_runs, seed, report_only=False, panel=None, meta=None, log=print, rank_lo=RANK_LO, rank_hi=RANK_HI, min_qvol=MIN_QVOL_H):
    if panel is None:
        panel = hp.load_panel()
        meta = hp.load_meta()
    panel_sha = meta["sha256"]
    log("準備面板…")
    prep = prepare(panel, rank_lo=rank_lo, rank_hi=rank_hi, min_qvol=min_qvol, log=log)
    panel = None
    fams = list(FAMILIES)
    configs = all_configs(fams)
    prims = primary_configs(fams)
    real = {}
    t0 = time.time()
    for c in configs:
        real[c["id"]] = evaluate(prep, c["family"], c, with_series=c in prims or any(c["id"] == pc["id"] for pc in prims))
    log("真實策略 %d 組(%.0f 秒)" % (len(configs), time.time() - t0))
    start_index = {c["id"]: real[c["id"]].get("s0", 0) for c in prims}
    fp = fingerprint(panel_sha, n_runs, seed, fams, (rank_lo, rank_hi, min_qvol))
    os.makedirs(out_dir, exist_ok=True)
    null_path = os.path.join(out_dir, "null.json")
    null = None
    if report_only and os.path.exists(null_path):
        with open(null_path, encoding="utf-8") as f:
            nj = json.load(f)
        if nj.get("fingerprint") == fp:
            null = nj["t"]
            log("沿用既有 null")
    if null is None:
        null = run_null(prep, prims, n_runs, seed, start_index, log=log)
        _atomic_write_json(null_path, dict(fingerprint=fp, method=METHOD_VERSION, n_runs=int(n_runs), seed=int(seed), t=null,
                                           start_index={k: int(v) for k, v in start_index.items()}))
    side = {}
    for f in fams:
        p = FAMILIES[f]["primary"]
        side[f] = side_reports(prep, f, p, real[cfg_id(f, p)])
    def _ann(x):
        return x.get("ann_ret", -1.0) if isinstance(x, dict) and x.get("active") else -1.0
    extra = {"R": dict(vol2_ann=_ann(side["R"].get("vol2")), vol5_ann=_ann(side["R"].get("vol5"))),
             "F": dict(c8_t=side["F"].get("c8_t"), c8_t_raw=side["F"].get("c8_t_raw"))}
    fam, thr, zmax, stats = judge(real, null, fams, extra=extra)
    iv = threshold_interval(zmax)
    hrs = prep["hours"]
    ctx = dict(generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), panel_sha=panel_sha, n_runs=int(n_runs), seed=int(seed),
               is_prereg=is_prereg(panel_sha, n_runs, seed), n_hours=int(prep["T"]), n_symbols=int(prep["N"]),
               first_hour=str(pd.to_datetime(hrs[0], unit="ms", utc=True))[:16], last_hour=str(pd.to_datetime(hrs[-1], unit="ms", utc=True))[:16],
               rank_lo=prep["rank_lo"], rank_hi=prep["rank_hi"], candF=int(len(prep["candF"]["t"])), candR=int(len(prep["candR"]["t"])),
               candL=int(len(prep["candL"]["t"])), spikes=int(prep["spikes"]), fams=fams, fam=fam, real=real, threshold=thr, threshold_interval=iv,
               configs=configs, side=side, fingerprint=fp)
    text = render(ctx)
    _atomic_write_text(os.path.join(out_dir, "report.md"), text)
    res = dict(ctx)
    res["null_stats"] = stats
    _atomic_write_json(os.path.join(out_dir, "results.json"), _jsonable(res))
    frames = []
    for c in prims:
        r = real[c["id"]]
        if r.get("active"):
            sl = r["sl"]
            frames.append(pd.DataFrame({"hour": hrs[sl.start:sl.stop], c["family"]: r["net_series"]}).set_index("hour"))
    if frames:
        _atomic_write_df(os.path.join(out_dir, "hourly_primary.csv"), pd.concat(frames, axis=1).reset_index())
    log(text.split("\n## 2.")[0])
    return ctx


def syn_panel(T=6000, N=70, seed=1, f_edge=0.0, r_edge=0.0, l_edge=0.0, n_new=25, n_dead=8, shock_p=0.0015, fund_mom=0.06, beta_sd=0.3):
    rng = np.random.default_rng(seed)
    hours = 1577836800000 + np.arange(T, dtype=np.int64) * hp.HOUR_MS
    lv = np.zeros(T)
    for t in range(1, T):
        lv[t] = 0.98 * lv[t - 1] + 0.2 * rng.normal()
    vol_t = np.exp(0.5 * lv - 0.5 * 0.5 * lv.var())
    btc = 0.006 * vol_t * rng.standard_t(4, T) / math.sqrt(2.0)
    beta = 1.0 + rng.normal(0, beta_sd, N)
    beta[0] = 1.0
    sig = 0.008 + 0.02 * rng.random(N)
    eps = rng.standard_t(4, (T, N)) / math.sqrt(2.0) * sig[None, :] * vol_t[:, None]
    eps[:, 0] = 0.0
    shock = (rng.random((T, N)) < shock_p) * rng.choice([-1, 1], size=(T, N)) * (5 + 5 * rng.random((T, N))) * sig[None, :]
    shock[:, 0] = 0.0
    r = beta[None, :] * btc[:, None] + eps + shock
    first = np.zeros(N, dtype=np.int64)
    last = np.full(N, T - 1, dtype=np.int64)
    new_idx = rng.choice(np.arange(1, N), size=n_new, replace=False)
    first[new_idx] = rng.integers(800, T - 900, n_new)
    dead_idx = rng.choice(np.setdiff1d(np.arange(1, N), new_idx), size=n_dead, replace=False)
    last[dead_idx] = rng.integers(T // 2, T - 200, n_dead)
    fund_h, fund_j, fund_rate = [], [], []
    for j in range(1, N):
        for k in range(int(first[j]) + 24, int(last[j]), 8):
            past = r[k - 24:k, j].sum()
            rate = 0.0001 + fund_mom * past + 0.0004 * rng.normal()
            fund_h.append(k); fund_j.append(j); fund_rate.append(rate)
    fund_h, fund_j, fund_rate = np.array(fund_h, dtype=np.int64), np.array(fund_j, dtype=np.int64), np.array(fund_rate)
    if f_edge:
        m = np.abs(fund_rate) >= 0.001
        for k, j, rt in zip(fund_h[m], fund_j[m], fund_rate[m]):
            a, b = k, min(k + 24, T)
            r[a:b, j] += -np.sign(rt) * f_edge / 24.0
    if r_edge:
        tt, jj = np.nonzero(shock != 0)
        for t, j in zip(tt, jj):
            a, b = t + 1, min(t + 13, T)
            r[a:b, j] += -r_edge * shock[t, j] / 12.0
    if l_edge:
        for j in new_idx:
            a = int(first[j]) + 25
            b = min(a + 168, T)
            r[a:b, j] += -l_edge / 168.0
    r = np.clip(r, -0.9, 3.0)
    close = np.full((T, N), np.nan)
    alive = np.zeros((T, N), dtype=bool)
    for j in range(N):
        a, b = int(first[j]), int(last[j])
        close[a:b + 1, j] = 50.0 * np.cumprod(1.0 + r[a:b + 1, j])
        alive[a:b + 1, j] = True
    amp = np.abs(rng.normal(0, 1, (T, N))) * sig[None, :] * vol_t[:, None] + np.abs(r)
    high = close * (1.0 + 0.6 * amp)
    low = close * (1.0 - 0.4 * amp)
    base = np.exp(rng.normal(13.0, 1.0, N))
    qv = base[None, :] * (1.0 + 4.0 * np.abs(eps + shock) / sig[None, :]) * np.exp(rng.normal(0, 0.3, (T, N)))
    qv[~alive] = np.nan
    qv[np.arange(T)[:, None] < first[None, :] + 24] *= 3.0
    opn = np.full((T, N), np.nan)
    opn[1:] = close[:-1]
    for j in range(N):
        opn[int(first[j]), j] = close[int(first[j]), j] / (1.0 + r[int(first[j]), j])
    opn[~alive] = np.nan
    panel = dict(hours=hours, symbols=np.array(["BTCUSDT"] + ["S%02dUSDT" % j for j in range(1, N)], dtype=object),
                 close=close.astype(np.float32), open=opn.astype(np.float32), high=high.astype(np.float32), low=low.astype(np.float32), qvol=qv.astype(np.float32),
                 taker=(qv * 0.5).astype(np.float32), alive=alive, first_hour=first, last_hour=last,
                 fund_h=fund_h, fund_j=fund_j, fund_rate=fund_rate, fund_iv=np.full(len(fund_h), 8.0), btc_index=0)
    meta = dict(sha256=hp.panel_hash(panel))
    return panel, meta


SYN_UNIV = dict(rank_lo=6, rank_hi=60, min_qvol=0.0)


def selftest():
    fails = []
    n_total = [0]

    def check(name, cond):
        n_total[0] += 1
        print(("  ok   " if cond else "  FAIL ") + name)
        if not cond:
            fails.append(name)

    T, N = 40, 3
    close = np.ones((T, N), dtype=np.float32)
    close[:, 1] = 100.0 * np.cumprod(np.r_[1.0, np.full(T - 1, 1.01)])
    close[:, 2] = 50.0
    rng = np.full((T, N), 0.02, dtype=np.float32)
    alive = np.ones((T, N), dtype=bool)
    lh = np.full(N, T - 1, dtype=np.int64)
    ret = np.full((T, N), np.nan, dtype=np.float32)
    ret[1:] = close[1:] / close[:-1] - 1.0
    prep0 = dict(T=T, N=N, ret=ret, rng=rng, close=close, last_hour=lh, first_hour=np.zeros(N, dtype=np.int64), B=np.ones((2, N), dtype=np.float32),
                 btc=np.zeros(T), ew=np.zeros(T), ew_resid=np.zeros(T), fkeys=np.array([12 * N + 1], dtype=np.int64), frates=np.array([0.001]),
                 hours=1577836800000 + np.arange(T) * hp.HOUR_MS)
    sim = simulate(prep0, np.array([5]), np.array([1]), np.array([-1]), 4)
    r6, r9 = float(ret[6, 1]), float(ret[9, 1])
    check("權重 1/max(n,10)、W[r] 吃第 r+1 根", abs(sim["gross"][5] - (-0.1 * r6)) < 1e-12 and abs(sim["gross"][8] - (-0.1 * r9)) < 1e-12
          and sim["gross"][4] == 0 and sim["gross"][9] == 0)
    ok_cost = (abs(sim["cost_fix"][5] - 0.1 * 0.0007) < 1e-12 and abs(sim["cost_fix"][6] - 0.1 * r6 * 0.0007) < 1e-12
               and abs(sim["cost_fix"][9] - 0.1 * (1 + r9) * 0.0007) < 1e-12 and abs(sim["cost_rng"][5] - 0.1 * float(np.float32(0.02))) < 1e-9)
    check("成本:進場 / 持有漂移 / 出場的換手 × (固定 + 振幅)", ok_cost)
    sim2 = simulate(prep0, np.array([10]), np.array([1]), np.array([-1]), 4)
    check("資金費:第 12 根的結算由 W[11] 支付,空單收 +0.1 × 0.1%", abs(sim2["fund"][11] - 0.1 * 0.001) < 1e-12 and sim2["fund"][10] == 0 and sim2["fund"][12] == 0)
    sim3 = simulate(prep0, np.array([12]), np.array([1]), np.array([-1]), 4)
    check("F 慣例:在第 12 根收盤(結算之後)進場的部位不付第 12 根那一次", float(np.abs(sim3["fund"]).sum()) == 0.0)
    prep0["last_hour"] = np.array([T - 1, 20, T - 1], dtype=np.int64)
    sim4 = simulate(prep0, np.array([17]), np.array([1]), np.array([1]), 10)
    check("持倉中下市:決策列只到最後一根 − 1、出場在最後一根", sim4["b"][0] == 19 and sim4["gross"][19] != 0 and sim4["gross"][20] == 0 and sim4["cost_fix"][20] > 0)
    prep0["last_hour"] = lh
    sim_c = simulate(prep0, np.array([5, 9]), np.array([1, 1]), np.array([-1, -1]), 4)
    check("P5:同幣同方向接續不重複收出場 + 進場(第 9 根換手 = 0.1 × r9)", abs(sim_c["cost_fix"][9] - 0.1 * r9 * 0.0007) < 1e-12
          and abs(sim_c["cost_fix"][13] - 0.1 * (1 + float(ret[13, 1])) * 0.0007) < 1e-12)
    sim_o = simulate(prep0, np.array([5, 9]), np.array([1, 1]), np.array([-1, 1]), 4)
    check("P5:同幣反向接續 → 第 9 根換手 = |0.1 − (−0.1)(1 + r9)|", abs(sim_o["cost_fix"][9] - abs(0.1 + 0.1 * (1 + r9)) * 0.0007) < 1e-12)
    t_, j_, d_ = dedupe(np.array([10, 30]), np.array([1, 1]), np.array([1, 1]), 4, np.full(3, T - 1), entry_max=np.array([T - 2, 20, T - 2]))
    check("下市公告:進場列 > entry_max 的事件不開", list(t_) == [10])
    o_ = np.array([[10.0], [11.0], [12.1], [13.0]], dtype=np.float32)
    c_ = np.array([[10.5], [12.0], [12.5], [13.5]], dtype=np.float32)
    rp_ = fill_returns(o_, c_, np.ones((4, 1), dtype=bool))
    check("P1:retp = open[k+1]/open[k] − 1;最後一根 close/open − 1", abs(rp_[0, 0] - 0.1) < 1e-6 and abs(rp_[3, 0] - (13.5 / 13.0 - 1)) < 1e-6)
    sim5 = simulate(prep0, np.array([5] * 3), np.array([0, 1, 2]), np.array([1, 1, 1]), 2)
    check("三個事件同時:各 1/10(n < 10)", abs(sim5["netexp"][5] - 0.3) < 1e-12)
    tt = np.arange(12)
    sim6 = simulate(dict(prep0, N=12, ret=np.zeros((T, 12), np.float32), rng=np.zeros((T, 12), np.float32), close=np.ones((T, 12), np.float32),
                         last_hour=np.full(12, T - 1), B=np.ones((2, 12), np.float32), fkeys=np.zeros(0, dtype=np.int64), frates=np.zeros(0)),
                    np.full(12, 3), tt, np.ones(12, dtype=np.int64), 2)
    check("十二個事件同時:各 1/12、總曝險 1", abs(sim6["netexp"][3] - 1.0) < 1e-12)
    t_, j_, d_ = dedupe(np.array([5, 7, 9, 30]), np.array([1, 1, 1, 1]), np.array([1, -1, 1, 1]), 4, np.full(3, T - 1))
    check("去重:持倉中(5..8)的 7 跳過、9 保留", list(t_) == [5, 9, 30])
    t_, j_, d_ = dedupe(np.array([38, 39]), np.array([0, 0]), np.array([1, 1]), 4, np.full(3, T - 1))
    check("去重:進場列必須 ≤ 最後一根 − 1", list(t_) == [38])
    panel, meta = syn_panel(T=5000, N=70, seed=3)
    prep = prepare(panel, **SYN_UNIV)
    check("prepare:universe 有成員、候選事件 F / R / L 都有", prep["U"].sum() > 0 and len(prep["candF"]["t"]) > 50 and len(prep["candR"]["t"]) > 50 and len(prep["candL"]["t"]) > 5)
    a_, b_ = prep["ret"][2:-2], prep["retp"][2:-2]
    mm_ = np.isfinite(a_) & np.isfinite(b_)
    check("P1:開盤 = 前一根收盤的面板,成交報酬 = 收盤報酬", np.allclose(a_[mm_], b_[mm_], atol=1e-5))
    dd_ = prep["dead"]
    check("下市公告:已下市幣的 entry_max = 最後一根 − 169", (prep["entry_max"][dd_] == prep["last_hour"][dd_] - 1 - DELIST_BLOCK_H).all() and dd_.sum() > 0)
    p2 = dict(panel)
    q2 = panel["qvol"].copy()
    q2[3000:] *= 50.0
    p2["qvol"] = q2
    prep2 = prepare(p2, **SYN_UNIV)
    check("universe 只用過去(竄改第 3000 根以後的成交額,第 124 天以前的 universe 不變)", np.array_equal(prep["U"][:124], prep2["U"][:124]))
    c = prep["candR"]
    check("R 候選:z ≥ 4、在 universe、成交額比有限", (c["z"] >= 4).all() and prep["U"][c["t"] // 24, c["j"]].all() and np.isfinite(c["vr"]).mean() > 0.9)
    cL = prep["candL"]
    check("L 候選:決策列 = 上市 + 24、第一天量 ≥ 100 萬", (cL["t"] == panel["first_hour"][cL["j"]] + 24).all() and (cL["fdv"] >= 1e6).all())
    cF = prep["candF"]
    check("F 候選:決策列 = 結算 − 1、|r8| ≥ 0.1%", np.isin(cF["t"] + 1, panel["fund_h"]).all() and (np.abs(cF["r8"]) >= 0.001).all())
    for fam in ("F", "R"):
        p = FAMILIES[fam]["primary"]
        t, j, d = events_for(prep, fam, p)
        st = rotation_setup(prep, fam, t, j)
        tr, jr, dr = rotate_events(prep, st, t, j, d, 0.37)
        moved = tr != t
        ok_h = (tr % 24 == t % 24).all()
        ok_u = prep["U"][tr // 24, jr].all()
        ok_gap = (np.abs(tr[moved] - t[moved]) >= 24).all()
        check("%s 旋轉:保留一天中的小時、落在 universe 日、多數事件移動" % fam, ok_h and ok_u and ok_gap and moved.mean() > 0.8)
    t, j, d = events_for(prep, "L", FAMILIES["L"]["primary"])
    st = rotation_setup(prep, "L", t, j)
    tr, jr, dr = rotate_events(prep, st, t, j, d, 0.5)
    check("L 旋轉:往後至少 168 小時、保留小時、仍在存活期間", ((tr - t)[tr != t] >= 168).all() and (tr % 24 == t % 24).all() and (tr <= prep["last_hour"][j] - 1).all())
    res0 = {f: evaluate(prep, f, FAMILIES[f]["primary"]) for f in FAMILIES}
    check("無優勢世界:F / R / L 扣成本前 |t| < 2.5、扣成本後為負(成本真的有扣)",
          all(abs(res0[f]["t_gross"]) < 2.5 and res0[f]["ann_ret"] < res0[f]["ann_gross"] for f in FAMILIES if res0[f].get("active")))
    pe, me = syn_panel(T=5000, N=90, seed=3, f_edge=0.03, r_edge=0.5, l_edge=0.25, n_new=50)
    prepe = prepare(pe, **SYN_UNIV)
    rese = {f: evaluate(prepe, f, FAMILIES[f]["primary"]) for f in FAMILIES}
    check("有優勢世界:F / R / L 的 t > 3", all(rese[f]["t_stat"] > 3.0 for f in FAMILIES))
    tf, jf, df_ = events_for(prepe, "F", FAMILIES["F"]["primary"])
    c8e = f_increment_t(prepe, tf, jf, df_, 24)
    t0f, j0f, d0f = events_for(prep, "F", FAMILIES["F"]["primary"])
    c80 = f_increment_t(prep, t0f, j0f, d0f, 24)
    check("P4:F 植入資金費優勢 c8 t > 2;無優勢世界 |t| < 2.5", c8e is not None and c8e > 2.0 and c80 is not None and abs(c80) < 2.5)
    cv = event_curve(prepe, *events_for(prepe, "R", FAMILIES["R"]["primary"]), 12)
    check("事件時間曲線:R 事件後往策略方向走、事件那一根本身是負的", cv[12] > 0 and cv[-1] > 0 and cv[0] == 0.0)
    prims = primary_configs()
    s0 = {c["id"]: res0[c["family"]]["s0"] for c in prims}
    null = run_null(prep, prims, 8, 5, s0)
    check("null:每家族 @rot / @flip 及毛 t 各 8 次", all(len(null[c["id"] + k]) == 8 for c in prims for k in ("@rot", "@flip", "@rot#gross", "@flip#gross")))
    real = {c["id"]: evaluate(prep, c["family"], c) for c in all_configs()}
    fam, thr, zmax, stats = judge(real, null, list(FAMILIES), extra={"R": dict(novol_ann=1.0)})
    check("judge:三家族、門檻有限、欄位齊(c6 成交額倍數、c8 增量資訊)", set(fam) == set(FAMILIES) and np.isfinite(thr)
          and all("z_flip" in fam[f] and "c6_volmult" in fam[f] and "c8_increment" in fam[f] for f in FAMILIES if fam[f]["active"]))
    e1 = cfg_id("R", FAMILIES["R"]["primary"]) + "@rot"
    stx = null_stats(null, list(null.keys()))
    zr_manual = (real[cfg_id("R", FAMILIES["R"]["primary"])]["t_gross"] - max(stx[gross_id(e1)]["mean"], 0.0)) / max(stx[gross_id(e1)]["sd"], 1.0)
    check("P2:旋轉 z = 毛 t 對毛旋轉 null", abs(fam["R"]["z_rot"] - zr_manual) < 1e-9)
    e2 = cfg_id("R", FAMILIES["R"]["primary"]) + "@flip"
    zf_manual = (real[cfg_id("R", FAMILIES["R"]["primary"])]["t_gross"] - max(stx[gross_id(e2)]["mean"], 0.0)) / max(stx[gross_id(e2)]["sd"], 1.0)
    check("P2':翻轉 z = 毛 t 對毛翻轉 null;門檻 ≥ Bonferroni 2.128", abs(fam["R"]["z_flip"] - zf_manual) < 1e-9 and thr >= 2.128 - 1e-9
          and abs(threshold_floor(3) - 2.128) < 1e-3)
    st_ = {"x": dict(mean=-0.5, sd=0.5), "x#gross": dict(mean=0.3, sd=0.5)}
    check("null 中心 = max(毛平均, 0) + 成本拖累;sd 下限 1", abs(null_center(st_, "x") - (0.3 - 0.8)) < 1e-12 and abs(z_of(1.0, st_["x"], -0.5) - 1.5) < 1e-12)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ctx = run(td, n_runs=4, seed=1, panel=panel, meta=meta, log=lambda *a, **k: None, **SYN_UNIV)
        ok_files = all(os.path.exists(os.path.join(td, f)) for f in ("report.md", "results.json", "null.json", "hourly_primary.csv"))
        check("run:四個輸出檔", ok_files and set(ctx["fams"]) == set(FAMILIES))
        ctx2 = run(td, n_runs=4, seed=1, panel=panel, meta=meta, report_only=True, log=lambda *a, **k: None, **SYN_UNIV)
        check("report_only 沿用 null(指紋相同)", ctx2["fingerprint"] == ctx["fingerprint"])
    check("is_prereg:PREREG 未填 → False", not is_prereg(meta["sha256"], 300, 777))
    print("selftest: %d 項失敗" % len(fails))
    print("hourly_lab: %d/%d 通過" % (n_total[0] - len(fails), n_total[0]))
    return len(fails) == 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--n-runs", type=int, default=PREREG["n_runs"])
    ap.add_argument("--seed", type=int, default=PREREG["seed"])
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--out", type=str, default=os.path.join(HERE, "research_out", "hourly_lab"))
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if selftest() else 1
    if a.run:
        run(a.out, a.n_runs, a.seed, report_only=a.report_only, log=hp.log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
