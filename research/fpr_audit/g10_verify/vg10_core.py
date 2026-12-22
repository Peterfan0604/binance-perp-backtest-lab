# -*- coding: utf-8 -*-
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "spot_cache", "soxl", "g9")
OUTD = os.path.join(ROOT, "research_out", "soxl_lab")


def load(tic):
    p = os.path.join(RAW, "yf_" + tic.replace("^", "_") + "_1d.csv")
    d = pd.read_csv(p)
    day = pd.to_datetime(d["dt_ny"].str[:10])
    d.index = day
    d = d[~d.index.duplicated(keep="last")].sort_index()
    return d[["open", "high", "low", "close", "adjclose"]].astype(float)


def wilder_rsi(c, n):
    d = np.diff(c, prepend=np.nan)
    up = np.where(d > 0, d, 0.0); dn = np.where(d < 0, -d, 0.0)
    au = np.full(len(c), np.nan); ad = np.full(len(c), np.nan)
    if len(c) <= n:
        return au
    au[n] = up[1:n + 1].mean(); ad[n] = dn[1:n + 1].mean()
    for i in range(n + 1, len(c)):
        au[i] = (au[i - 1] * (n - 1) + up[i]) / n
        ad[i] = (ad[i - 1] * (n - 1) + dn[i]) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100 * au / (au + ad)
    r[(au + ad) == 0] = 50.0
    r[:n] = np.nan
    return r


def roll(a, n, fn):
    out = np.full(len(a), np.nan)
    if len(a) >= n:
        w = np.lib.stride_tricks.sliding_window_view(a, n)
        out[n - 1:] = fn(w, axis=1)
    return out


def indicators(px, vix, zwin=60, sdwin=20, ddof=1, zshift=0):
    c, h, l = px.close.values, px.high.values, px.low.values
    lr = np.diff(np.log(c), prepend=np.nan)
    I = {}
    I["c"] = c
    I["r1"] = np.concatenate([[np.nan], c[1:] / c[:-1] - 1])
    I["rsi2"] = wilder_rsi(c, 2)
    rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        ibs = (c - l) / rng
    ibs[~(rng > 0)] = np.nan
    I["ibs"] = ibs
    for n in (5, 50, 200):
        I["sma%d" % n] = roll(c, n, np.mean)
    sdz = roll(lr, zwin, lambda w, axis: np.std(w, axis=axis, ddof=ddof))
    if zshift:
        sdz = np.concatenate([np.full(zshift, np.nan), sdz[:-zshift]])
    for k in (3, 5):
        m = np.full(len(c), np.nan); m[k:] = np.log(c[k:] / c[:-k])
        I["z%d" % k] = m / (sdz * np.sqrt(k))
    run = np.zeros(len(c))
    for i in range(1, len(c)):
        s = np.sign(c[i] - c[i - 1])
        run[i] = 0 if s == 0 else (run[i - 1] + s if run[i - 1] * s > 0 else s)
    I["run"] = run
    for n in (10, 20):
        I["ll%d" % n] = roll(c, n, np.min); I["hh%d" % n] = roll(c, n, np.max)
    I["sd20"] = roll(lr, sdwin, lambda w, axis: np.std(w, axis=axis, ddof=ddof))
    I["vix"] = vix
    return I


OSCS = ["rsi5", "rsi10", "ibs10", "ibs20", "z3", "z5", "3d", "hl10", "hl20"]
EXITS = ["sma5", "rsi50", "rsi70", "flip", "h1", "h3", "h5", "h10"]


def osc_conds(I):
    with np.errstate(invalid="ignore"):
        lo = {"rsi5": I["rsi2"] < 5, "rsi10": I["rsi2"] < 10, "ibs10": I["ibs"] < .1, "ibs20": I["ibs"] < .2,
              "z3": I["z3"] < -1.25, "z5": I["z5"] < -1.5, "3d": I["run"] <= -3,
              "hl10": I["c"] <= I["ll10"], "hl20": I["c"] <= I["ll20"]}
        hi = {"rsi5": I["rsi2"] > 95, "rsi10": I["rsi2"] > 90, "ibs10": I["ibs"] > .9, "ibs20": I["ibs"] > .8,
              "z3": I["z3"] > 1.25, "z5": I["z5"] > 1.5, "3d": I["run"] >= 3,
              "hl10": I["c"] >= I["hh10"], "hl20": I["c"] >= I["hh20"]}
    return lo, hi


def exit_conds(I):
    with np.errstate(invalid="ignore"):
        lg = {"sma5": (I["c"] > I["sma5"], 10), "rsi50": (I["rsi2"] > 50, 10), "rsi70": (I["rsi2"] > 70, 10), "flip": (I["r1"] > 0, 10)}
        st = {"sma5": (I["c"] < I["sma5"], 10), "rsi50": (I["rsi2"] < 50, 10), "rsi70": (I["rsi2"] < 30, 10), "flip": (I["r1"] < 0, 10)}
    z = np.zeros(len(I["c"]), bool)
    for k, m in (("h1", 1), ("h3", 3), ("h5", 5), ("h10", 10)):
        lg[k] = (z, m); st[k] = (z, m)
    return lg, st


def rules(I, oscs=OSCS, exits=EXITS, trends=("200", "200&50"), vths=(20, 25, 30)):
    lo, hi = osc_conds(I)
    xl, xs = exit_conds(I)
    with np.errstate(invalid="ignore"):
        up, dn = I["c"] > I["sma200"], I["c"] < I["sma200"]
        TR = {"200": (up, dn), "200&50": (up & (I["c"] < I["sma50"]), dn & (I["c"] > I["sma50"]))}
        V = {v: I["vix"] > v for v in vths}
    z = np.zeros(len(I["c"]), bool)
    A = [((o, t, x), lo[o] & TR[t][0], xl[x][0], hi[o] & TR[t][1], xs[x][0], xl[x][1]) for o in oscs for t in trends for x in exits]
    B = [((o, v, x), lo[o] & V[v], xl[x][0], z, z, xl[x][1]) for o in oscs for v in vths for x in exits]
    return A, B


def run_rules(R, reenter=False, onebook=True):
    n = len(R[0][1]); m = len(R)
    el = np.array([r[1] for r in R]); xl = np.array([r[2] for r in R])
    es = np.array([r[3] for r in R]); xs = np.array([r[4] for r in R]); mh = np.array([r[5] for r in R])
    pos = np.zeros((n, m), np.int8)
    if onebook:
        p = np.zeros(m, int); age = np.zeros(m, int)
        for i in range(n):
            age = np.where(p != 0, age + 1, 0)
            out = ((p > 0) & (xl[:, i] | (age >= mh))) | ((p < 0) & (xs[:, i] | (age >= mh)))
            can = (p == 0) | (out if reenter else False)
            p = np.where(out, 0, p)
            go_l = can & el[:, i] & (p == 0); go_s = can & es[:, i] & (p == 0) & ~go_l
            p = np.where(go_l, 1, np.where(go_s, -1, p))
            age = np.where(go_l | go_s, 0, age)
            pos[i] = p
        return pos
    for e, x, sg in ((el, xl, 1), (es, xs, -1)):
        p = np.zeros(m, int); age = np.zeros(m, int)
        for i in range(n):
            age = np.where(p != 0, age + 1, 0)
            out = (p != 0) & (x[:, i] | (age >= mh))
            can = (p == 0) | (out if reenter else False)
            p = np.where(out, 0, p)
            go = can & e[:, i] & (p == 0)
            p = np.where(go, 1, p); age = np.where(go, 0, age)
            pos[i] += (sg * p).astype(np.int8)
    return pos


def target(a, b, sd20, w=1.23, L=1.0, tv=.02, lev=3):
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.minimum(1.0, tv / (lev * sd20))
    s = np.where(np.isfinite(s), s, 0.0)
    return L * (a + w * b) * s


def account(tgt, ret, caldays, cost=.0014, fund=.00039, band=.25, rel="target", drift=True, start=0, fund_actual=None):
    n = len(tgt); held = np.zeros(n); pnl = np.zeros(n); dq = np.zeros(n)
    h = 0.0
    for i in range(start, n):
        g = 0.0
        if h != 0 and i > start:
            g = h * ret[i]
            if fund_actual is not None:
                g -= h * fund_actual[i]
            elif h > 0:
                g -= h * fund * caldays[i]
            if drift:
                h = h * (1 + ret[i])
        t = tgt[i]
        base = abs(t) if rel == "target" else (abs(h) if rel == "held" else max(abs(t), abs(h)))
        if t == 0:
            new = 0.0
        elif h == 0 or h * t < 0:
            new = t
        elif abs(t - h) > band * base:
            new = t
        else:
            new = h
        d = new - h
        g -= abs(d) * cost / 2
        held[i] = new; pnl[i] = g; dq[i] = d; h = new
    return held, pnl, dq


def stats(p, ann=252):
    p = np.asarray(p, float)
    eq = np.cumsum(p); peak = np.maximum.accumulate(np.concatenate([[0], eq]))[1:]
    dd = (peak - eq).max()
    s = p.mean() / p.std(ddof=1) * np.sqrt(ann)
    return dict(S=s, ann=p.mean() * ann, dd=dd, mar=p.mean() * ann / dd if dd > 0 else np.nan, n=len(p), t=p.mean() / p.std(ddof=1) * np.sqrt(len(p)))


def pf(x):
    x = np.asarray(x, float)
    return x[x > 0].sum() / -x[x < 0].sum()


def episodes(held, pnl):
    out = []; cur = 0.0; h = 0.0; on = False
    for i in range(len(held)):
        cur_h = held[i]
        if not on:
            if cur_h != 0:
                on = True; cur = pnl[i]; h = cur_h
            continue
        cur += pnl[i]
        if cur_h == 0 or cur_h * h < 0:
            out.append(cur); on = cur_h != 0; cur = 0.0; h = cur_h
        else:
            h = cur_h
    if on:
        out.append(cur)
    return np.array(out)
