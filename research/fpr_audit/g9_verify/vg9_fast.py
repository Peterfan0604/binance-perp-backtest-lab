# -*- coding: utf-8 -*-
from bisect import bisect_left, bisect_right
import numpy as np, pandas as pd
from scipy.signal import lfilter
from vg9_core import *
from vg9_2_walk import FAM, PURE

C, R = ("rsi5", "200", "sma5"), ("z3", "200", "sma5")


def rsi_f(c, n=2):
    d = np.diff(c)
    u, w = np.maximum(d, 0), np.maximum(-d, 0)
    a = 1.0 / n
    au = lfilter([a], [1, -(1 - a)], u, zi=[(1 - a) * u[0]])[0]
    ad = lfilter([a], [1, -(1 - a)], w, zi=[(1 - a) * w[0]])[0]
    s = au + ad
    out = np.full(len(c), np.nan)
    with np.errstate(all="ignore"):
        out[1:] = np.where(s > 0, 100 * au / s, 50.0)
    out[:n] = np.nan
    return out


def feats_f(c, h=None, l=None):
    c = np.asarray(c, float)
    s = pd.Series(c)
    lr = np.concatenate([[np.nan], np.diff(np.log(c))])
    sd = pd.Series(lr).rolling(20).std().to_numpy()
    f = {"c": c, "s200": sma(c, 200), "s50": sma(c, 50), "s5": sma(c, 5), "r2": rsi_f(c), "r1": lr}
    for k in (3, 5):
        z = np.full(len(c), np.nan); z[k:] = np.log(c[k:] / c[:-k]); f["z%d" % k] = z / (sd * np.sqrt(k))
    if h is not None:
        with np.errstate(all="ignore"):
            f["ibs"] = np.where(h > l, (c - l) / (h - l), np.nan)
    else:
        f["ibs"] = np.full(len(c), np.nan)
    sg = np.sign(np.concatenate([[0.0], np.diff(c)]))
    chg = np.concatenate([[True], sg[1:] != sg[:-1]])
    st = np.maximum.accumulate(np.where(chg, np.arange(len(c)), 0))
    f["run"] = sg * (np.arange(len(c)) - st + 1)
    for k in (10, 20):
        f["ll%d" % k], f["hh%d" % k] = s.rolling(k).min().to_numpy(), s.rolling(k).max().to_numpy()
    return f


def prep(f):
    with np.errstate(invalid="ignore"):
        O = {"rsi5": (f["r2"] < 5, f["r2"] > 95), "rsi10": (f["r2"] < 10, f["r2"] > 90), "ibs10": (f["ibs"] < .1, f["ibs"] > .9), "ibs20": (f["ibs"] < .2, f["ibs"] > .8),
             "z3": (f["z3"] < -1.25, f["z3"] > 1.25), "z5": (f["z5"] < -1.5, f["z5"] > 1.5), "3d": (f["run"] <= -3, f["run"] >= 3),
             "hl10": (f["c"] <= f["ll10"], f["c"] >= f["hh10"]), "hl20": (f["c"] <= f["ll20"], f["c"] >= f["hh20"])}
        up, dn = f["c"] > f["s200"], f["c"] < f["s200"]
        T = {"200": (up, dn), "200&50": (up & (f["c"] < f["s50"]), dn & (f["c"] > f["s50"]))}
        X = {"sma5": (f["c"] > f["s5"], f["c"] < f["s5"], 10), "rsi50": (f["r2"] > 50, f["r2"] < 50, 10), "rsi70": (f["r2"] > 70, f["r2"] < 30, 10), "flip": (f["r1"] > 0, f["r1"] < 0, 10)}
        E = {(o, t): [np.flatnonzero(O[o][q] & T[t][q]) for q in (0, 1)] for o in O for t in T}
        Z = {x: ([np.flatnonzero(v[0]).tolist(), np.flatnonzero(v[1]).tolist()], v[2]) for x, v in X.items()}
    for x, m in (("h1", 1), ("h3", 3), ("h5", 5), ("h10", 10)):
        Z[x] = ([[], []], m)
    return E, Z, (up, dn)


def leg(e, x, mh, n, lo=0, last=False):
    e = e[(e >= lo) & (e < n - 1)].tolist()
    I, J, i, k, m = [], [], -1, 0, len(e)
    while k < m:
        i = e[k]
        q = bisect_right(x, i)
        j = x[q] if q < len(x) else 10 ** 9
        j = min(j, i + mh)
        if j > n - 1:
            if last:
                I.append(i); J.append(n - 1)
            break
        I.append(i); J.append(j)
        k = bisect_left(e, j, k + 1)
    return np.array(I, int), np.array(J, int)


def book(seg, keys, last=False):
    B = {}
    for key in keys:
        o, t, x = key
        A = []
        for q, (day, px, (E, Z, _), lo) in enumerate(seg):
            Zx, mh = Z[x]
            for s, w in ((1, 0), (-1, 1)):
                I, J = leg(E[(o, t)][w], Zx[w], mh, len(day), lo, last)
                if len(I):
                    d = (day[J] - day[I]).astype(int)
                    net = s * (px[J] / px[I] - 1) - (FUND * d if s > 0 else 0) - BASE
                    A.append((day[I], day[J], np.full(len(I), s), net, np.full(len(I), q), I, J))
        if A:
            z = [np.concatenate([a[k] for a in A]) for k in range(7)]
            r = np.argsort(z[0], kind="stable")
            B[key] = dict(zip(("day", "out", "side", "net", "seg", "i", "j"), [a[r] for a in z]))
        else:
            B[key] = dict(day=np.array([], "datetime64[D]"), out=np.array([], "datetime64[D]"), side=np.array([], int), net=np.array([]), seg=np.array([], int), i=np.array([], int), j=np.array([], int))
    return B


def ts(v):
    return v.mean() / v.std() * np.sqrt(len(v)) if len(v) > 1 and v.std() > 0 else 0.0


def walkf(B, keys, y0=2003, y1=2026, minn=30, topk=(1,), gap=0, step=1, score="t", hist=None, start_year_hist=None):
    ys = list(range(y0, y1 + 1, step)); acc = {k: [] for k in topk}; picks = {}
    for y in ys:
        c0 = np.datetime64("%d-01-01" % y); cut = c0 - np.timedelta64(gap, "D"); c1 = np.datetime64("%d-01-01" % (y + step))
        beg = None if hist is None else np.datetime64("%d-01-01" % (y - hist))
        sc = []
        for n, k in enumerate(keys):
            b = B[k]; m = b["out"] < cut
            if beg is not None:
                m &= b["day"] >= beg
            v = b["net"][m]
            if len(v) < minn:
                continue
            if score == "t": z = ts(v)
            elif score == "pf": z = pf(v)
            elif score == "mean": z = v.mean()
            elif score == "half":
                h = len(v) // 2; z = min(pf(v[:h]), pf(v[h:])) if ts(v) > 1.5 else -1.0
            sc.append((z, n))
        if not sc:
            continue
        sc.sort(reverse=True); picks[y] = keys[sc[0][1]]
        for tk in topk:
            for _, n in sc[:tk]:
                b = B[keys[n]]; m = (b["day"] >= c0) & (b["day"] < c1)
                acc[tk].append((b["day"][m], b["side"][m], b["net"][m]))
    return {k: [np.concatenate([a[q] for a in v]) if v else np.array([]) for q in range(3)] for k, v in acc.items()}, picks


def real_seg():
    sox, soxx, soxl, irx = yf("^SOX"), yf("SOXX"), yf("SOXL"), yf("^IRX")
    a = sox[sox.index < SPLIT]; b = soxx[soxx.index <= soxl.index[-1]]
    D = lambda ix: ix.to_numpy().astype("datetime64[D]")
    return dict(a=a, b=b, soxl=soxl["c"].reindex(b.index), irx=irx, lo=int(np.searchsorted(b.index, SPLIT)),
                seg=[(D(a.index), synth3(a["c"].to_numpy(), a.index, irx), prep(feats_f(a.c, a.h.to_numpy(), a.l.to_numpy())), 0),
                     (D(b.index), soxl["c"].reindex(b.index).to_numpy(), prep(feats_f(b.c, b.h.to_numpy(), b.l.to_numpy())), int(np.searchsorted(b.index, SPLIT)))])


if __name__ == "__main__":
    import time
    from vg9_2_walk import fam_trades, world
    w = real_seg(); t0 = time.time(); B = book(w["seg"], FAM); t1 = time.time(); o, p = walkf(B, FAM, topk=(1, 5, 999)); t2 = time.time()
    print("book 秒 %.2f walk 秒 %.2f" % (t1 - t0, t2 - t1)); print("top1", len(o[1][2]), pf(o[1][2]), "top5", len(o[5][2]), pf(o[5][2]), "all", len(o[999][2]), pf(o[999][2]))
    S = fam_trades(world()); bad = 0
    for k in FAM:
        s, f = S[k], B[k]; a = set(zip(s.day.astype("datetime64[ns]").astype("int64"), s.side, s.out.astype("datetime64[ns]").astype("int64"))); b = set(zip(f["day"].astype("datetime64[ns]").astype("int64"), f["side"], f["out"].astype("datetime64[ns]").astype("int64")))
        if a != b: bad += 1; print("  不同", k, len(a), len(b), len(a - b), len(b - a)) if bad <= 6 else None
    print("和慢速版不同的規則數", bad, "/", len(FAM), "(慢速版多空不並存,快速版多空分開算,只在趨勢翻面時會差)")
    b2 = book(w["seg"], FAM, last=True); o2, _ = walkf(b2, FAM, topk=(1, 5, 999)); print("含期末未平倉:", {k: (len(v[2]), round(pf(v[2]), 4)) for k, v in o2.items()})
