# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
G9 = os.path.join(ROOT, "spot_cache", "soxl", "g9")
OUT = os.path.join(ROOT, "research_out", "soxl_lab")
TMP = r"C:\Users\peter\.claude\jobs\4cc411d4\tmp\verify"

SPLIT = pd.Timestamp("2010-03-11")
BASE, STRESS = 0.0014, 0.0030
FUND = 0.00039


def yf(sym):
    f = os.path.join(G9, "yf_%s_1d.csv" % sym.replace("^", "_"))
    d = pd.read_csv(f)
    t = pd.to_datetime(d["ts"], unit="s", utc=True).dt.tz_convert("America/New_York")
    d.index = pd.DatetimeIndex(t.dt.tz_localize(None).dt.normalize())
    d = d[["open", "high", "low", "close", "adjclose"]].astype(float)
    d.columns = ["o", "h", "l", "c", "adj"]
    d = d[~d.index.duplicated(keep="last")].sort_index()
    return d[d["c"].notna() & (d["c"] > 0)]


def rsi(c, n):
    c = np.asarray(c, float)
    out = np.full(len(c), np.nan)
    au = ad = None
    for i in range(1, len(c)):
        d = c[i] - c[i - 1]
        u, w = max(d, 0.0), max(-d, 0.0)
        if au is None:
            au, ad = u, w
        else:
            au += (u - au) / n
            ad += (w - ad) / n
        if i >= n:
            s = au + ad
            out[i] = 50.0 if s == 0 else 100.0 * au / s
    return out


def sma(c, n):
    c = np.asarray(c, float)
    out = np.full(len(c), np.nan)
    if len(c) >= n:
        cs = np.concatenate([[0.0], np.cumsum(c)])
        out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


def rstd(x, n, ddof=1):
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        if np.all(np.isfinite(w)):
            out[i] = w.std(ddof=ddof)
    return out


def synth3(idx_close, dates, irx, start=1.0, lev=3.0):
    r = pd.Series(idx_close, index=dates).pct_change().to_numpy()
    y = irx["c"].reindex(irx.index.union(dates)).ffill().reindex(dates).to_numpy() / 100.0
    p = np.empty(len(dates))
    p[0] = start
    for i in range(1, len(dates)):
        p[i] = p[i - 1] * (1 + lev * r[i] - ((lev - 1) * y[i] + 0.0095) / 252)
    return p


def trades(dates, long_sig, short_sig, long_exit, short_exit, px, max_hold=10, lo=0, hi=None, keep_open=False):
    n = len(dates) if hi is None else hi
    out = []
    i = lo
    pos = 0
    while i < n:
        if pos == 0:
            if long_sig[i]:
                pos, e = 1, i
            elif short_sig[i]:
                pos, e = -1, i
            i += 1
            continue
        ex = long_exit[i] if pos == 1 else short_exit[i]
        if ex or (max_hold and i - e >= max_hold):
            out.append((e, i, pos))
            pos = 0
            continue
        i += 1
    if pos != 0 and keep_open and e < n - 1:
        out.append((e, n - 1, pos))
    if not out:
        return pd.DataFrame(columns=["i", "j", "day", "out", "side", "hold", "gross", "days", "fund", "net", "net_s"])
    a = np.array(out)
    t = pd.DataFrame({"i": a[:, 0], "j": a[:, 1], "side": a[:, 2]})
    t["day"] = np.asarray(dates)[a[:, 0]]
    t["out"] = np.asarray(dates)[a[:, 1]]
    t["hold"] = t["j"] - t["i"]
    px = np.asarray(px, float)
    t["gross"] = t["side"] * (px[a[:, 1]] / px[a[:, 0]] - 1)
    t["days"] = (t["out"] - t["day"]).dt.days
    t["fund"] = np.where(t["side"] == 1, FUND * t["days"], 0.0)
    t["net"] = t["gross"] - t["fund"] - BASE
    t["net_s"] = t["gross"] - t["fund"] - STRESS
    return t


def pf(x):
    x = np.asarray(x, float)
    g, l = x[x > 0].sum(), -x[x < 0].sum()
    return np.inf if l == 0 else g / l


def tstat(x):
    x = np.asarray(x, float)
    return np.nan if len(x) < 2 else x.mean() / x.std(ddof=1) * np.sqrt(len(x))


def boot_pf(x, n=5000, seed=1):
    rg = np.random.default_rng(seed)
    x = np.asarray(x, float)
    v = np.array([pf(x[rg.integers(0, len(x), len(x))]) for _ in range(n)])
    return v
