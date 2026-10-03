# -*- coding: utf-8 -*-
import os, sys, math, ctypes, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import numpy as np

BT = r"C:\Users\peter\Documents\Claude\Projects\Financial Analysis\binanceTradeGUI\backtst"
RAW = os.path.join(BT, "spot_cache", "crypto_1h")
KDIR = os.path.join(RAW, "kl_1h")
FDIR = os.path.join(RAW, "fund")
ROSTER = os.path.join(BT, "spot_cache", "crypto_xs", "symbols.json")
OUT = r"C:\Users\peter\.claude\jobs\6bc463be\tmp\review165r"
CACHE = os.path.join(OUT, "rb_panel.npz")
HOUR = 3_600_000
H0 = 1577836800000
H1 = 1790809200000
ANN = 8760


def set_idle():
    try:
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x40)
    except Exception:
        pass


def nw_t(x, lag):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return 0.0
    e = x - x.mean()
    s = float(e @ e) / n
    L = min(int(lag), n - 1)
    for l in range(1, L + 1):
        s += 2.0 * (1.0 - l / (lag + 1.0)) * float(e[l:] @ e[:-l]) / n
    if s <= 0:
        return 0.0
    return float(x.mean() / math.sqrt(s / n))


def resid_t(y, X, lag):
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.asarray(c, dtype=float) for c in X])
    m = np.isfinite(y) & np.isfinite(X).all(axis=1)
    A = np.column_stack([np.ones(m.sum()), X[m]])
    b, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    return nw_t(y[m] - X[m] @ b[1:], lag)


def maxdd(x):
    eq = np.cumprod(1.0 + np.asarray(x, dtype=float))
    pk = np.maximum.accumulate(eq)
    return float(np.max(1.0 - eq / pk)) if len(eq) else 0.0


BIG = ("op", "hi", "cl", "qv", "ret", "retp", "rng")


def load_panel(big=BIG):
    z = np.load(CACHE, allow_pickle=True)
    return {k: z[k] for k in z.files if (k not in BIG) or (k in big)}


def ts(h):
    import pandas as pd
    return str(pd.to_datetime(H0 + int(h) * HOUR, unit="ms", utc=True))[:16]
