#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import math
import numpy as np
import pandas as pd

from qr_portfolio import correlation_matrix, select_portfolio, factor_exposure_overlay

MIN_OVERLAP = 10
SHRINK_K = 3.0


def _mk_s1():
    rng = np.random.default_rng(20260705)
    cal = pd.date_range("2025-01-01", periods=200, freq="D")
    common = cal[0:30]
    a_only = cal[30:60]
    b_only = cal[60:90]
    c_days = cal[0:45]
    base = rng.normal(0, 1, 30)
    A_common = base
    B_common = 0.95 * base + rng.normal(0, 0.12, 30)
    sA = pd.Series(np.concatenate([A_common, rng.normal(0, 1, 30)]),
                   index=common.append(a_only))
    sB = pd.Series(np.concatenate([B_common, rng.normal(0, 1, 30)]),
                   index=common.append(b_only))
    sC = pd.Series(rng.normal(0, 1, 45), index=c_days)
    return sA, sB, sC


def selftest():
    passed = []

    sA, sB, sC = _mk_s1()
    m = {"A": sA, "B": sB, "C": sC}
    corr_ix = correlation_matrix(m, method="intersection", min_overlap=MIN_OVERLAP, shrink_k=SHRINK_K)
    corr_f0 = correlation_matrix(m)
    r_ix = corr_ix.loc["A", "B"]
    r_f0 = corr_f0.loc["A", "B"]
    ok1a = (r_ix > 0.8)
    ok1b = (r_f0 < 0.5)
    cands = [dict(id="A", family="f1", score=3.0),
             dict(id="B", family="f2", score=2.0),
             dict(id="C", family="f3", score=1.0)]
    sel_ix = [c["id"] for c in select_portfolio(cands, corr_ix, max_corr=0.5, max_n=5)]
    sel_f0 = [c["id"] for c in select_portfolio(cands, corr_f0, max_corr=0.5, max_n=5)]
    ok1c = ("A" in sel_ix and "B" not in sel_ix and "C" in sel_ix)
    ok1d = ("B" in sel_f0)
    ok1 = ok1a and ok1b and ok1c and ok1d
    passed.append(ok1)
    print("[1] S1 稀疏同向:intersection r(A,B)=%.3f(>0.8=%s) fill0 r(A,B)=%.3f(<0.5=%s);"
          " select_ix=%s(剔B=%s) select_f0=%s(納B=%s) -> %s"
          % (r_ix, ok1a, r_f0, ok1b, sel_ix, ok1c, sel_f0, ok1d, "PASS" if ok1 else "FAIL"))

    cal = pd.date_range("2025-03-01", periods=60, freq="D")
    rng = np.random.default_rng(7)
    base = rng.normal(0, 1, 8)
    sD = pd.Series(base, index=cal[0:8])
    sE = pd.Series(0.99 * base + rng.normal(0, 0.05, 8), index=cal[0:8])
    corr2 = correlation_matrix({"D": sD, "E": sE}, method="intersection",
                               min_overlap=MIN_OVERLAP, shrink_k=SHRINK_K)
    is_nan = math.isnan(float(corr2.loc["D", "E"]))
    cands2 = [dict(id="D", family="f1", score=2.0), dict(id="E", family="f1", score=1.0)]
    sel2 = [c["id"] for c in select_portfolio(cands2, corr2, max_corr=0.5, max_n=5)]
    ok2 = is_nan and ("D" in sel2 and "E" in sel2)
    passed.append(ok2)
    print("[2] NaN 保留:重疊 8<%d → r(D,E)=NaN(%s);select=%s(兩者皆留=%s) -> %s"
          % (MIN_OVERLAP, is_nan, sel2, ("D" in sel2 and "E" in sel2), "PASS" if ok2 else "FAIL"))

    def _pair_corr(n, k):
        rng = np.random.default_rng(100 + n)
        cal = pd.date_range("2025-06-01", periods=n, freq="D")
        base = rng.normal(0, 1, n)
        s1 = pd.Series(base, index=cal)
        s2 = pd.Series(0.8 * base + rng.normal(0, 0.3, n), index=cal)
        c = correlation_matrix({"x": s1, "y": s2}, method="intersection",
                               min_overlap=MIN_OVERLAP, shrink_k=k)
        return float(c.loc["x", "y"])
    r_raw12 = _pair_corr(12, 0.0)
    r_shr12 = _pair_corr(12, SHRINK_K)
    r_raw40 = _pair_corr(40, 0.0)
    r_shr40 = _pair_corr(40, SHRINK_K)
    shrink_small = abs(r_shr12) < abs(r_raw12)
    shrink_large = abs(r_shr40) < abs(r_raw40)
    ratio12 = abs(r_shr12) / abs(r_raw12)
    ratio40 = abs(r_shr40) / abs(r_raw40)
    ok3 = shrink_small and shrink_large and (ratio12 < ratio40) \
        and abs(ratio12 - 0.75) < 1e-9 and abs(ratio40 - 0.925) < 1e-9
    passed.append(ok3)
    print("[3] shrinkage 單調:n=12 ratio=%.3f(理論0.75) < n=40 ratio=%.3f(理論0.925) -> %s"
          % (ratio12, ratio40, "PASS" if ok3 else "FAIL"))

    base_corr = corr_ix
    off = factor_exposure_overlay(base_corr, cfg=None)
    off2 = factor_exposure_overlay(base_corr, cfg={"corr_factor_overlay": False})
    on_nodata = factor_exposure_overlay(base_corr, series_map=m,
                                        factor_returns=None,
                                        cfg={"corr_factor_overlay": True})
    ok4 = (off is base_corr) and (off2 is base_corr) and (on_nodata is base_corr)
    passed.append(ok4)
    print("[4] b 殼 no-op:cfg=None/False/開但資料缺 → 原樣返回不崩 -> %s" % ("PASS" if ok4 else "FAIL"))

    days = pd.date_range("2025-01-01", periods=220, freq="D")
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 220)
    sX = pd.Series(base, index=days)
    sY = pd.Series(base * 0.9 + rng.normal(0, 0.2, 220), index=days)
    sZ = pd.Series(rng.normal(0, 1, 220), index=days)
    c5 = correlation_matrix({"X": sX, "Y": sY, "Z": sZ})
    ok5 = (c5.loc["X", "Y"] > 0.8) and (abs(c5.loc["X", "Z"]) < 0.3)
    passed.append(ok5)
    print("[5] legacy fill0 稠密:r(X,Y)=%.2f(>0.8) r(X,Z)=%.2f(<0.3) -> %s"
          % (c5.loc["X", "Y"], c5.loc["X", "Z"], "PASS" if ok5 else "FAIL"))

    n_ok = sum(passed)
    n_all = len(passed)
    print("corr_c1: %d/%d 通過" % (n_ok, n_all))
    return all(passed)


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1)
