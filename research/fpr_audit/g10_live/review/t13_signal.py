# -*- coding: utf-8 -*-
import os, sys, time
t0 = time.time()
research = os.environ["QR_RESEARCH_DIR"]
sys.path.insert(0, research)
sys.path.insert(0, os.environ["PT_DIR"])
os.chdir(research)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import numpy as np
import pandas as pd
import soxl_lab5 as Z
import soxl_avg as A

part = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 70
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
NOW = pd.Timestamp("2026-12-22 20:00", tz="America/New_York")
KEYS = ("target", "a", "b", "sd", "ac", "prev", "c", "vix")


def rd(t):
    x = pd.read_csv(os.path.join("spot_cache", "soxl", "g9", "yf_%s_1d.csv" % t.replace("^", "_")))
    d = pd.to_datetime(x.ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.date.astype(str)
    x.index = pd.to_datetime(d).to_numpy()
    return x[~x.index.duplicated()]


def cmp(xx, vix):
    r, m = Z.advice(xx, vix, NOW), A.advice(xx, vix)
    return max(abs(r[k] - m[k]) for k in KEYS), r, m


if part in ("real", "full"):
    X, V = rd("SOXX"), rd("^VIX").close
    rng = np.random.RandomState(seed)
if part == "real":
    lo = 1100
    ks = sorted(rng.choice(np.arange(lo, len(X)), n, replace=False))
    worst = wwin = wmin = 0.0
    stops = nz = 0
    for k in ks:
        xx = X.iloc[:k + 1]
        d, r, m = cmp(xx, V)
        worst = max(worst, d)
        win = xx[xx.index >= xx.index[-1] - pd.Timedelta(days=A.YF_DAYS)]
        wwin = max(wwin, abs(A.advice(win, V)["target"] - r["target"]))
        wmin = max(wmin, abs(A.advice(xx.iloc[-(A.MIN_ROWS + 1):], V)["target"] - r["target"]))
        stops += r["stop"]
        nz += r["target"] != 0
    print(f"real seed={seed}: {len(ks)} 天({X.index[ks[0]].date()} ~ {X.index[ks[-1]].date()}),停用條款生效 {stops} 天、目標非零 {nz} 天;"
          f"同一份輸入 8 個欄位最大差 {worst:.3g};6 年視窗 vs 完整歷史 target 最大差 {wwin:.3g};1,001 列 vs 完整 {wmin:.3g}")
elif part == "full":
    v = V.reindex(X.index).ffill()
    f = Z.indicators(X.high, X.low, X.close, v)
    a, b = Z.averages(f)
    s = Z.stopped(a, b, f.sd, Z.autocorr(X.close))
    ks = sorted(rng.choice(np.arange(1100, len(X)), n, replace=False))
    worst = max(abs(A.advice(X.iloc[:k + 1], V)["target"] - s[k]) for k in ks)
    print(f"full seed={seed}: {len(ks)} 天,模組(截到當天)vs 研究函式用完整 {len(X)} 列一次算的同一天:target 最大差 {worst:.3g}")
else:
    rng = np.random.RandomState(seed)
    worst, stops, flips, nz, tested = 0.0, 0, 0, 0, 0
    for j in range(n):
        N = int(rng.choice([1001, 1300, 1600]))
        phi = rng.choice([-0.2, 0.0, 0.15, 0.3])
        e = rng.standard_normal(N) * rng.choice([0.01, 0.02, 0.04])
        r = np.empty(N); r[0] = e[0]
        for k in range(1, N):
            r[k] = phi * r[k - 1] + e[k]
        c = 100 * np.exp(np.cumsum(r))
        h = c * (1 + np.abs(rng.standard_normal(N)) * 0.01)
        l = c * (1 - np.abs(rng.standard_normal(N)) * 0.01)
        if rng.rand() < 0.3:
            h[-1] = l[-1] = c[-1]
        idx = pd.bdate_range("2019-01-01", periods=N)
        x = pd.DataFrame({"high": h, "low": l, "close": c}, index=idx)
        vv = np.clip(18 + np.cumsum(rng.standard_normal(N)) * 0.8 - 150 * r, 9, 80)
        vix = pd.Series(vv, index=idx)
        drop = rng.rand(N) < 0.05
        drop[0] = False
        vix = vix[~drop]
        if rng.rand() < 0.5:
            vix = vix.iloc[:-1] if vix.index[-1] == idx[-1] else vix
        d, rr, m = cmp(x, vix)
        worst = max(worst, d)
        stops += rr["stop"]
        nz += rr["target"] != 0
        tested += 1
    print(f"synth seed={seed}: {tested} 組(1,001 ~ 1,600 列;自相關 −0.2 ~ +0.3),停用條款生效 {stops} 組、目標非零 {nz} 組;模組 vs 研究 8 個欄位最大差 {worst:.3g}")
print("secs", round(time.time() - t0, 1))
