# -*- coding: utf-8 -*-
import os, re, json, time, warnings
from rb_common import *
import pandas as pd

set_idle()
t_start = time.time()


def fname(sym):
    return sym if re.fullmatch(r"[A-Za-z0-9_]+", sym) else "hex_" + sym.encode("utf-8").hex()


with open(ROSTER, encoding="utf-8") as f:
    roster = json.load(f)["roster"]
rmap = {r["name"]: r for r in roster}
syms = sorted(r["name"] for r in roster if r["cls"] == "crypto")
syms = [s for s in syms if os.path.exists(os.path.join(KDIR, fname(s) + ".csv"))]
files = set(os.listdir(KDIR))
print("roster crypto with csv:", len(syms), " csv files:", len(files))
T = (H1 - H0) // HOUR + 1
N = len(syms)
op = np.full((T, N), np.nan, np.float32); hi = np.full((T, N), np.nan, np.float32)
lo = np.full((T, N), np.nan, np.float32); cl = np.full((T, N), np.nan, np.float32)
qv = np.full((T, N), np.nan, np.float32)
alive = np.zeros((T, N), bool)
fh = np.full(N, -1, np.int64); lh = np.full(N, -1, np.int64)
raw_first_ms = np.full(N, -1, np.int64)
raw_firstvol_ms = np.full(N, -1, np.int64)
nzero_inside = 0
for j, s in enumerate(syms):
    df = pd.read_csv(os.path.join(KDIR, fname(s) + ".csv"))
    if not len(df):
        continue
    df = df.sort_values("open_time").drop_duplicates("open_time", keep="last")
    raw_first_ms[j] = int(df["open_time"].iloc[0])
    v = df["volume"].values > 0
    if not v.any():
        continue
    i0 = int(np.argmax(v)); i1 = len(v) - 1 - int(np.argmax(v[::-1]))
    raw_firstvol_ms[j] = int(df["open_time"].iloc[i0])
    sub = df.iloc[i0:i1 + 1]
    t = sub["open_time"].values.astype(np.int64)
    k = (t - H0) // HOUR
    m = (k >= 0) & (k < T) & (t % HOUR == 0)
    if not m.any():
        continue
    k = k[m]
    for arr, col in ((op, "open"), (hi, "high"), (lo, "low"), (cl, "close"), (qv, "quote_volume")):
        arr[k, j] = sub[col].values[m]
    fh[j], lh[j] = int(k[0]), int(k[-1])
    alive[k[0]:k[-1] + 1, j] = True
    nzero_inside += int((sub["volume"].values[m] <= 0).sum())
print("loaded %.0fs; alive syms %d; zero-vol inside %d; gaps %d" % (time.time() - t_start, (fh >= 0).sum(), nzero_inside,
      int(alive.sum() - np.isfinite(cl).sum())))

fund_h, fund_j, fund_r, fund_iv = [], [], [], []
for j, s in enumerate(syms):
    p = os.path.join(FDIR, fname(s) + ".csv")
    if not os.path.exists(p):
        continue
    fd = pd.read_csv(p)
    if not len(fd):
        continue
    tt = ((fd["fundingTime"].values.astype(np.int64) + HOUR // 2) // HOUR) * HOUR
    rr = fd["fundingRate"].values.astype(float)
    o = np.argsort(tt, kind="stable"); tt, rr = tt[o], rr[o]
    keep = np.ones(len(tt), bool); keep[1:] = tt[1:] != tt[:-1]
    tt, rr = tt[keep], rr[keep]
    if len(tt) > 1:
        d = np.diff(tt) / HOUR
        iv = np.empty(len(tt)); iv[1:] = d; iv[0] = d[0]
        iv_raw = iv.copy()
        iv = np.clip(iv, 1.0, 8.0)
    else:
        iv = np.array([8.0])
    k = (tt - H0) // HOUR
    m = (k >= 0) & (k < T)
    fund_h.append(k[m]); fund_j.append(np.full(m.sum(), j)); fund_r.append(rr[m]); fund_iv.append(iv[m])
fund_h = np.concatenate(fund_h); fund_j = np.concatenate(fund_j); fund_r = np.concatenate(fund_r); fund_iv = np.concatenate(fund_iv)
print("funding events", len(fund_h), "symbols", len(np.unique(fund_j)))

ret = np.full((T, N), np.nan, np.float32)
with np.errstate(divide="ignore", invalid="ignore"):
    ret[1:] = cl[1:] / cl[:-1] - 1.0
ret[~alive] = np.nan
ret[1:][~alive[:-1]] = np.nan
nxt = np.full((T, N), np.nan, np.float32)
nxt[:-1] = op[1:]
last = alive.copy(); last[:-1] &= ~alive[1:]
nxt[last] = cl[last]
with np.errstate(divide="ignore", invalid="ignore"):
    retp = (nxt / op - 1.0).astype(np.float32)
retp[~alive] = np.nan
retp[~np.isfinite(retp)] = np.nan
with np.errstate(divide="ignore", invalid="ignore"):
    rng = ((hi - lo) / cl).astype(np.float32)
rng[~np.isfinite(rng)] = np.nan
del nxt, lo, last
print("returns %.0fs" % (time.time() - t_start))

D = (T + 23) // 24
U = np.zeros((D, N), bool)
rank_d = np.zeros((D, N), np.int16)
med_d = np.full((D, N), np.nan, np.float32)
for d in range(D):
    h = d * 24
    if h < 240:
        continue
    X = qv[max(0, h - 720):h]
    cnt = np.isfinite(X).sum(0)
    el = (fh >= 0) & (fh <= h) & (lh >= h) & (h - fh >= 336) & (cnt >= 240)
    if not el.any():
        continue
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(X[:, el].astype(np.float64), axis=0)
    mm = np.full(N, np.nan); mm[el] = med
    ok = el & np.isfinite(mm)
    order = np.argsort(-np.where(ok, mm, -np.inf), kind="stable")
    rk = np.empty(N, np.int64); rk[order] = np.arange(1, N + 1)
    rk = np.where(ok, rk, 0)
    rank_d[d] = np.minimum(rk, 32000)
    med_d[d] = mm
    U[d] = ok & (rk >= 21) & (rk <= 150) & (mm >= 1e5)
print("universe %.0fs; avg members %.1f" % (time.time() - t_start, U.sum(1)[U.any(1)].mean()))

bi = syms.index("BTCUSDT")
btc = np.nan_to_num(ret[:, bi].astype(np.float64))
btc_raw = ret[:, bi].astype(np.float64)
btcp = np.nan_to_num(retp[:, bi].astype(np.float64))
ew = np.zeros(T); ewp = np.zeros(T); nmem = np.zeros(T, np.int64)
for d in range(D):
    mem = np.nonzero(U[d])[0]
    if not len(mem):
        continue
    a, b = d * 24, min(T, d * 24 + 24)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ew[a:b] = np.nan_to_num(np.nanmean(ret[a:b][:, mem].astype(np.float64), axis=1))
        ewp[a:b] = np.nan_to_num(np.nanmean(retp[a:b][:, mem].astype(np.float64), axis=1))
    nmem[a:b] = len(mem)
B = np.ones((D, N), np.float32)
b_ew = np.zeros(D)
for d in range(D):
    h = d * 24
    if h < 240:
        continue
    l0 = max(0, h - 720)
    X = ret[l0:h].astype(np.float64); y = btc_raw[l0:h]
    vy = np.isfinite(y)
    V = np.isfinite(X) & vy[:, None]
    n = V.sum(0).astype(float)
    Xc = np.where(V, X, 0.0); Y = np.where(V, np.where(vy, y, 0.0)[:, None], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = (Xc * Y).sum(0) / n - Xc.sum(0) * Y.sum(0) / (n * n)
        var = (Y * Y).sum(0) / n - (Y.sum(0) / n) ** 2
        be = cov / var
    good = (n >= 240) & np.isfinite(be) & (var > 0)
    B[d] = np.where(good, be, 1.0).astype(np.float32)
    e = ew[l0:h]
    ve = vy & (nmem[l0:h] > 0)
    if ve.sum() >= 240:
        yy, ee = y[ve], e[ve]
        vv = yy.var()
        b_ew[d] = float(np.mean((ee - ee.mean()) * (yy - yy.mean())) / vv) if vv > 0 else 0.0
dayidx = np.arange(T) // 24
ew_resid = ew - b_ew[dayidx] * btc
ew_residp = ewp - b_ew[dayidx] * btcp
print("beta %.0fs" % (time.time() - t_start))
onboard = np.array([int(rmap[s].get("onboard") or -1) for s in syms], np.int64)
status = np.array([str(rmap[s].get("status") or "") for s in syms])
np.savez(CACHE, syms=np.array(syms), op=op, hi=hi, cl=cl, qv=qv, alive=alive, fh=fh, lh=lh,
         raw_first_ms=raw_first_ms, raw_firstvol_ms=raw_firstvol_ms, ret=ret, retp=retp, rng=rng, U=U, rank_d=rank_d, med_d=med_d,
         btc=btc, btcp=btcp, ew=ew, ewp=ewp, nmem=nmem, B=B, b_ew=b_ew, ew_resid=ew_resid, ew_residp=ew_residp,
         fund_h=fund_h, fund_j=fund_j, fund_r=fund_r, fund_iv=fund_iv, onboard=onboard, status=status, bi=bi, T=T, N=N)
print("saved %.0fs" % (time.time() - t_start))
