# -*- coding: utf-8 -*-
import math
import numpy as np


def fill_returns(panel, close, alive):
    o = np.asarray(panel["open"], dtype=np.float32)
    nxt = np.full(o.shape, np.nan, dtype=np.float32)
    nxt[:-1] = o[1:]
    lastbar = alive.copy()
    lastbar[:-1] &= ~alive[1:]
    nxt[lastbar] = close[lastbar]
    with np.errstate(divide="ignore", invalid="ignore"):
        rp = (nxt / o - 1.0).astype(np.float32)
    rp[~alive] = np.nan
    rp[~np.isfinite(rp)] = np.nan
    return rp


def null_center_gross(stats, cid, gross_id):
    g = stats[gross_id(cid)]
    return max(g["mean"], 0.0)


def max_z_threshold_v2(null, ids, stats, gross_id, pct=95.0):
    z = []
    for i in ids:
        g = np.asarray(null[gross_id(i)], dtype=float)
        sd = float(stats[gross_id(i)]["sd"])
        z.append((g - max(float(stats[gross_id(i)]["mean"]), 0.0)) / (sd if sd > 0 else 1.0))
    zmax = np.max(np.vstack(z), axis=0)
    return float(np.percentile(zmax, pct)), zmax


def f_increment_t(prep, t, j, d, H, cluster="day"):
    T = prep["T"]
    ret, btc = prep["ret"], prep["btc"]
    t = np.asarray(t, dtype=np.int64); j = np.asarray(j, dtype=np.int64)
    B = prep["B"][t // 24, j].astype(np.float64)
    y = np.zeros(len(t))
    for k in range(1, int(H) + 1):
        rr = np.minimum(t + k, T - 1)
        ok = (t + k) <= prep["last_hour"][j]
        y += np.where(ok, np.nan_to_num(ret[rr, j].astype(np.float64)) - B * btc[rr], 0.0)
    c = prep["close"]
    with np.errstate(divide="ignore", invalid="ignore"):
        r24 = c[t, j].astype(np.float64) / c[np.maximum(t - 24, 0), j].astype(np.float64) - 1.0
    sd = np.array([np.nanstd(ret[max(0, ti - 168):ti, ji].astype(np.float64)) for ti, ji in zip(t, j)]) * math.sqrt(24.0)
    cs_ew = np.concatenate([[0.0], np.cumsum(prep["ew"])])
    ew24 = cs_ew[t + 1] - cs_ew[np.maximum(t - 23, 0)]
    x2 = -np.nan_to_num((r24 - ew24) / sd)
    X = np.column_stack([np.ones(len(t)), np.asarray(d, dtype=np.float64), x2])
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    X, y, cl = X[ok], y[ok], (t[ok] // 24)
    iXtX = np.linalg.inv(X.T @ X)
    b = iXtX @ (X.T @ y)
    e = y - X @ b
    u = np.unique(cl, return_inverse=True)[1]
    G = np.zeros((u.max() + 1, X.shape[1]))
    np.add.at(G, u, X * e[:, None])
    V = iXtX @ (G.T @ G) @ iXtX
    return float(b[1] / math.sqrt(V[1, 1]))


def simulate_net(prep, t, j, d, H, fee=0.0005, slip=0.0002, n_min=10):
    import hourly_lab as hl
    T, N = prep["T"], prep["N"]
    lh = prep["last_hour"]
    t = np.asarray(t, dtype=np.int64); j = np.asarray(j, dtype=np.int64); d = np.asarray(d, dtype=np.float64)
    b = np.minimum(t + int(H) - 1, lh[j] - 1)
    ok = b >= t
    t, j, d, b = t[ok], j[ok], d[ok], b[ok]
    if len(t) == 0:
        return None
    base = hl.simulate(prep, t, j, d, H, fee=fee, slip=slip)
    lens = (b - t + 1).astype(np.int64)
    starts = np.cumsum(lens) - lens
    M = int(lens.sum())
    offs = np.arange(M, dtype=np.int64) - np.repeat(starts, lens)
    rows = np.repeat(t, lens) + offs
    jj = np.repeat(j, lens)
    n = np.bincount(rows, minlength=T).astype(np.float64)
    w = np.repeat(d, lens) / np.maximum(n[rows], n_min)
    key = rows * N + jj
    uk, inv = np.unique(key, return_inverse=True)
    W = np.bincount(inv, weights=w)
    rk, ck = uk // N, uk % N
    o = np.lexsort((rk, ck))
    rk, ck, W = rk[o], ck[o], W[o]
    contig = np.zeros(len(rk), dtype=bool)
    contig[1:] = (ck[1:] == ck[:-1]) & (rk[1:] == rk[:-1] + 1)
    prevW = np.zeros(len(rk))
    prevW[contig] = W[np.nonzero(contig)[0] - 1]
    ret, rg = prep["ret"], prep["rng"]
    rcur = np.nan_to_num(ret[rk, ck].astype(np.float64))
    turn = np.abs(W - prevW * (1.0 + rcur))
    endrun = np.ones(len(rk), dtype=bool)
    endrun[:-1] = ~contig[1:]
    xr, xc = rk[endrun] + 1, ck[endrun]
    xr = np.minimum(xr, T - 1)
    rx = np.nan_to_num(ret[xr, xc].astype(np.float64))
    tx = np.abs(W[endrun] * (1.0 + rx))
    rh = np.nan_to_num(rg[rk, ck].astype(np.float64))
    rxg = np.nan_to_num(rg[xr, xc].astype(np.float64))
    out = dict(base)
    out["cost_fix"] = np.bincount(rk, weights=turn * (fee + slip), minlength=T) + np.bincount(xr, weights=tx * (fee + slip), minlength=T)
    out["cost_rng"] = np.bincount(rk, weights=turn * rh, minlength=T) + np.bincount(xr, weights=tx * rxg, minlength=T)
    return out


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, r"C:\Users\peter\Documents\Claude\Projects\Financial Analysis\binanceTradeGUI\backtst")
    sys.path.insert(0, r"C:\Users\peter\Documents\Claude\Projects\Financial Analysis\binanceTradeGUI\backtst\fpr_audit")
    import hl_fpr, hourly_lab as hl
    fails = []

    def check(name, ok):
        print(("  ok   " if ok else "  FAIL ") + name)
        if not ok:
            fails.append(name)
    pnl = hl_fpr.world(300001, with_open=True, T=4000, N0=60, n_new=20)
    opn = pnl.pop("open")
    prep = hl.prepare(pnl, rank_lo=6, rank_hi=50, min_qvol=0.0)
    rp = fill_returns(dict(open=opn), prep["close"], prep["alive"])
    a = prep["ret"][2:-2]; b = rp[2:-2]
    m = np.isfinite(a) & np.isfinite(b)
    check("P1:無反彈世界 retp == ret(open = 前一根收盤)", np.allclose(a[m], b[m], atol=1e-6))
    pnl = hl_fpr.world(300002, with_open=True, T=4000, N0=60, n_new=20, spike_rate=3.0)
    opn = pnl.pop("open")
    prep = hl.prepare(pnl, rank_lo=6, rank_hi=50, min_qvol=0.0)
    rp = fill_returns(dict(open=opn), prep["close"], prep["alive"])
    big = np.nan_to_num(np.abs(prep["ret"])) > 0.09
    nxt = np.zeros_like(big); nxt[1:] = big[:-1]
    check("P1:尖刺下一根的收盤報酬 |r| 大、填價報酬 |r| 小", float(np.nanmean(np.abs(prep["ret"][nxt]))) > 3 * float(np.nanmean(np.abs(rp[nxt]))))
    for scen, kw, want in (("W4_reversal", dict(), "≈0"), ("P2_f", dict(f_edge=0.02), ">0")):
        P = dict(hl_fpr.SCEN[scen]); P.pop("fix_open", None); P.pop("fix_sflip", None); P.update(kw)
        pnl = hl_fpr.world(300003, **P)
        prep = hl.prepare(pnl, rank_lo=21, rank_hi=150, min_qvol=1e5)
        cfg = dict(q=0.001, H=24)
        t, j, d = hl.events_for(prep, "F", cfg)
        tv = f_increment_t(prep, t, j, d, 24)
        print("     %s F 事件 %d、t(b1 | R24 − EW24) = %+.2f" % (scen, len(t), tv))
        check("P4:%s 的 t %s" % (scen, want), (abs(tv) < 2.5) if want == "≈0" else (tv > 2.0))
    pnl = hl_fpr.world(300004, T=6000, N0=80, n_new=20)
    prep = hl.prepare(pnl, rank_lo=6, rank_hi=60, min_qvol=0.0)
    for fam, p in (("R", dict(k=4.0, H=12)), ("F", dict(q=0.001, H=24))):
        t, j, d = hl.events_for(prep, fam, p)
        s0_ = hl.simulate(prep, t, j, d, p["H"])
        s1_ = simulate_net(prep, t, j, d, p["H"])
        o = np.lexsort((t, j))
        reent = int(((j[o][1:] == j[o][:-1]) & (t[o][1:] == t[o][:-1] + p["H"])).sum())
        same_g = np.allclose(s0_["gross"], s1_["gross"])
        c0, c1 = float(s0_["cost_fix"].sum()), float(s1_["cost_fix"].sum())
        print("     %s 事件 %d、同幣接續 %d、固定成本 原版 %.4f → 淨額版 %.4f" % (fam, len(t), reent, c0, c1))
        check("P5:%s 毛報酬相同、成本不增加%s" % (fam, "、有接續時較低" if reent else "、無接續時相同"),
              same_g and c1 <= c0 + 1e-9 and ((c1 < c0 - 1e-9) if reent else abs(c1 - c0) < 1e-9))
    print("patches_ar37 自我檢查:%d 項失敗" % len(fails))
