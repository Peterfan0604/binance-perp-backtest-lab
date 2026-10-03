# -*- coding: utf-8 -*-
import os, json, warnings
from rb_common import *
from rb_lib import *
import pandas as pd

set_idle()
P = load_panel(big=("cl", "qv", "ret", "retp"))
T = int(P["T"]); N = int(P["N"])
fh, lh = P["fh"], P["lh"]
em, dead = entry_max(P)
U, B = P["U"], P["B"]
ret, retp, qv, cl = P["ret"], P["retp"], P["qv"], P["cl"]
btcp, ewrp = P["btcp"], P["ew_residp"]
OUTJ = {}


def dedupe(t, j, d, H):
    o = np.lexsort((t, j)); t, j, d = t[o], j[o], d[o]
    keep = np.zeros(len(t), bool); pj, pb = -1, -10**12
    for i in range(len(t)):
        if j[i] != pj:
            pj, pb = j[i], -10**12
        if t[i] > pb and t[i] <= em[j[i]]:
            keep[i] = True; pb = min(t[i] + H - 1, lh[j[i]] - 1)
    return t[keep], j[keep], d[keep]


def fwd(t, j, d, H, beta=True):
    raw = np.zeros(len(t)); hed = np.zeros(len(t))
    for k in range(1, H + 1):
        rr = np.minimum(t + k, T - 1)
        ok = (t + k) <= lh[j]
        x = np.where(ok, np.nan_to_num(retp[rr, j].astype(float)), 0.0)
        bx = np.where(ok, btcp[rr] * (B[t // 24, j] if beta else 1.0) + ewrp[rr], 0.0)
        raw += d * x; hed += d * (x - bx)
    return raw, hed


def clus_t(x, cl):
    x = np.asarray(x, float); u, inv = np.unique(cl, return_inverse=True)
    e = x - x.mean(); s = np.bincount(inv, weights=e)
    v = (s ** 2).sum() / len(x) ** 2
    return float(x.mean() / np.sqrt(v)) if v > 0 else 0.0


fbar = P["fund_h"].astype(np.int64) - 1
fj = P["fund_j"].astype(np.int64); fr = P["fund_r"]; fiv = P["fund_iv"]
ok = (fbar >= 0) & (fbar <= T - 2)
fbar, fj, fr, fiv = fbar[ok], fj[ok], fr[ok], fiv[ok]
r8 = fr * 8.0 / np.maximum(fiv, 1.0)
m = (np.abs(r8) >= 0.001)
fbar, fj, r8, fiv = fbar[m], fj[m], r8[m], fiv[m]
m = U[fbar // 24, fj] & np.isfinite(cl[fbar, fj]) & P["alive"][fbar, fj]
fbar, fj, r8, fiv = fbar[m], fj[m], r8[m], fiv[m]
print("F candidates (|r8|>=0.1%, in universe):", len(fbar))
tF, jF, dF = dedupe(fbar, fj, -np.sign(r8).astype(int), 24)
print("F events after dedupe (official 17,235):", len(tF))
raw, hed = fwd(tF, jF, dF.astype(float), 24)
yr = pd.to_datetime(H0 + tF * HOUR, unit="ms", utc=True).year.values
day = tF // 24
rows = []
for name, msk in (("全部", np.ones(len(tF), bool)), ("做多(負費率)", dF > 0), ("做空(正費率)", dF < 0)):
    rows.append(dict(grp=name, n=int(msk.sum()), raw_mean=float(raw[msk].mean()), hed_mean=float(hed[msk].mean()), hed_median=float(np.median(hed[msk])),
                     t_day=clus_t(hed[msk], day[msk]), frac_pos=float((hed[msk] > 0).mean())))
for y in sorted(set(yr)):
    for name, msk in (("做多", (dF > 0) & (yr == y)), ("做空", (dF < 0) & (yr == y))):
        if msk.sum() >= 30:
            rows.append(dict(grp="%d %s" % (y, name), n=int(msk.sum()), raw_mean=float(raw[msk].mean()), hed_mean=float(hed[msk].mean()),
                             hed_median=float(np.median(hed[msk])), t_day=clus_t(hed[msk], day[msk]), frac_pos=float((hed[msk] > 0).mean())))
Fdf = pd.DataFrame(rows)
print(Fdf.round(4).to_string())
OUTJ["F"] = Fdf.to_dict(orient="records")
pre = np.array([float(cl[t_, j_] / cl[max(t_ - 24, 0), j_] - 1) if t_ >= 24 else np.nan for t_, j_ in zip(tF, jF)])
okp = np.isfinite(pre)
OUTJ["F_pre"] = dict(corr_dir_pre=float(np.corrcoef(dF[okp], pre[okp])[0, 1]), mean_dir_pre=float((dF[okp] * pre[okp]).mean()))
print("F: corr(方向, 事件前24h報酬) %.3f;方向 × 前24h 平均 %.4f" % (OUTJ["F_pre"]["corr_dir_pre"], OUTJ["F_pre"]["mean_dir_pre"]))
dfF = pd.DataFrame(dict(j=jF, hed=hed, d=dF))
per_coin = dfF.groupby("j").hed.mean()
OUTJ["F_coin_equal"] = dict(n_coins=int(len(per_coin)), mean=float(per_coin.mean()), median=float(per_coin.median()), frac_neg=float((per_coin < 0).mean()),
                            t=float(per_coin.mean() / (per_coin.std(ddof=1) / np.sqrt(len(per_coin)))))
print("F 每檔等權:", OUTJ["F_coin_equal"])
ivF = np.zeros(len(tF))
key_all = fbar * N + fj
o = np.argsort(key_all); ks = key_all[o]
pos = np.searchsorted(ks, tF * N + jF)
ivF = fiv[o][np.minimum(pos, len(ks) - 1)]
for iv in (1.0, 4.0, 8.0):
    msk = np.isclose(ivF, iv)
    if msk.sum():
        print("F 間隔 %gh: n %d 避險後平均 %.4f t %.2f" % (iv, msk.sum(), hed[msk].mean(), clus_t(hed[msk], day[msk])))
        OUTJ["F_iv%g" % iv] = dict(n=int(msk.sum()), mean=float(hed[msk].mean()), t=clus_t(hed[msk], day[msk]))

tR_, jR_, zR_, rR_ = [], [], [], []
for c0 in range(0, N, 48):
    cols = np.arange(c0, min(N, c0 + 48))
    R = pd.DataFrame(ret[:, cols].astype(np.float64))
    sig = R.rolling(168, min_periods=100).std().shift(1).values
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.abs(R.values) / sig
    hit = np.isfinite(z) & (z >= 4.0)
    ti, ci = np.nonzero(hit)
    tR_.append(ti); jR_.append(cols[ci]); zR_.append(z[ti, ci]); rR_.append(R.values[ti, ci])
tR = np.concatenate(tR_).astype(np.int64); jR = np.concatenate(jR_).astype(np.int64); rR = np.concatenate(rR_)
k = (tR <= T - 2) & (tR >= 168) & U[tR // 24, jR]
tR, jR, rR = tR[k], jR[k], rR[k]
vr = np.full(len(tR), np.nan)
for c0 in range(0, len(tR), 20000):
    s_ = slice(c0, min(len(tR), c0 + 20000))
    idx = tR[s_][:, None] - np.arange(168, 0, -1)[None, :]
    W = qv[idx, jR[s_][:, None]].astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(W, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        vr[s_] = qv[tR[s_], jR[s_]] / med
k = np.nan_to_num(vr) >= 3.0
print("R candidates 4σ in universe:", len(tR), " with vol 3x:", int(k.sum()))
tR, jR, dR = dedupe(tR[k], jR[k], -np.sign(rR[k]).astype(int), 12)
print("R events after dedupe (official 30,642):", len(tR))
ks_ = np.arange(-12, 13)
curves = {}
for name, msk in (("全部", np.ones(len(tR), bool)), ("上漲衝擊→做空", dR < 0), ("下跌衝擊→做多", dR > 0)):
    vals = []
    for kk in ks_:
        r_ = tR[msk] + kk
        okk = (r_ >= 1) & (r_ <= T - 1)
        x = ret[r_[okk], jR[msk][okk]].astype(float) * dR[msk][okk]
        vals.append(float(np.nanmean(x)))
    cum = np.cumsum(vals); base = cum[12]
    curves[name] = {int(kk): float(c - base) for kk, c in zip(ks_, cum)}
    print("R 曲線", name, "n", int(msk.sum()), {kk: round(curves[name][kk] * 100, 3) for kk in (-12, -1, 0, 1, 2, 4, 8, 12)})
OUTJ["R_curve"] = curves
rawR, hedR = fwd(tR, jR, dR.astype(float), 12)
dayR = tR // 24
for name, msk in (("全部", np.ones(len(tR), bool)), ("做空(上漲衝擊)", dR < 0), ("做多(下跌衝擊)", dR > 0)):
    print("R 12h 成交報酬(下一根開盤進場)%s: n %d 原始 %.4f 避險後 %.4f t %.2f" % (name, msk.sum(), rawR[msk].mean(), hedR[msk].mean(), clus_t(hedR[msk], dayR[msk])))
    OUTJ["R_fwd_" + name] = dict(n=int(msk.sum()), raw=float(rawR[msk].mean()), hed=float(hedR[msk].mean()), t=clus_t(hedR[msk], dayR[msk]))
json.dump(OUTJ, open(os.path.join(OUT, "rb_fr.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("done")
