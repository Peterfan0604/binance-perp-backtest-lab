# -*- coding: utf-8 -*-
from vg9_fast import *

w = real_seg(); B = book(w["seg"], FAM); o, picks = walkf(B, FAM); op, _ = walkf(B, PURE)
S = {}
for nm, k in (("C", C), ("R", R)):
    b = B[k]
    for q, t in ((0, "94–10"), (1, "10–26")):
        m = b["seg"] == q; S[nm + " " + t] = (b["day"][m], b["side"][m], b["net"][m])
wd, ws, wv = o[1]; n = wd >= np.datetime64("2010-03-11"); S["走查144 全"] = (wd, ws, wv); S["走查144 10–26"] = (wd[n], ws[n], wv[n])
wd, ws, wv = op[1]; n = wd >= np.datetime64("2010-03-11"); S["走查48 10–26"] = (wd[n], ws[n], wv[n])


def cstar(v, target):
    lo, hi = 0.0, 0.2
    if pf(v) < target: return np.nan
    for _ in range(60):
        m = (lo + hi) / 2; lo, hi = (m, hi) if pf(v - m) > target else (lo, m)
    return lo


print("== A. 成本 / 滑價要多大(每筆來回總成本,含基準 0.14%)")
for k, (d, s, v) in S.items():
    print("  %-14s n %3d PF %.2f | PF=2 於來回 %.2f%%(每邊多 %.2f%%)| PF=1.5 於 %.2f%% | PF=1 於 %.2f%%" % (k, len(v), pf(v), (cstar(v, 2) + BASE) * 100, cstar(v, 2) * 50, (cstar(v, 1.5) + BASE) * 100, (cstar(v, 1) + BASE) * 100))
print("== B. 少數大賺")
for k, (d, s, v) in S.items():
    x = np.sort(v)[::-1]; g = x[x > 0].sum(); y = pd.Series(v).groupby(d.astype("datetime64[Y]").astype(int) + 1970).sum().sort_values(ascending=False)
    yy = d.astype("datetime64[Y]").astype(int) + 1970; best = y.index[0]
    print("  %-14s 去掉最好 1/2/3/5 筆 PF %s | 最好 5 筆占總獲利 %.0f%% | 去掉最好一年(%d)PF %.2f | 去掉最好與最差各 5%%:%.2f | 最好一筆 %+.0f%%" % (k, "/".join("%.2f" % pf(x[j:]) for j in (1, 2, 3, 5)), 100 * x[:5].sum() / g, best, pf(v[yy != best]), pf(x[int(np.ceil(.05 * len(x))):-int(np.ceil(.05 * len(x)))]), x[0] * 100))
print("== C. 分期(PF(筆數))")
for k, (d, s, v) in S.items():
    if "94" in k: continue
    y = d.astype("datetime64[Y]").astype(int) + 1970; r = []
    for a in (2010, 2012, 2015, 2018, 2020, 2022): r.append("%d後 %.2f(%d)" % (a, pf(v[y >= a]), (y >= a).sum()))
    print("  %-14s %s" % (k, "  ".join(r))); print("      只多:", "  ".join("%d後 %.2f(%d)" % (a, pf(v[(y >= a) & (s > 0)]), ((y >= a) & (s > 0)).sum()) for a in (2010, 2015, 2020)), " 只空:", "  ".join("%d後 %.2f(%d)" % (a, pf(v[(y >= a) & (s < 0)]), ((y >= a) & (s < 0)).sum()) for a in (2010, 2015, 2020)))
print("== D. 自助重抽(逐筆 / 依半年整群)P(PF≥2)")
rg = np.random.default_rng(3)
for k, (d, s, v) in S.items():
    x = v[rg.integers(0, len(v), (20000, len(v)))]; g = np.clip(x, 0, None).sum(1) / np.maximum(-np.clip(x, None, 0).sum(1), 1e-9)
    c = pd.factorize(d.astype("datetime64[M]").astype(int) // 6)[0]; G = np.bincount(c, np.clip(v, 0, None)); L = np.bincount(c, np.clip(-v, 0, None)); q = rg.integers(0, len(G), (20000, len(G))); g2 = G[q].sum(1) / np.maximum(L[q].sum(1), 1e-9)
    print("  %-14s 逐筆 95%% [%.2f, %.2f] P≥2 %.0f%% P≥1.5 %.0f%% | 半年整群 95%% [%.2f, %.2f] P≥2 %.0f%% P≥1.5 %.0f%%" % (k, *np.quantile(g, [.025, .975]), 100 * (g >= 2).mean(), 100 * (g >= 1.5).mean(), *np.quantile(g2, [.025, .975]), 100 * (g2 >= 2).mean(), 100 * (g2 >= 1.5).mean()))
print("== E. 合成三倍對真 SOXL(2010–2026)")
b = w["b"]; lo = w["lo"]; px3 = synth3(b["c"].to_numpy(), b.index, w["irx"]); sx = w["soxl"].to_numpy(); r3, rs = px3[lo + 1:] / px3[lo:-1] - 1, sx[lo + 1:] / sx[lo:-1] - 1
print("  日報酬相關 %.4f,合成−真實 平均 %.4f%%/日,標準差 %.2f%%" % (np.corrcoef(r3, rs)[0, 1], (r3 - rs).mean() * 100, (r3 - rs).std() * 100))
Dd = b.index.to_numpy().astype("datetime64[D]"); Bs = book([(Dd, px3, w["seg"][1][2], lo)], [C, R])
for k, nm in ((C, "C"), (R, "R")): print("  %s 合成 PF %.2f 對 真 SOXL %.2f" % (nm, pf(Bs[k]["net"]), pf(B[k]["net"][B[k]["seg"] == 1])))
a = w["a"]
for nm, fee in (("融資/費用 0", None), ("融資+2%/年", .02), ("融資+5%/年", .05)):
    r = a["c"].pct_change().to_numpy(); y = w["irx"]["c"].reindex(w["irx"].index.union(a.index)).ffill().reindex(a.index).to_numpy() / 100; p = np.ones(len(r))
    ch = np.zeros(len(r)) if fee is None else (2 * y + .0095 + fee) / 252
    p[1:] = np.cumprod(1 + 3 * r[1:] - ch[1:]); Bz = book([(w["seg"][0][0], p, w["seg"][0][2], 0)], [C, R]); print("  1994–2010 %s:C %.2f R %.2f" % (nm, pf(Bz[C]["net"]), pf(Bz[R]["net"])))
for lev in (1, 2, 3):
    p = synth3(a["c"].to_numpy(), a.index, w["irx"], lev=lev); Bz = book([(w["seg"][0][0], p, w["seg"][0][2], 0)], [C, R]); print("  1994–2010 %d 倍:C %.2f(平均 %.2f%%) R %.2f" % (lev, pf(Bz[C]["net"]), Bz[C]["net"].mean() * 100, pf(Bz[R]["net"])))
