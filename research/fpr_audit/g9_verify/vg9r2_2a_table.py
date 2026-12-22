# -*- coding: utf-8 -*-
import json
from vg9_fast import *

w = real_seg(); B = book(w["seg"], [C, R], last=True); J = json.load(open(OUT + "/g9d_stress.json", encoding="utf-8")); bad = []
yr = lambda d: d.astype("datetime64[Y]").astype(int) + 1970


def cmp(nm, mine, theirs, tol=.005):
    ok = abs(mine - theirs) <= tol
    if not ok: bad.append((nm, mine, theirs))
    return "%s %.3f/%.3f%s" % (nm, mine, theirs, "" if ok else " ★不同")


def cell(q, key, th=None, ma=200, ex=5, mh=10):
    d = w["a"] if q == 0 else w["b"]; c = d.c.to_numpy(); D, px, _, lo = w["seg"][q]; f = feats_f(c); m, s = sma(c, ma), sma(c, ex); v = []
    with np.errstate(invalid="ignore"):
        a, b = (f["r2"] < th, f["r2"] > 100 - th) if key == "C" else (f["z3"] < -th, f["z3"] > th)
        for sd, E, X in ((1, (c > m) & a, c > s), (-1, (c < m) & b, c < s)):
            I, K = leg(np.flatnonzero(E), np.flatnonzero(X).tolist(), mh, len(c), lo, True)
            if len(I): v.append(sd * (px[K] / px[I] - 1) - (FUND * (D[K] - D[I]).astype(int) if sd > 0 else 0) - BASE)
    return np.concatenate(v)


for nm, key, base, near in (("C", C, 5, (4, 5, 6)), ("R", R, 1.25, (1.1, 1.25, 1.4))):
    b = B[key]; m = b["seg"] == 1; v, s, y = b["net"][m], b["side"][m], yr(b["day"][m]); r = J[nm]; o = []
    for k, (p, n) in r["2010 年後分期"].items():
        a, z = (int(t) for t in k.split("–")); q = (y >= a) & (y <= z); o.append(cmp(k, pf(v[q]), p)); assert q.sum() == n, (k, q.sum(), n)
    q = y >= 2015; o += [cmp("2015後多", pf(v[q & (s > 0)]), r["2015 年後多 / 空"][0][0]), cmp("2015後空", pf(v[q & (s < 0)]), r["2015 年後多 / 空"][1][0])]
    x = np.sort(v)[::-1]; o += [cmp("去2", pf(x[2:]), r["去掉最好 2 / 5 筆"][0]), cmp("去5", pf(x[5:]), r["去掉最好 2 / 5 筆"][1])]
    e = next(t for t in np.arange(0, .05, .0001) if pf(v - t) < 2); o.append(cmp("成本餘裕%", e * 100, r["跌破 2 的額外來回成本"] * 100))
    for t, p in r["門檻"].items(): o.append(cmp("門檻" + t, pf(cell(1, nm, float(t))), p))
    for t, p in r["出場均線"].items(): o.append(cmp("出場" + t, pf(cell(1, nm, base, ex=int(t))), p))
    for q, k in ((0, "1994–2010"), (1, "2010–2026")):
        g = np.array([pf(cell(q, nm, t, a, e)) for t in near for a in (150, 200, 250) for e in (4, 5, 6)]); z = r["緊鄰 27 格"][k]; o += [cmp("27格中位" + k, np.median(g), z["median"]), cmp("最低", g.min(), z["min"]), cmp("最高", g.max(), z["max"])]; assert (g >= 2).sum() == z["ge2"], (k, (g >= 2).sum(), z["ge2"])
    print(nm, "全段 PF %.3f n%d |" % (pf(v), len(v)), " ".join(o))
print("不同的格數:", len(bad), bad)
for nm, T in (("C", (3, 4, 5, 6, 8, 10)), ("R", (.75, 1, 1.25, 1.5, 1.75))):
    for q in (0, 1):
        g = np.array([pf(cell(q, nm, t, a, e)) for t in T for a in (100, 150, 200, 250) for e in (3, 5, 7, 10)]); print(nm, ("1994–2010", "2010–2026")[q], "較寬 %d 格 中位 %.2f(10–90%% %.2f~%.2f)≥2 %.0f%%" % (len(g), np.median(g), *np.quantile(g, [.1, .9]), 100 * (g >= 2).mean()))
L = yf("SOXL"); L = L[L.index >= SPLIT]; D = L.index.to_numpy().astype("datetime64[D]"); Z = book([(D, L.c.to_numpy(), prep(feats_f(L.c.to_numpy())), 0)], [C, R], last=True); print("訊號用 SOXL 自己:C %.3f(%d) R %.3f(%d)" % (pf(Z[C]["net"]), len(Z[C]["net"]), pf(Z[R]["net"]), len(Z[R]["net"])))
for o in ("rsi5", "rsi10", "ibs10", "ibs20", "3d", "hl10", "hl20"):
    k = (o, "200", "sma5"); q = book(w["seg"], [k], last=True)[k]; print("  %s 2010後 %.3f" % (o, pf(q["net"][q["seg"] == 1])), end="")
print()
b = B[C]; m = b["seg"] == 1; v, y = b["net"][m], yr(b["day"][m]); rg = np.random.default_rng(1); n1, n2 = (y <= 2014).sum(), ((y >= 2015) & (y <= 2019)).sum(); real = (pf(v[:n1]), pf(v[n1:n1 + n2]), pf(v[n1 + n2:])); N = 40000; P = np.array([rg.permutation(v) for _ in range(N)])
g = lambda x: np.clip(x, 0, None).sum(1) / np.maximum(-np.clip(x, None, 0).sum(1), 1e-9); a, bb, c = g(P[:, :n1]), g(P[:, n1:n1 + n2]), g(P[:, n1 + n2:])
print("C 三段 PF %.2f / %.2f / %.2f;順序打亂後:三段單調下降且頭尾比 ≥ 實際的機率 %.3f;只看前段 ÷ 後段 ≥ 實際 %.3f;後段(32 筆)PF ≤ 1.55 的機率 %.3f;每筆平均前後差 t = %.2f" % (*real, np.mean((a > bb) & (bb > c) & (a / c >= real[0] / real[2])), np.mean(a / c >= real[0] / real[2]), np.mean(c <= real[2]), (v[:n1].mean() - v[n1 + n2:].mean()) / np.sqrt(v[:n1].var(ddof=1) / n1 + v[n1 + n2:].var(ddof=1) / (len(v) - n1 - n2))))
