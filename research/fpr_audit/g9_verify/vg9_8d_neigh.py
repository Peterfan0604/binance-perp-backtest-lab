# -*- coding: utf-8 -*-
from vg9_fast import *

w = real_seg(); a, b, lo = w["a"], w["b"], w["lo"]; D0, p0 = w["seg"][0][0], w["seg"][0][1]; D1, p1 = w["seg"][1][0], w["seg"][1][1]
C0, C1 = a.c.to_numpy(), b.c.to_numpy()


def pfs(c, D, px, lo, thr=5, tl=200, ex=5, rl=2, mh=10, sides=(1, -1)):
    r = rsi_f(c, rl) if rl == 2 else rsi(c, rl); m, s = sma(c, tl), sma(c, ex); v = []
    for sd in sides:
        E = (c > m) & (r < thr) if sd > 0 else (c < m) & (r > 100 - thr); X = (c > s) if sd > 0 else (c < s)
        I, J = leg(np.flatnonzero(E), np.flatnonzero(X).tolist(), mh, len(c), lo, True)
        if len(I): v.append(sd * (px[J] / px[I] - 1) - (FUND * (D[J] - D[I]).astype(int) if sd > 0 else 0) - BASE)
    return np.concatenate(v) if v else np.array([0.0])


both = lambda **k: (pfs(C0, D0, p0, 0, **k), pfs(C1, D1, p1, lo, **k))
def pr(nm, xs):
    print("%-10s" % nm, "  ".join("%s: %.2f(%d)/%.2f(%d)" % (k, pf(x), len(x), pf(y), len(y)) for k, (x, y) in xs))
print("PF 1994–2010(n)/2010–2026(n);C = RSI2<5、SMA200、SMA5 出場、10 日")
pr("RSI 門檻", [(t, both(thr=t)) for t in (1, 2, 3, 4, 4.5, 5, 5.5, 6, 7, 8, 10, 15)])
pr("趨勢線", [(t, both(tl=t)) for t in (50, 100, 150, 180, 190, 200, 210, 220, 250, 300)])
pr("出場均線", [(t, both(ex=t)) for t in (2, 3, 4, 5, 6, 7, 8, 10, 15)])
pr("RSI 長度", [(t, both(rl=t, thr=q)) for t, q in ((2, 5), (3, 10), (3, 15), (4, 20), (5, 25))])
pr("最長持有", [(t, both(mh=t)) for t in (3, 5, 7, 8, 10, 12, 15, 20, 60)])
G = [(t, m, e, both(thr=t, tl=m, ex=e)) for t in (2, 3, 4, 5, 6, 8, 10) for m in (100, 150, 200, 250) for e in (3, 4, 5, 6, 8)]
g1, g2 = np.array([pf(q[3][0]) for q in G]), np.array([pf(q[3][1]) for q in G])
print("鄰近網格 %d 格:1994–2010 PF 中位 %.2f(四分位 %.2f~%.2f);2010–2026 中位 %.2f(%.2f~%.2f),≥2 的 %d%%,兩段都 ≥2 的 %d%%;C 在 2010 後排第 %.0f%% 分位" % (len(G), np.median(g1), *np.quantile(g1, [.25, .75]), np.median(g2), *np.quantile(g2, [.25, .75]), 100 * (g2 >= 2).mean(), 100 * ((g1 >= 2) & (g2 >= 2)).mean(), 100 * (g2 <= 2.1319).mean()))
n5 = [q for q in G if q[0] in (4, 5, 6) and q[1] in (150, 200, 250) and q[2] in (4, 5, 6)]; h = np.array([pf(q[3][1]) for q in n5]); print("  緊鄰 27 格(門檻 4–6 × 150–250 × 出場 4–6):2010 後 中位 %.2f 範圍 %.2f~%.2f ≥2 的 %d 格" % (np.median(h), h.min(), h.max(), (h >= 2).sum()))
f = feats_f(C1); B = book([w["seg"][1]], [C])[C]; i, j, s, v = B["i"], B["j"], B["side"], B["net"]
osc = np.where(s > 0, f["r2"][i], 100 - f["r2"][i]); q = np.argsort(osc)
print("進場 RSI2(空單取 100−RSI2)分組 2010–2026:", {("%.1f~%.1f" % (x, y)): "n%d PF %.2f 平均 %+.1f%%" % ((osc >= x).astype(int) @ (osc < y), pf(v[(osc >= x) & (osc < y)]), 100 * v[(osc >= x) & (osc < y)].mean()) for x, y in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5))})
