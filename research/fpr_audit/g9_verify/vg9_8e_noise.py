# -*- coding: utf-8 -*-
from vg9_fast import *

w = real_seg(); rg = np.random.default_rng(5)
SEG = []
for q, d in enumerate((w["a"], w["b"])):
    c = d.c.to_numpy(); n = len(c); lr = np.concatenate([[0], np.diff(np.log(c))]); g = np.diff(c); u, dn = np.maximum(g, 0), np.maximum(-g, 0)
    from scipy.signal import lfilter
    au = np.concatenate([[0], lfilter([.5], [1, -.5], u, zi=[.5 * u[0]])[0]]); ad = np.concatenate([[0], lfilter([.5], [1, -.5], dn, zi=[.5 * dn[0]])[0]])
    cs = np.concatenate([[0], np.cumsum(c)]); s4 = np.full(n, np.nan); s4[4:] = cs[4:n] - cs[:n - 4]; s199 = np.full(n, np.nan); s199[199:] = cs[199:n] - cs[:n - 199]
    m19 = pd.Series(lr).rolling(19).sum().shift(1).to_numpy(); q19 = pd.Series(lr ** 2).rolling(19).sum().shift(1).to_numpy(); vol = pd.Series(lr).rolling(20).std().bfill().to_numpy()
    SEG.append((c, w["seg"][q][0], w["seg"][q][1], w["seg"][q][3], au, ad, s4, s199, m19, q19, vol))


def run(S, k, fill=True, bias=0.0):
    c, D, px, lo, au, ad, s4, s199, m19, q19, vol = S; e = rg.normal(0, 1, len(c)) * k * vol; pc = np.concatenate([[c[0]], c[:-1]]); q = c * (1 + e); g = q - pc
    A = (np.concatenate([[0], au[:-1]]) + np.maximum(g, 0)) / 2; Z = (np.concatenate([[0], ad[:-1]]) + np.maximum(-g, 0)) / 2; r2 = 100 * A / np.maximum(A + Z, 1e-12)
    lq = np.log(q / pc); mu = (m19 + lq) / 20; sd = np.sqrt(np.maximum((q19 + lq ** 2 - 20 * mu ** 2) / 19, 1e-12)); z3 = np.full(len(c), np.nan); z3[3:] = np.log(q[3:] / c[:-3]) / (sd[3:] * np.sqrt(3))
    up, dn, xl, xs = q > (s199 + q) / 200, q < (s199 + q) / 200, q > (s4 + q) / 5, q < (s4 + q) / 5; p = px * (1 + 3 * e) if fill else px; o = {}
    for nm, (E1, E2) in (("C", (up & (r2 < 5), dn & (r2 > 95))), ("R", (up & (z3 < -1.25), dn & (z3 > 1.25)))):
        v = []; ids = []
        for s, E, X in ((1, E1, xl), (-1, E2, xs)):
            I, J = leg(np.flatnonzero(E), np.flatnonzero(X).tolist(), 10, len(c), lo, True)
            if len(I): v.append(s * (p[J] / p[I] - 1) - (FUND * (D[J] - D[I]).astype(int) if s > 0 else 0) - BASE - bias); ids += [(i, s) for i in I]
        o[nm] = (pf(np.concatenate(v)), set(ids))
    return o


base = [run(S, 0) for S in SEG]; print("自檢(誤差 0):", [(round(b["C"][0], 3), round(b["R"][0], 3)) for b in base])
for k in (.01, .02, .03, .057, .08, .12):
    r = {(q, nm): [] for q in (0, 1) for nm in "CR"}; ch = []
    for _ in range(400):
        for q in (0, 1):
            o = run(SEG[q], k)
            for nm in "CR": r[(q, nm)].append(o[nm][0])
            if q == 1: ch.append(len(o["C"][1] ^ base[1]["C"][1]))
    print("誤差 k=%.3f(2010 後平均 %.2f%%、永續期 %.2f%%)" % (k, k * SEG[1][10][SEG[1][3]:].mean() * 100, k * 3.81), " | ".join("%s %s 中位 %.2f [%.2f~%.2f] ≥2 %.0f%%" % (nm, ("94–10", "10–26")[q], np.median(v), *np.quantile(v, [.05, .95]), 100 * np.mean(np.array(v) >= 2)) for (q, nm), v in r.items()), "| C 平均換掉 %.1f 筆" % np.mean(ch))
for fl in (False,):
    v = [run(SEG[1], .057, fill=False)["C"][0] for _ in range(400)]; print("只有訊號誤差、成交照收盤:C 10–26 中位 %.2f ≥2 %.0f%%" % (np.median(v), 100 * np.mean(np.array(v) >= 2)))
c, D, px, lo = SEG[1][:4]; f = feats_f(c); r2 = f["r2"]; up, dn = c > f["s200"], c < f["s200"]
m = [(str(D[i]), "多" if up[i] else "空", round(float(r2[i]), 2)) for i in range(lo, len(c)) if (up[i] and 5 <= r2[i] < 5.8) or (dn[i] and 94.2 < r2[i] <= 95)]; print("差一點就進場的日子(RSI2 5.0~5.8 / 94.2~95):", len(m), m)
