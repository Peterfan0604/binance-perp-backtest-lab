# -*- coding: utf-8 -*-
from vg10_core2 import *
C = core()
def sim(S_, risk):
    E = 1.; Q = 0.; eq = []; low = []
    for nm, s in S_:
        if nm == "I": u = load("^SOX"); p0 = u.close.shift(1); lo, hi = 3 * (u.low / p0 - 1), 3 * (u.high / p0 - 1)
        else: u = load("SOXL"); p0 = u.close.shift(1); lo, hi = u.low / p0 - 1, u.high / p0 - 1
        lo, hi = np.nan_to_num(lo.reindex(s.index).values), np.nan_to_num(hi.reindex(s.index).values); r, w, cd = s.ret.values, s.target.values, caldays(s.index); N = 0.
        for i in range(len(r)):
            low.append(E + N * (lo[i] if N > 0 else hi[i])); g = N * r[i] - max(N, 0) * .00039 * cd[i]; E += g; N *= 1 + r[i]; k = risk * w[i]; h = N / E
            if (k == 0 and N) or k * h < 0 or abs(k - h) > .25 * max(abs(k), abs(h), 1e-12): E -= abs(k * E - N) * .0007; N = k * E
            eq.append(E)
        E -= abs(N) * .0007
    eq = np.array(eq); low = np.array(low); pk = np.maximum.accumulate(np.r_[1., eq])[:-1]; return eq[-1] ** (252 / len(eq)) - 1, (1 - eq / np.maximum(pk, eq)).max(), (1 - np.minimum(low, eq) / np.maximum(pk, 1)).max()
for risk in (1, 2, 3, 4):
    a = sim([("I", C[0]), ("II", C[1])], risk); b = sim([("II", C[1])], risk); print("%d 倍:1995–2026 年化 %.1f%% 回撤 %.1f%%(含盤中 %.1f%%)| 2010–2026 年化 %.1f%% 回撤 %.1f%%(含盤中 %.1f%%)" % (risk, *[100 * z for z in a], *[100 * z for z in b]))
