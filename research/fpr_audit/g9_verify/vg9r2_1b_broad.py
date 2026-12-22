# -*- coding: utf-8 -*-
import io, contextlib, itertools
from vg9_fast import *
with contextlib.redirect_stdout(io.StringIO()):
    from vg9r2_2c_cross import T, w

Y0 = np.array(["%d-01-01" % y for y in range(2003, 2028)], "datetime64[D]"); R_ = []; n0 = 0
for s, g in itertools.product(T[0][0], T[0][1]):
    E = [np.flatnonzero(T[q][0][s] & T[q][1][g]) for q in (0, 1)]
    for sd in (1, -1):
        for x in T[0][2][sd]:
            a = []
            for q in (0, 1):
                D, px, _, lo = w["seg"][q]; e, mh = T[q][2][sd][x]; I, J = leg(E[q], e, mh, len(D), lo, True)
                if len(I): a.append((D[I], D[J], sd * (px[J] / px[I] - 1) - (FUND * (D[J] - D[I]).astype(int) if sd > 0 else 0) - BASE))
            if a:
                z = [np.concatenate([t[k] for t in a]) for k in range(3)]
                if len(z[2]) >= 30: R_.append(((s, g, sd, x), z))
print("總筆數 ≥30 的規則:", len(R_))
acc = {1: [], 5: [], 20: []}; pick = []
for y in range(24):
    sc = []
    for i, (k, (d, o, v)) in enumerate(R_):
        h = v[o < Y0[y] - np.timedelta64(1, "D")]
        if len(h) >= 30: sc.append((ts(h), i))
    sc.sort(reverse=True); pick.append((2003 + y, "/".join(map(str, R_[sc[0][1]][0]))))
    for K in acc:
        for _, i in sc[:K]: d, o, v = R_[i][1]; m = (d >= Y0[y]) & (d < Y0[y + 1]); acc[K].append((d[m], v[m]))
for K, a in acc.items():
    d, v = np.concatenate([t[0] for t in a]), np.concatenate([t[1] for t in a]); g = pd.Series(v, index=d).groupby(level=0).mean(); print("前 %2d 條:n%d PF %.2f t %.1f | 按日 PF %.2f t %.1f" % (K, len(v), pf(v), tstat(v), pf(g), tstat(g)))
print("2006 年起挑中 RSI2<5 且 SMA200 上做多的年數:", sum(("rsi2<5/up200" in p) and y >= 2006 for y, p in pick), "/ 21;", pick)
