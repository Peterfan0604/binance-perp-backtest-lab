# -*- coding: utf-8 -*-
import io, contextlib, itertools
from vg9_fast import *
with contextlib.redirect_stdout(io.StringIO()):
    from vg9r2_2c_cross import T, w

day = np.concatenate([w["seg"][0][0], w["seg"][1][0][w["lo"]:]]); off = [0, len(w["seg"][0][0]) - w["lo"]]; yr = day.astype("datetime64[Y]").astype(int) + 1970; R_ = []
for s, g in itertools.product(T[0][0], T[0][1]):
    E = [np.flatnonzero(T[q][0][s] & T[q][1][g]) for q in (0, 1)]
    for sd in (1, -1):
        for x in T[0][2][sd]:
            I_, V_ = [], []
            for q in (0, 1):
                D, px, _, lo = w["seg"][q]; e, mh = T[q][2][sd][x]; I, J = leg(E[q], e, mh, len(D), lo, True)
                if len(I): I_.append(I + off[q]); V_.append(sd * (px[J] / px[I] - 1) - (FUND * (D[J] - D[I]).astype(int) if sd > 0 else 0) - BASE)
            if I_ and sum(map(len, V_)) >= 30: R_.append(((s, g, sd, x), np.concatenate(I_), np.concatenate(V_)))
acc = {1: [], 5: [], 20: []}; pk = []
for y in range(2003, 2027):
    c = np.searchsorted(day, np.datetime64("%d-01-01" % y)); sc = []
    for n, (k, i, v) in enumerate(R_):
        h = v[i < c - (260 if k[3] in ("<sma50", "<sma200", ">sma50", ">sma20") else 25)]
        if len(h) >= 30: sc.append((ts(h), n))
    sc.sort(reverse=True); pk.append((y, R_[sc[0][1]][0]))
    for K in acc:
        for _, n in sc[:K]: m = yr[R_[n][1]] == y; acc[K].append((R_[n][1][m], R_[n][2][m]))
print("規則", len(R_))
for K, a in acc.items(): i, v = np.concatenate([t[0] for t in a]), np.concatenate([t[1] for t in a]); g = pd.Series(v).groupby(i).mean(); print("前 %2d 條 n%d PF %.2f | 按日 %d 天 PF %.2f t %.1f" % (K, len(v), pf(v), len(g), pf(g), ts(g.to_numpy())))
print("2006 起挑中『SMA200 上、RSI2<5 做多』:", sum(k[0] == "rsi2<5" and k[1].startswith("up200") and k[2] > 0 for y, k in pk if y >= 2006), "/ 21;2009–2011:", [k for y, k in pk if 2009 <= y <= 2011])
