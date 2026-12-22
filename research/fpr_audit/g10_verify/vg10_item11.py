# -*- coding: utf-8 -*-
from vg10_core2 import *

C = core(); s = C[1]; print("我的引擎 12-21 收盤:a %+.3f b %+.3f SOXL 日波動 %.2f%% 目標 %+.2f%%;12-18 目標 %+.2f%%" % (s.a.iloc[-1], s.b.iloc[-1], 0, s.target.iloc[-1] * 100, s.target.iloc[-2] * 100))
x = load("SOXX"); r = np.log(x.close).diff(); print("SOXL 日波動 %.2f%%  近 3 年自相關 %.3f" % (r.iloc[-20:].std() * 300, r.iloc[-756:].corr(r.shift(1).iloc[-756:])))
q = x[x.index >= x.index[-1] - pd.Timedelta(days=2200)]; v = VIX.reindex(q.index).ffill().values; I, pa, pb, A, B = signals(q, v); t = target(pa.mean(1), pb.mean(1), I["sd20"]); f = s.target.reindex(q.index).values; d = np.abs(t - f); print("只用 2200 日曆日歷史(%d 列):最後 60 天目標部位最大差 %.1e;前 210 列以後最大差 %.1e" % (len(q), np.nanmax(d[-60:]), np.nanmax(d[210:])))
q = x.iloc[-300:]; v = VIX.reindex(q.index).ffill().values; I, pa, pb, A, B = signals(q, v); t = target(pa.mean(1), pb.mean(1), I["sd20"]); print("只用近 300 日(文件 §8 第 6 點):最後一天目標差 %.1e、最後 60 天最大差 %.1e" % (abs(t[-1] - s.target.iloc[-1]), np.abs(t[-60:] - s.target.values[-60:]).max()))
import vg10_core2 as V2
for nm in ("I", "II"):
    d = V2._cache[nm]; cd = np.cumsum(caldays(d["idx"])); px = np.cumprod(1 + d["r"]); k = np.nan_to_num(np.minimum(1, .02 / (3 * d["sd"]))); out = {"A": [], "B": []}; gross = {"A": 0, "B": 0}; I = d["I"]
    AA, BB = rules(I); 
    for fam, R, w in (("A", AA, 1 / 144), ("B", BB, 1.23 / 216)):
        for _, el, xl, es, xs, mh in R:
            for e, xx, sg in ((el, xl, 1), (es, xs, -1)):
                E = np.flatnonzero(e[:-1]); X = np.flatnonzero(xx); i = 0
                while True:
                    j = np.searchsorted(E, i)
                    if j == len(E): break
                    i = E[j]; z = np.searchsorted(X, i, "right"); o = min(X[z] if z < len(X) else len(px) - 1, i + mh, len(px) - 1); out[fam].append(w * k[i] * (sg * (px[o] / px[i] - 1) - .00039 * (cd[o] - cd[i]) * (sg > 0) - .0014)); i = o
    a, b = np.array(out["A"]), np.array(out["B"]); print(nm, "逐筆 PF:A %.2f(n%d) B %.2f(n%d) 合計 %.2f" % (pf(a), len(a), pf(b), len(b), pf(np.r_[a, b])))
rng = np.random.default_rng(77); S = lambda z: z.mean() / z.std() * 252 ** .5
def ap(w, r, cd):
    z = np.zeros(len(w)); z[1:] = w[:-1] * r[1:] - np.maximum(w[:-1], 0) * .00039 * cd[1:]; return z - .0007 * np.abs(np.diff(w, prepend=0))
P = [(q.target.values, q.ret.values, caldays(q.index)) for q in C]; real = [ap(*p) for p in P]; R0 = S(real[0]), S(real[1]), S(np.r_[real[0], real[1]]); W = []
for _ in range(2000):
    z = [ap(np.roll(w, int(rng.integers(60, len(w) - 60))), r, cd) for w, r, cd in P]; W.append((S(z[0]), S(z[1]), S(np.r_[z[0], z[1]])))
W = np.array(W); print("旋轉對照:", " | ".join("實際 %.2f 中位 %.2f 最高 %.2f p %.4f" % (R0[i], np.median(W[:, i]), W[:, i].max(), (1 + (W[:, i] >= R0[i]).sum()) / 2001) for i in range(3)))
