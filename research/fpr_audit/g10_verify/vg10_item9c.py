# -*- coding: utf-8 -*-
from vg10_item9b import *

print("\n######## 子集(對帳單 PF)")
six = {"rsi5", "rsi10", "ibs10", "ibs20", "3d", "hl10"}


def sub(lab, fa, fb, w=1.23):
    o = []
    for nm in ("I", "II"):
        d = V2._cache[nm]; n = d["names"]; ia = [i for i, q in enumerate(n[:144]) if fa(q)]; ib = [i for i, q in enumerate(n[144:]) if fb(q)]
        o.append(full(nm, d["pa"][:, ia].mean(1), d["pb"][:, ib].mean(1), d["sd"], w=w))
    print("   %-30s" % lab, " | ".join("S %.2f MAR %.2f PF %.2f" % (z["S"], z["mar"], z["pf"]) for z in o)); return min(z["pf"] for z in o)


T = lambda q: True; m = {}
m["A48+B216"] = sub("A 只留 48 條 + B 不動", lambda q: q[0] in six and q[1] == "200", T)
m["A48+B144"] = sub("A 48 + B 144(乾淨版)", lambda q: q[0] in six and q[1] == "200", lambda q: q[0] in six)
m["-z"] = sub("去掉 z3 / z5", lambda q: q[0] not in ("z3", "z5"), lambda q: q[0] not in ("z3", "z5"))
m["z only"] = sub("只用 z3 / z5", lambda q: q[0] in ("z3", "z5"), lambda q: q[0] in ("z3", "z5"))
for v in (20, 25, 30): m["VIX%d" % v] = sub("B 只用 VIX > %d" % v, T, lambda q, v=v: q[1] == v)
m["rsi/ibs"] = sub("只有 RSI2 / IBS", lambda q: q[0][:3] in ("rsi", "ibs"), lambda q: q[0][:3] in ("rsi", "ibs"))
m["pattern"] = sub("只有收盤型態", lambda q: q[0] in ("3d", "hl10", "hl20"), lambda q: q[0] in ("3d", "hl10", "hl20"))
for t in ("200", "200&50"): m[t] = sub("趨勢只用 " + t, lambda q, t=t: q[1] == t, T)
for x in EXITS: m["x" + x] = sub("出場只用 " + x, lambda q, x=x: q[2] == x, lambda q, x=x: q[2] == x)
for o in OSCS: m["o" + o] = sub("超賣只用 " + o, lambda q, o=o: q[0] == o, lambda q, o=o: q[0] == o)
print("   最低三個:", sorted(m.items(), key=lambda z: z[1])[:4])

print("######## 重抽樣(60 日一段、平均打折):文件 70% 1 / 3 / 5 / 10 年 MAR 1.04 / 0.57 / 0.47 / 0.37")
x = np.concatenate([s.pnl.values for s in C]); rng = np.random.default_rng(99)


def boot(cut, years, block, reps=4000):
    z = x - x.mean() * (1 - cut); n = int(years * 252); nb = n // block + 1; s = rng.integers(0, len(z) - block + 1, (reps, nb)); i = (s[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]; e = np.cumsum(z[i], 1); dd = (np.maximum.accumulate(np.maximum(e, 0), 1) - e).max(1); a = e[:, -1] / years; return np.percentile(a / dd, [10, 50, 90]), np.percentile(a, [10, 50, 90]), np.percentile(dd, [10, 50, 90]), (a <= 0).mean()


for cut in (1., .7):
    for y in (1, 3, 5, 10):
        a, b, c, z = boot(cut, y, 60); print("   %.0f%% %2d 年 MAR %.2f / %.2f / %.2f 年化 %.1f%% / %.1f%% / %.1f%% 回撤中位 %.1f%% 虧錢機率 %.0f%%" % (cut * 100, y, *a, *(b * 100), c[1] * 100, z * 100))
v = x.std() * 252 ** .5; print("   年化波動 %.1f%% → S 0.7 對應年化 %.1f%%;打 7 折 = S %.2f、年化 %.1f%%" % (v * 100, 70 * v, .7 * S(x) if False else .7 * x.mean() / x.std() * 252 ** .5, 70 * x.mean() * 252))
z = np.array([boot(1., 16.75, b, 2000)[0] for b in (20, 60, 120)]); print("   真實 S 0.87、16.75 年一段的 MAR 分布(10/50/90%):", z.round(2).tolist())
print("######## 風險倍數(複利)")
for r in (1, 2, 3):
    o = []
    for q in (x, C[1].pnl.values):
        e = np.cumprod(1 + r * q); o.append("%+.1f%% / %.1f%%" % ((e[-1] ** (252 / len(q)) - 1) * 100, (1 - e / np.maximum.accumulate(np.maximum(e, 1))).max() * 100))
    print("   %d 倍:" % r, " | ".join(o), "最差單日 %.0f%%" % (x.min() * 100 * r), "最大名目 %.1f 倍權益" % (r * max(np.abs(s.held).max() for s in C)))
