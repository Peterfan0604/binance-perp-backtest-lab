# -*- coding: utf-8 -*-
from vg10_core2 import *
import vg10_core2 as V2
from vg10_item3 import evaluate

C = core()


def ledger(held, dq, ret, cd, cost=.0014, fund=.00039, final=True):
    n = len(held); px = np.cumprod(1 + ret); q = c0 = fee = 0.; out = []
    for i in range(n):
        if i and q > 0: fee += q * px[i - 1] * fund * cd[i]
        d = dq[i] / px[i]
        if d == 0: continue
        nq = q + d; nq = 0. if abs(nq) < 1e-12 else nq
        if q == 0 or q * d > 0: c0 = (c0 * abs(q) + px[i] * abs(d)) / abs(nq); fee += abs(dq[i]) * cost / 2; q = nq; continue
        cl = min(abs(d), abs(q)); f = cl / abs(q); out.append((i, np.sign(q) * cl * (px[i] - c0) - cl * px[i] * cost / 2 - fee * f)); fee *= 1 - f
        if q * nq < 0: c0 = px[i]; fee = abs(nq) * px[i] * cost / 2
        q = nq
    if q and final: out.append((n - 1, q * (px[-1] - c0) - fee))
    return np.array(out)


def full(nm, a, b, sd, r=None, w=1.23, cost=.0014, fund=.00039, band=.25, t=None):
    d = V2._cache[nm]; r = d["r"] if r is None else r; cd = caldays(d["idx"]); t = target(a, b, sd, w=w) if t is None else t; h, p, dq = account(t, r, cd, rel="max", cost=cost, fund=fund, band=band); q = stats(p); q["pf"] = pf(ledger(h, dq, r, cd, cost, fund)[:, 1]); return q


print("== 對帳單 PF 分段(平倉日落在該段)")
for nm, s in zip(("I", "II"), C):
    L = ledger(s.held.values, s.dq.values, s.ret.values, caldays(s.index)); yr = s.index.year.values[L[:, 0].astype(int)]
    for a, b in ((1995, 1999), (2000, 2004), (2005, 2010)) if nm == "I" else ((2010, 2014), (2015, 2019), (2020, 2022), (2023, 2026), (2015, 2026)):
        m = (yr >= a) & (yr <= b); print("   %d–%d PF %.2f(n%d)" % (a, b, pf(L[m, 1]), m.sum()), end=" ")
    py = pd.Series(L[:, 1]).groupby(yr).apply(pf); print("\n   年度對帳單 PF < 1.5 的年數 %d / %d,< 1 的 %s" % ((py < 1.5).sum(), len(py), py[py < 1].round(2).to_dict()))

print("== VIX 時間差(15:59 看到的 vs 16:15 定案;Yahoo 的 VIX 另有約 15 分鐘延遲)")
rng = np.random.default_rng(4); data_ = {}
for nm in ("I", "II"):
    s = load("^SOX") if nm == "I" else load("SOXX"); s = s[s.index < SPLIT] if nm == "I" else s[s.index <= END]; data_[nm] = (s, VIX.reindex(s.index).ffill().values)


def with_vix(nm, v):
    s, _ = data_[nm]; I = indicators(s, v, zwin=20); A, B = rules(I); k = s.index >= (BEG if nm == "I" else SPLIT); g = k if nm == "I" else np.ones(len(k), bool)
    B = [(q[0], q[1] & g, q[2], q[3], q[4], q[5]) for q in B]; b = run_rules(B, True, False)[k].mean(1); d = V2._cache[nm]; return full(nm, d["a"], b, d["sd"])


for lab, f in (("誤差 2%", lambda v: v * np.exp(rng.normal(0, .02, len(v)))), ("誤差 4%", lambda v: v * np.exp(rng.normal(0, .04, len(v)))), ("誤差 8%", lambda v: v * np.exp(rng.normal(0, .08, len(v)))), ("用前一天的 VIX", lambda v: np.r_[v[0], v[:-1]])):
    R = [[with_vix(nm, f(data_[nm][1])) for nm in ("I", "II")] for _ in range(1 if "前一天" in lab else 6)]; print("   %-14s" % lab, " | ".join("S %.2f MAR %.2f PF %.2f" % tuple(np.mean([z[i][k] for z in R]) for k in ("S", "mar", "pf")) for i in (0, 1)))

print("== 其他改法(1995–2010 | 2010–2026:S / MAR / 對帳單PF)")
row = []


def rep(n, **kw):
    q = []
    for nm in ("I", "II"):
        d = V2._cache[nm]; k = {a: (b(d) if callable(b) else b) for a, b in kw.items()}; q.append(full(nm, d["a"], d["b"], d["sd"], **k))
    row.append((n, min(z["pf"] for z in q))); print("   %-26s" % n, " | ".join("S %.2f MAR %.2f PF %.2f" % (z["S"], z["mar"], z["pf"]) for z in q))


rep("規格"); rep("B 倍數 0.5", w=.5); rep("B 倍數 0.8", w=.8); rep("B 倍數 2", w=2.); rep("B 倍數 0(只 A)", w=0.); rep("門檻 0%", band=0.); rep("門檻 50%", band=.5); rep("來回 0.50%", cost=.005)
rep("固定名目", t=lambda d: (d["a"] + 1.23 * d["b"]) * .35); rep("波動目標 3%", t=lambda d: target(d["a"], d["b"], d["sd"], tv=.03)); rep("四分之一倍數", t=lambda d: np.round((d["a"] + 1.23 * d["b"]) * 4) / 4 * target(np.ones(len(d["a"])), 0 * d["a"], d["sd"]))
rep("晚一天", t=lambda d: np.r_[0, target(d["a"], d["b"], d["sd"])[:-1]]); rep("資金費 2 倍", fund=.00078); rep("資金費 0", fund=0.)
rep("融資多 1%(合成段)", r=lambda d: d["r"] - (.02 / 252 if d is V2._cache["I"] else 0)); print("   對帳單 PF 最低:", sorted(row, key=lambda z: z[1])[:4])

print("== 小帳戶(2010–2026;最小下單 5 USDT):文件只報 S,這裡補年化報酬(對權益)")
s = C[1]; r, cd = s.ret.values, caldays(s.index)
for eq in (26, 50, 100, 300):
    o = []
    for risk in (1, 2, 3):
        t = risk * s.target.values; h = 0.; p = np.zeros(len(t)); nz = 0
        for i in range(len(t)):
            p[i] = h * r[i] - max(h, 0) * .00039 * cd[i]; h *= 1 + r[i]; w = t[i]
            if (w == 0 and h) or w * h < 0 or abs(w - h) > .25 * max(abs(w), abs(h), 1e-12):
                add = abs(w) if w * h <= 0 else max(abs(w) - abs(h), 0)
                if add and add * eq < 5: w = 0. if w * h < 0 else h
                p[i] -= abs(w - h) * .0007; h = w
            nz += h != 0
        q = stats(p); o.append("%d倍 S %.2f 年化 %.1f%%(理論 %.1f%%)有部位 %.0f%% 的日子" % (risk, q["S"], q["ann"] * 100, stats(risk * s.pnl)["ann"] * 100, nz / len(t) * 100))
    print("   %4d USDT:" % eq, " | ".join(o))
