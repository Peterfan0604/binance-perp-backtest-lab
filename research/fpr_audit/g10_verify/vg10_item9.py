# -*- coding: utf-8 -*-
import sys
from vg10_core2 import *
from vg10_item1 import statement
import vg10_core2 as V2

C = core(); al = pd.concat([s.pnl for s in C]); al.name = "p"; COST = .0014
fam = {}
for nm, s in zip(("I", "II"), C):
    d = V2._cache[nm]
    for f, (x, y) in dict(A=(d["a"], 0 * d["b"]), B=(0 * d["a"], d["b"])).items():
        h, p, dq = account(target(x, y, d["sd"]), d["r"], caldays(d["idx"]), rel="max"); fam[f, nm] = (pd.Series(p, d["idx"]), h, dq)
A = pd.concat([fam["A", "I"][0], fam["A", "II"][0]]); B = pd.concat([fam["B", "I"][0], fam["B", "II"][0]])
S = lambda x: x.mean() / x.std() * 252 ** .5


def sp(a, b):
    m = (al.index >= a) & (al.index <= b); s = pd.concat(C)[m]; q = stats(al[m]); st = statement(s.held.values, s.dq.values, s.ret.values, inc_fund=True, cd=caldays(s.index)) if True else 0
    return "S %.2f 年化 %.1f%% 回撤 %.1f%% MAR %.2f 對帳單PF %.2f | 只A S %.2f 只B S %.2f" % (q["S"], q["ann"] * 100, q["dd"] * 100, q["mar"], pf(st), S(A[m]), S(B[m]))


print("== 分段")
for a, b in (("1995-06-01", "1999-12-31"), ("2000-01-01", "2004-12-31"), ("2005-01-01", "2010-03-10"), ("2010-03-11", "2014-12-31"), ("2015-01-01", "2026-12-21"), ("2015-01-01", "2019-12-31"), ("2020-01-01", "2026-12-21"), ("2021-01-01", "2026-12-21"), ("2022-01-01", "2026-12-21"), ("2023-01-01", "2026-12-21"), ("2024-01-01", "2026-12-21")):
    print("  ", a, b, sp(a, b))
print("== 去掉最好的 N 天(把那天損益設 0)/ N 段")
for nm, s in zip(("1995–2010", "2010–2026"), C):
    p = s.pnl.values; e = episodes(s.held.values, p); st = statement(s.held.values, s.dq.values, s.ret.values, inc_fund=True, cd=caldays(s.index)); o = np.argsort(-p)
    for n in (5, 10, 20):
        q = p.copy(); q[o[:n]] = 0; z = stats(q); e2 = np.sort(e)[:-n]; s2 = np.sort(st)[:-n]; print("  %s 去最好 %2d 天:S %.2f MAR %.2f|去最好 %d 段:空手到空手 PF %.2f、去最好 %d 筆減倉:對帳單 PF %.2f|前 %d 天占總損益 %.0f%%、前 %d 段占 %.0f%%" % (nm, n, z["S"], z["mar"], n, pf(e2), n, pf(s2), n, p[o[:n]].sum() / p.sum() * 100, n, np.sort(e)[-n:].sum() / p.sum() * 100))
    q = p.copy(); w = np.argsort(p)[:10]; q[w] = 0; print("     (對稱:去最差 10 天 S %.2f)最差單日 %.1f%%、最好單日 %.1f%%、最差一段 %.1f%%、最好一段 %.1f%%" % (stats(q)["S"], p.min() * 100, p.max() * 100, e.min() * 100, e.max() * 100))
print("== 成本兩平:來回成本多高時 …")
for nm, s in zip(("I", "II"), C):
    d = V2._cache[nm]; r, cd = d["r"], caldays(d["idx"]); t = s.target.values; row = []
    for c in (.0014, .003, .005, .0075, .01, .0125, .015, .02, .025, .03):
        h, p, dq = account(t, r, cd, rel="max", cost=c); row.append((c, stats(p)["S"], stats(p)["mar"], pf(statement(h, dq, r, pnl_cost=c, inc_fund=True, cd=cd)), pf(episodes(h, p))))
    print("  ", nm, " ".join("%.2f%%:S%.2f/MAR%.2f/對帳PF%.2f/段PF%.2f" % (c * 100, *x) for c, *x in row))
print("== 恐慌集中度(用昨天的 VIX 收盤分組,損益占比)")
for nm, s in zip(("I", "II"), C):
    d = V2._cache[nm]; v = np.r_[np.nan, d["I"]["vix"][:-1]]; p = s.pnl.values; g = pd.cut(v, [0, 15, 20, 25, 30, 40, 100]); t = pd.DataFrame(dict(p=p, g=g, a=fam["A", nm][0].values, b=fam["B", nm][0].values)).groupby("g", observed=True).agg(天數=("p", "size"), 核心=("p", "sum"), A=("a", "sum"), B=("b", "sum")); t["天數占比"] = t.天數 / len(p); t["核心占比"] = t.核心 / p.sum(); print(t.round(3).to_string())
    e = episodes(fam["B", nm][1], fam["B", nm][0].values); print("   B 家族 空手到空手 PF %.2f(n%d)、最差一段 %.1f%%;對帳單 PF %.2f;B 部位非零天數 %.0f%%" % (pf(e), len(e), e.min() * 100, pf(statement(fam["B", nm][1], fam["B", nm][2], d["r"], inc_fund=True, cd=caldays(d["idx"]))), (fam["B", nm][1] != 0).mean() * 100))
    m = pd.Series(p, d["idx"]).groupby(d["idx"].to_period("Q")).sum(); print("   最好 4 季占總損益 %.0f%%:" % (m.nlargest(4).sum() / p.sum() * 100), m.nlargest(4).mul(100).round(1).to_dict())
print("== 和被動長抱比:"); 
for nm, s in zip(("I", "II"), C):
    d = V2._cache[nm]; u = np.r_[0, d["c"][1:] / d["c"][:-1] - 1]; q = stats(u); eq = np.cumprod(1 + u); cg = eq[-1] ** (252 / len(u)) - 1; dd = (1 - eq / np.maximum.accumulate(eq)).max(); eq3 = np.cumprod(1 + d["r"]); print("  ", nm, "1 倍長抱標的(不含股利):S %.2f、複利年化 %.1f%%、最大回撤 %.0f%%、MAR %.2f|SOXL / 合成三倍長抱:S %.2f 複利年化 %.1f%% 回撤 %.0f%%|核心與標的日報酬相關 %.2f、beta %.3f" % (q["S"], cg * 100, dd * 100, cg / dd, stats(d["r"])["S"], (eq3[-1] ** (252 / len(u)) - 1) * 100, (1 - eq3 / np.maximum.accumulate(eq3)).max() * 100, np.corrcoef(u, s.pnl)[0, 1], np.polyfit(u, s.pnl, 1)[0]))
