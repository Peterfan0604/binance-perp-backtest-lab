# -*- coding: utf-8 -*-
from vg10_core2 import *
import vg10_core2 as V2
from vg10_item9b import ledger
print("\n########")
C = core(); al = pd.concat([s.pnl for s in C]); L = []
for s in C:
    q = ledger(s.held.values, s.dq.values, s.ret.values, caldays(s.index)); L.append(pd.Series(q[:, 1], s.index[q[:, 0].astype(int)]))
L = pd.concat(L); S = lambda v: v.mean() / v.std() * 252 ** .5
for y in (1, 3, 5):
    r = []
    for t0 in pd.date_range("1995-06-01", al.index[-1] - pd.DateOffset(years=y), freq="QS"):
        t1 = t0 + pd.DateOffset(years=y); a = al[(al.index >= t0) & (al.index < t1)]; b = L[(L.index >= t0) & (L.index < t1)]; q = stats(a); r.append((pf(b), q["S"], q["mar"], a.sum()))
    r = np.array(r); print("滾動 %d 年(%d 個窗):對帳單PF 10/50/90%% = %.2f/%.2f/%.2f,<1.5 的比例 %.0f%%,<1 的比例 %.0f%%|S %.2f/%.2f/%.2f|MAR %.2f/%.2f/%.2f|虧錢比例 %.0f%%" % (y, len(r), *np.percentile(r[:, 0], [10, 50, 90]), (r[:, 0] < 1.5).mean() * 100, (r[:, 0] < 1).mean() * 100, *np.percentile(r[:, 1], [10, 50, 90]), *np.percentile(r[:, 2], [10, 50, 90]), (r[:, 3] <= 0).mean() * 100))
for nm, s in zip(("I", "II"), C):
    o = s.dq[s.dq != 0]; print(nm, "有下單的日子 %.0f 天/年;每次下單大小(占權益)中位 %.2f%%、90%% 分位 %.1f%%;部位中位 %.1f%%" % (len(o) / len(s) * 252, o.abs().median() * 100, o.abs().quantile(.9) * 100, s.held[s.held != 0].abs().median() * 100))
A, B = {}, {}
for nm in ("I", "II"):
    d = V2._cache[nm]; 
    for D_, x, y in ((A, d["a"], 0 * d["b"]), (B, 0 * d["a"], d["b"])): D_[nm] = account(target(x, y, d["sd"], w=1.), d["r"], caldays(d["idx"]), rel="max")[1]
f = lambda D_: np.r_[D_["I"], D_["II"]]; print("風險相等倍數 A/B 波動比:%.2f(1995–2010 %.2f、2010–2026 %.2f);A 與 B 相關 %.2f / %.2f" % (f(A).std() / f(B).std(), A["I"].std() / B["I"].std(), A["II"].std() / B["II"].std(), np.corrcoef(A["I"], B["I"])[0, 1], np.corrcoef(A["II"], B["II"])[0, 1]))
from vg10_item3b import bootdiff
from vg10_item3 import evaluate
b1p = None
for nm, s in zip(("I", "II"), C):
    d = V2._cache[nm]; I = d["I"]; z0 = np.zeros(len(d["r"]), bool)
    with np.errstate(invalid="ignore"):
        up, dn = I["c"] > I["sma200"], I["c"] < I["sma200"]; R = run_rules([(None, (I["z3"] < -1.25) & up, I["c"] > I["sma5"], (I["z3"] > 1.25) & dn, I["c"] < I["sma5"], 10)], True, False)[:, 0].astype(float); VH = sum((I["vix"] > v).astype(float) for v in (20, 25, 30)) / 3
    for lab, w in (("規則 R", R), ("VIX>門檻就抱", VH), ("一直抱", np.isfinite(d["sd"]).astype(float))):
        p = evaluate(w, 0 * w, d["sd"], d["r"], d["idx"])[1]; se, pr = bootdiff(s.pnl.values, p); print(nm, "核心 − %s:S 差 %+.2f(標準誤 %.2f,P(差≤0) %.2f)" % (lab, stats(s.pnl)["S"] - stats(p)["S"], se, pr))
    if nm == "II":
        y = load("SOXL"); o, h, l, c = (y[k] for k in ("open", "high", "low", "close")); sg = (c / o - 1).abs().rolling(14).mean().shift(1); pc = c.shift(1); U = np.maximum(o, pc) * (1 + sg); Dn = np.minimum(o, pc) * (1 - sg); hu, hd = h >= U, l <= Dn; g = pd.Series(np.nan, index=y.index); g[hu & ~hd] = (c / U - 1)[hu & ~hd]; g[hd & ~hu] = (1 - c / Dn)[hd & ~hu]; b = hu & hd; g[b] = np.minimum(Dn / U - 1, 1 - U / Dn)[b]; g = g[sg.notna() & g.notna()]
        for cst in (.0014, .0020):
            sd = np.log(load("SOXX").close).diff().rolling(20).std().shift(1).reindex(g.index); p = ((g - .00013 * hu.reindex(g.index) - cst) * np.minimum(1, .02 / (3 * sd))).reindex(s.index).fillna(0).values; se, pr = bootdiff(s.pnl.values, p); print("II 核心 − B1(%.2f%%):S 差 %+.2f(標準誤 %.2f,P(差≤0) %.2f)" % (cst * 100, stats(s.pnl)["S"] - stats(p)["S"], se, pr)); q = s.pnl.index >= "2024-01-01"; print("     2024 起:核心 S %.2f、B1 S %.2f" % (S(s.pnl[q]), S(pd.Series(p, s.index)[q])))
v = VIX.groupby(VIX.index.year).mean(); yr = al.groupby(al.index.year).sum() * 100; print("平均 VIX < 17 的年份報酬:", {int(k): round(yr[k], 1) for k in yr.index if v[k] < 17}, "平均 %.1f%%;其餘年份平均 %.1f%%" % (np.mean([yr[k] for k in yr.index if v[k] < 17]), np.mean([yr[k] for k in yr.index if v[k] >= 17])))
