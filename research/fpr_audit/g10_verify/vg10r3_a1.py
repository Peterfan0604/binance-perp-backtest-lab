# -*- coding: utf-8 -*-
from vg10_core2 import *
from vg10_item9b import ledger
print("\n########")
C = core()[1]; b = pd.read_csv(os.path.join(OUTD, "g8_trades.csv"), parse_dates=["day"]); b = b[(b.strat == "B1") & (b.venue == "etf")].set_index("day"); S = lambda v: v.mean() / v.std(ddof=1) * 252 ** .5
y = load("SOXL"); o, h, l, c = (y[k] for k in ("open", "high", "low", "close")); sg = (c / o - 1).abs().rolling(14).mean().shift(1); pc = c.shift(1); U, D = np.maximum(o, pc) * (1 + sg), np.minimum(o, pc) * (1 - sg); hu, hd = h >= U, l <= D; g = pd.Series(np.nan, y.index); g[hu & ~hd] = (c / U - 1)[hu & ~hd]; g[hd & ~hu] = (1 - c / D)[hd & ~hu]; k = hu & hd; g[k] = np.minimum(D / U - 1, 1 - U / D)[k]; g = g.dropna(); j = b.index.intersection(g.index); print("B1 檔案 %d 筆(%s ~ %s),和自己重寫的毛報酬最大差 %.1e" % (len(b), b.index[0].date(), b.index[-1].date(), (b.gross[j] - g[j]).abs().max()), "缺", len(b) - len(j))
s = C[C.index >= "2010-04-01"]; cd = caldays(C.index); L = ledger(C.held.values, C.dq.values, C.ret.values, cd); Lp = L[C.index[L[:, 0].astype(int)] >= pd.Timestamp("2010-04-01"), 1]; core_ = s.pnl.values
def show(n, x, items): q = stats(x); print("  %-34s S %.2f 年化 %.1f%% 回撤 %.1f%% MAR %.2f PF %.2f(n%d)" % (n, q["S"], q["ann"] * 100, q["dd"] * 100, q["mar"], pf(items), len(items))); return q
show("只有核心 1 倍", core_, Lp); B = {}
for cst in (.0020, .0014):
    t = .25 * (b.gross - b.fund - cst); x = t.reindex(s.index).fillna(0).values; B[cst] = x; show("只有 B1 25%%(%.2f%%)" % (cst * 100), x, t.values); show("核心 + B1(%.2f%%)" % (cst * 100), core_ + x, np.r_[Lp, t.values]); m = s.index >= "2024-01-01"; print("     相關 %.3f;2024 起 核心 S %.2f、B1 S %.2f;2010–2023 核心 %.2f、B1 %.2f" % (np.corrcoef(core_, x)[0, 1], S(core_[m]), S(x[m]), S(core_[~m]), S(x[~m])))
print("== 核心打折到 S 0.6(每天減一個常數)再比 / 再合併"); adj = core_ - core_.mean() + .6 * core_.std(ddof=1) / 252 ** .5; rng = np.random.default_rng(12); n = len(adj); st = rng.integers(0, n - 60, (3000, n // 60 + 1)); q0 = stats(adj); print("  打折後核心單獨:S %.2f 年化 %.1f%% 回撤 %.1f%% MAR %.2f" % (q0["S"], q0["ann"] * 100, q0["dd"] * 100, q0["mar"]))
for cst in (.0020, .0014):
    x = B[cst]; z = []; mm = []
    for r in st:
        i = (r[:, None] + np.arange(60)).ravel()[:n]; z.append(S(adj[i]) - S(x[i])); a, c_ = stats(adj[i]), stats(adj[i] + x[i]); mm.append((a["S"], c_["S"], a["mar"], c_["mar"]))
    z, mm = np.array(z), np.array(mm); q = stats(adj + x); print("  來回 %.2f%%:S 差 %+.2f ± %.2f(≤0 機率 %.0f%%)|核心(打折)+ B1:S %.2f MAR %.2f 回撤 %.1f%%|重抽樣:加 B1 後 S 變高的機率 %.0f%%、MAR 變高的機率 %.0f%%,MAR 中位 %.2f → %.2f" % (cst * 100, S(adj) - S(x), z.std(), (z <= 0).mean() * 100, q["S"], q["mar"], q["dd"] * 100, (mm[:, 1] > mm[:, 0]).mean() * 100, (mm[:, 3] > mm[:, 2]).mean() * 100, np.median(mm[:, 2]), np.median(mm[:, 3])))
print("== 不打折時:加 B1 後 MAR / S 變化的重抽樣")
for cst in (.0020, .0014):
    x = B[cst]; mm = []
    for r in st[:1500]: i = (r[:, None] + np.arange(60)).ravel()[:n]; a, c_, e = stats(core_[i]), stats(core_[i] + x[i]), stats(x[i]); mm.append((a["S"], c_["S"], a["mar"], c_["mar"], e["mar"]))
    mm = np.array(mm); print("  %.2f%%:核心→核心+B1:MAR 變高 %.0f%%(中位 %.2f → %.2f)、S 變高 %.0f%%;B1→B1+核心:MAR 變高 %.0f%%(中位 %.2f → %.2f)" % (cst * 100, (mm[:, 3] > mm[:, 2]).mean() * 100, np.median(mm[:, 2]), np.median(mm[:, 3]), (mm[:, 1] > mm[:, 0]).mean() * 100, (mm[:, 3] > mm[:, 4]).mean() * 100, np.median(mm[:, 4]), np.median(mm[:, 3])))
w = np.argsort(core_)[:20]; print("== 核心最差 20 天合計 %.1f%%,同一天 B1(25%%)合計 %+.1f%%;B1 最差 20 天 %.1f%%,同一天核心 %+.1f%%" % (core_[w].sum() * 100, B[.002][w].sum() * 100, np.sort(B[.002])[:20].sum() * 100, core_[np.argsort(B[.002])[:20]].sum() * 100), "|兩者單日合計最差 %.1f%%(%s)" % ((core_ + B[.002]).min() * 100, s.index[(core_ + B[.002]).argmin()].date()))
h = s.held.shift(1).fillna(0).values; bs = b.side.reindex(s.index).fillna(0).values; print("== 同一天方向:核心有部位且 B1 進場的日子 %d,其中方向相反 %.0f%%" % (((h != 0) & (bs != 0)).sum(), ((h * bs) < 0).sum() / ((h != 0) & (bs != 0)).sum() * 100))
