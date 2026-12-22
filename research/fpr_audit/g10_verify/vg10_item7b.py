# -*- coding: utf-8 -*-
from vg10_core2 import *
from vg10_item5 import one
C = core(); S = lambda v: v.mean() / v.std() * 252 ** .5
print("== 1990-01-02 ~ 1995-05-31 核心 / 只A / 只B(年化 %,S)")
def seg(p, a="1990-01-01", b="1995-05-31"): return p[(p.index >= a) & (p.index <= b)]
for t in ("^NDX", "^GSPC", "^DJI", "^RUT"):
    o, *_ = one(t); print("  %-6s" % t, " ".join("%s S %+.2f 年化 %+.1f%% 回撤 %.0f%%" % (k, S(seg(o[k])), seg(o[k]).mean() * 25200, stats(seg(o[k]))["dd"] * 100) for k in ("core", "A", "B")))
CH = ["INTC", "AMD", "TXN", "AMAT", "ADI", "KLAC", "MU", "LRCX", "TER"]
def chips(names, beg="1990-01-02", end="1995-05-31", w0="1988-06-01"):
    ds = {c: load(c) for c in names}; cl = pd.DataFrame({c: d.close for c, d in ds.items()}); m = (cl.index >= w0) & (cl.index <= end); r = cl.pct_change(fill_method=None).clip(-.5, 1)[m].mean(axis=1).fillna(0); ew = (1 + r).cumprod(); pv = ew.shift(1).fillna(1)
    hi = pd.DataFrame({c: d.high / d.close.shift(1) for c, d in ds.items()})[m].mean(axis=1); lo = pd.DataFrame({c: d.low / d.close.shift(1) for c, d in ds.items()})[m].mean(axis=1)
    px = pd.DataFrame(dict(close=ew, high=np.maximum(pv * hi, ew), low=np.minimum(pv * lo, ew))); v = VIX.reindex(px.index).ffill().fillna(0).values; I, pa, pb, A, B = signals(px, v, beg=pd.Timestamp(beg)); k = px.index >= beg; rr = np.nan_to_num(synth3(ew.values, px.index)[k]); rr[0] = 0; a, b = pa.mean(1)[k], pb.mean(1)[k]; out = {}
    for n, (x, y) in dict(core=(a, b), A=(a, 0 * b), B=(0 * a, b)).items(): out[n] = pd.Series(account(target(x, y, I["sd20"][k]), rr, caldays(px.index[k]), rel="max")[1], px.index[k])
    return out
o = chips(CH); print("  9檔等權", " ".join("%s S %+.2f 年化 %+.1f%% 回撤 %.0f%%" % (k, S(o[k]), o[k].mean() * 25200, stats(o[k])["dd"] * 100) for k in o)); z = [chips([c]) for c in CH]; print("  個股自己(9 檔各自 → 平均):", " ".join("%s S 平均 %+.2f(%d/9 為正)" % (k, np.mean([S(q[k]) for q in z]), sum(S(q[k]) > 0 for q in z)) for k in ("core", "A", "B")))
o2 = chips(CH, "1995-06-01", "2010-03-10", "1994-01-01"); print("  對照:9 檔等權 1995-06 ~ 2010-03 核心 S %.2f(^SOX 0.82)、A %.2f、B %.2f" % (S(o2["core"]), S(o2["A"]), S(o2["B"])))
print("== 子時期 S:", {"%d–%d" % (a, b): round(S(pd.concat([s.pnl for s in C])[lambda q: (q.index.year >= a) & (q.index.year <= b)]), 2) for a, b in ((1995, 1999), (2000, 2003), (2004, 2007), (2008, 2010), (2011, 2014), (2015, 2019), (2020, 2022), (2023, 2026))})
for nm, s in zip(("I", "II"), C):
    if nm == "I": u = load("^SOX"); p0 = u.close.shift(1); lo, hi = 3 * (u.low / p0 - 1), 3 * (u.high / p0 - 1)
    else: u = load("SOXL"); p0 = u.close.shift(1); lo, hi = u.low / p0 - 1, u.high / p0 - 1
    lo, hi = lo.reindex(s.index).values, hi.reindex(s.index).values; h = np.r_[0, s.held.values[:-1]]; bad = np.where(h > 0, h * lo, h * hi); e = np.cumsum(s.pnl.values); e0 = np.r_[0, e[:-1]]; pk = np.maximum.accumulate(np.maximum(e0, 0)); print("含盤中回撤", nm, "%.1f%%" % (max((pk - (e0 + np.minimum(np.nan_to_num(bad), 0))).max(), (pk - e).max()) * 100))
s = load("SMH"); s = s[s.index < SPLIT]; b0 = pd.Timestamp("2001-04-02"); I, pa, pb, A, B = signals(s, VIX.reindex(s.index).ffill().values, beg=b0); k = s.index >= b0; r = np.nan_to_num(synth3(s.close.values, s.index)[k]); r[0] = 0; q = stats(account(target(pa.mean(1)[k], pb.mean(1)[k], I["sd20"][k]), r, caldays(s.index[k]), rel="max")[1]); print("SMH 2001-04 ~ 2010-03 S %.2f MAR %.2f;同期核心(^SOX,沿用原部位)S %.2f" % (q["S"], q["mar"], S(C[0].pnl[C[0].index >= b0])))
