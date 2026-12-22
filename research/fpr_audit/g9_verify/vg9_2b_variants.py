# -*- coding: utf-8 -*-
from vg9_fast import *

w = real_seg(); B = book(w["seg"], FAM)
S0 = np.datetime64("2010-03-11")


def row(nm, o, p):
    d, s, v = o; new = d >= S0
    x = pd.Series(v, index=d).groupby(level=0).mean()
    y = d.astype("datetime64[Y]").astype(int) + 1970
    vc = pd.Series(["/".join(k) for k in p.values()]).value_counts()
    print("%-34s n %4d PF %.2f 壓力 %.2f 按日t %.1f | 2010-03後 %3d 筆 %.2f(多 %d %.2f 空 %d %.2f)| 2015後 %.2f(%d) 2020後 %.2f(%d) | 去最好5筆 %.2f | 最常挑 %s ×%d/%d" % (
        nm, len(v), pf(v), pf(v - (STRESS - BASE)), tstat(x), new.sum(), pf(v[new]), (new & (s > 0)).sum(), pf(v[new & (s > 0)]), (new & (s < 0)).sum(), pf(v[new & (s < 0)]),
        pf(v[y >= 2015]), (y >= 2015).sum(), pf(v[y >= 2020]), (y >= 2020).sum(), pf(np.sort(v)[:-5]), vc.index[0], vc.iloc[0], len(p)))


for fam, nm in ((FAM, "144 條"), (PURE, "48 條")):
    print("==", nm)
    for t, kw in (("基準 2003、≥30、不緩衝", {}), ("起始 2001", dict(y0=2001)), ("起始 2005", dict(y0=2005)), ("起始 2008", dict(y0=2008)), ("起始 2010", dict(y0=2010)), ("最少 20 筆", dict(minn=20)), ("最少 50 筆", dict(minn=50)), ("最少 80 筆", dict(minn=80)),
                  ("年初緩衝 30 天", dict(gap=30)), ("年初緩衝 90 天", dict(gap=90)), ("每兩年重挑", dict(step=2)), ("每三年重挑", dict(step=3)), ("只看最近 8 年", dict(hist=8)), ("只看最近 5 年、≥20", dict(hist=5, minn=20)),
                  ("用 PF 挑", dict(score="pf")), ("用平均挑", dict(score="mean")), ("前後半都好", dict(score="half")),
                  ("2001+≥50+緩衝30+兩年", dict(y0=2001, minn=50, gap=30, step=2)), ("2005+≥20+緩衝30+兩年", dict(y0=2005, minn=20, gap=30, step=2)), ("2008+≥50+緩衝30+兩年", dict(y0=2008, minn=50, gap=30, step=2))):
        o, p = walkf(B, fam, **kw); row(t, o[1], p)
P2 = {k: pf(b["net"][b["seg"] == 1]) for k, b in B.items()}; P1 = {k: pf(b["net"][b["seg"] == 0]) for k, b in B.items()}
v2, v1 = pd.Series(P2), pd.Series(P1)
print("144 條各自 PF:1994–2010 中位 %.2f(四分位 %.2f~%.2f);2010–2026 中位 %.2f(%.2f~%.2f);2010 後 ≥2 的 %d 條、兩段都 ≥2 的 %d 條" % (v1.median(), v1.quantile(.25), v1.quantile(.75), v2.median(), v2.quantile(.25), v2.quantile(.75), (v2 >= 2).sum(), ((v2 >= 2) & (v1 >= 2)).sum()))
print("C 的名次(2010 後):第 %d / 144" % ((v2 > P2[C]).sum() + 1), "| 只有 200 條件、RSI2<5 的 8 種出場:", {k[2]: (round(P1[k], 2), round(P2[k], 2)) for k in FAM if k[0] == "rsi5" and k[1] == "200"})
print("兩段 PF 的秩相關 %.2f" % v1.rank().corr(v2.rank()))
q = v2[[k for k in PURE]]; print("48 條文獻規則 2010 後 PF 中位 %.2f(四分位 %.2f~%.2f),≥2 的 %d 條" % (q.median(), q.quantile(.25), q.quantile(.75), (q >= 2).sum()))
