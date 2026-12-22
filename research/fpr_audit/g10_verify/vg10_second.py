# -*- coding: utf-8 -*-
from vg10_first import *

for rel in ("target", "held", "max"):
    s1 = seg("^SOX", None, BEG, SPLIT - pd.Timedelta(days=1), True, True, False, 20, rel=rel)
    s2 = seg("SOXX", "SOXL", SPLIT, pd.Timestamp("2026-12-21"), False, True, False, 20, rel=rel)
    for nm, s in (("95-10", s1), ("10-26", s2)):
        q = stats(s.pnl); e = episodes(s.held.values, s.pnl.values); j = s.join(ref, rsuffix="_ref", how="outer")
        dh = (j.held - j.held_ref).abs(); dp = (j.pnl - j.pnl_ref).abs()
        print(rel, nm, "S %.3f ann %.2f%% dd %.2f%% mar %.3f PFep %.2f(%d) | held 差 max %.4f, >1e-3 天數 %d | pnl 差 max %.5f 均 %.6f" % (
            q["S"], q["ann"] * 100, q["dd"] * 100, q["mar"], pf(e), len(e), dh.max(), (dh > 1e-3).sum(), dp.max(), dp.mean()), "列數", len(s), j.target_ref.notna().sum(), j.target.isna().sum())
j = s1.join(ref, rsuffix="_ref", how="inner")
d = (j.target - j.target_ref).abs()
print(j[d > 1e-6][["a", "b", "target", "target_ref"]].head(20)); print((d > 1e-6).sum())
r = ref[ref.index < SPLIT]
same = (r.held != 0) & (r.held.shift(1) != 0)
rr = (r.held / r.held.shift(1) - 1)[same]
k = s1.ret.reindex(rr.index)
x = pd.DataFrame(dict(ref=rr, mine=k)).dropna(); x["diff"] = x.ref - x.mine
x = x[x["diff"].abs() < .003]
print(x.describe())
print(x.head(12))
