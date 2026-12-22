# -*- coding: utf-8 -*-
from vg10_core2 import *
import vg10_core2 as V2
C = core(); al = pd.concat(C); al["prev"] = pd.concat([s.held.shift(1) for s in C]); z = al[al.ret >= .30]; print("標的三倍單日 ≥ +30%% 的日子 %d 天,當時部位:" % len(z), {str(k.date()): ("%+.0f%%" % (r * 100), "部位 %+.0f%%" % (h * 100)) for k, r, h in zip(z.index, z.ret, z.prev)})
s = al[al.prev < 0]; print("空單日最差 5 天", {str(k.date()): (round(100 * p, 1), "部位 %.0f%%" % (100 * h), "漲 %.0f%%" % (100 * r)) for k, p, h, r in zip(s.nsmallest(5, "pnl").index, s.nsmallest(5, "pnl").pnl, s.nsmallest(5, "pnl").prev, s.nsmallest(5, "pnl").ret)}, "|最大空單 %.0f%%;空單 ≥ 30%% 的天數 %d" % (al.held.min() * 100, (al.held <= -.3).sum()))
d = V2._cache["I"]; r = np.log(load("^SOX").close).diff(); ac = r.rolling(756).corr(r.shift(1)).reindex(d["idx"]).values; off = np.nan_to_num(ac, nan=-1) >= .10; p = account(target(d["a"] * ~off, d["b"], d["sd"]), d["r"], caldays(d["idx"]), rel="max")[1]; q, q0 = stats(p), stats(C[0].pnl); print("停用條款的代價 1995–2010:S %.3f → %.3f、MAR %.3f → %.3f、回撤 %.1f%% → %.1f%%;切換 %d 次" % (q0["S"], q["S"], q0["mar"], q["mar"], q0["dd"] * 100, q["dd"] * 100, (np.diff(off.astype(int)) != 0).sum()))
