# -*- coding: utf-8 -*-
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    from vg10_item8 import *
sd0 = pd.Series(indicators(x, v.values, zwin=20)["sd20"], x.index).reindex(d.index).values
run(np.minimum(1, .02 / (3 * sd0)), show="長抱(官方收盤波動)"); r = d.fill.pct_change().fillna(0).values
for b in (0., .1, .25, .4):
    h, p, dq = account(np.minimum(1, .02 / (3 * sd0)), r, caldays(d.index), rel="max", band=b, fund_actual=fund); q = stats(p); print("   門檻 %.0f%%:%+.1f%% 回撤 %.1f%%" % (b * 100, p.sum() * 100, q["dd"] * 100))
o = []
for b in (0., .1, .25, .4):
    h, p, dq = account(w, r, caldays(d.index), rel="max", band=b, fund_actual=fund); o.append("門檻 %.0f%% %+.1f%%" % (b * 100, p.sum() * 100))
print("核心對門檻:", " ".join(o))
