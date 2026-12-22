# -*- coding: utf-8 -*-
from vg10_core2 import *
import sys; sys.path.insert(0, ROOT); os.chdir(ROOT)
import soxl_lab5 as N, soxl_lab as L, soxl_lab3 as G


def mine(s, vix):
    v = vix.reindex(s.index).ffill().values; I, pa, pb, A, B = signals(s, v); a, b = pa.mean(1), pb.mean(1); r = np.log(s.close).diff(); return target(a, b, I["sd20"]), target(0 * a, b, I["sd20"]), a, b, r.rolling(756).corr(r.shift(1))


def chk(lab, tic, day, hour=17):
    s = load(tic); s = s[s.index <= day]; w, wb, a, b, ac = mine(s, VIX); x = G.rd(tic); x = x[x.index <= day]; v = N.advice(x, G.rd("^VIX").close, (pd.Timestamp(day) + pd.Timedelta(hours=hour)).tz_localize(L.NY)); st = ac.iloc[-1] >= .10; st0 = ac.iloc[-2] >= .10; want = wb[-1] if st else w[-1]; prev = wb[-2] if st0 else w[-2]
    print("%-22s 自相關 %.4f 停用 %s|目標:他們 %+.4f 我 %+.4f(完整 %+.4f、只 B %+.4f)前一日 %+.4f / %+.4f %s live=%s" % (lab, ac.iloc[-1], v["stop"], v["target"], want, w[-1], wb[-1], v["prev"], prev, "OK" if abs(v["target"] - want) < 1e-9 and abs(v["prev"] - prev) < 1e-9 and v["stop"] == st and abs(v["a"] - a[-1]) < 1e-9 and abs(v["b"] - b[-1]) < 1e-9 else "**不同**", v["live"]))


for lab, t, d in (("SOXX 今天", "SOXX", "2026-12-21"), ("^SOX 1997-05-05", "^SOX", "1997-05-05"), ("^SOX 1997-05-06", "^SOX", "1997-05-06"), ("^SOX 1997-10-27", "^SOX", "1997-10-27"), ("^SOX 1997-10-28", "^SOX", "1997-10-28"), ("^NDX 1992-10-05", "^NDX", "1992-10-05"), ("SOXX 2020-03-09", "SOXX", "2020-03-09")): chk(lab, t, d)
x, vx = G.rd("SOXX"), G.rd("^VIX").close
for now in ("2026-12-21 15:59", "2026-12-21 16:00", "2026-12-22 03:00", "2026-12-24 12:59", "2026-12-24 13:00"):
    q = x.copy(); n = pd.Timestamp(now)
    if n.day == 24: q.loc[pd.Timestamp("2026-12-24")] = q.iloc[-1]
    print("  now", now, "live =", N.advice(q, vx, n.tz_localize(L.NY))["live"])
for px, w in ((44.24, -.0262), (44.24, .5), (44.24, .12), (44.24, .10), (44.24, .09), (44.24, -.4)): print("  停損價 部位 %+.0f%% → %s;照這個價格的虧損 = %s" % (w * 100, N.stop_price(px, w), None if N.stop_price(px, w) is None else round(w * (N.stop_price(px, w) / px - 1), 4)))
