# -*- coding: utf-8 -*-
from vg10_core2 import *
for t in ("^NDX", "^GSPC"):
    s = load(t); s = s[(s.index >= "1986-01-01") & (s.index <= "1987-12-31")]
    for lab, vv in (("VXO 22/28/36", (22., 28., 36.)), ("假設 B 都沒觸發", (15., 15., 15.))):
        v = pd.Series(15., s.index); v[pd.Timestamp("1987-10-14")], v[pd.Timestamp("1987-10-15")], v[pd.Timestamp("1987-10-16")] = vv; I, pa, pb, A, B = signals(s, v.values); w = pd.Series(target(pa.mean(1), pb.mean(1), I["sd20"]), s.index)[pd.Timestamp("1987-10-16")]; r = s.close.pct_change()[pd.Timestamp("1987-10-19")]; print("%-6s %-14s 10-16 收盤目標 %.0f%% 權益,10-19 標的 %.1f%% → 1 倍單日 %.0f%%、2 倍 %.0f%%、3 倍 %.0f%%" % (t, lab, w * 100, r * 100, w * 300 * r, w * 600 * r, w * 900 * r))
C = core(); al = pd.concat(C); al["prev"] = pd.concat([s.held.shift(1) for s in C]); al["vix_prev"] = VIX.reindex(al.index).shift(1); z = al.nsmallest(10, "pnl")[["prev", "ret", "pnl", "vix_prev"]]; print((z * [100, 100, 100, 1]).round(1).to_string())
h = pd.concat([s.held for s in C]); v = VIX.reindex(h.index); print("部位最大的 5%% 日子,平均 VIX %.0f;SOXL 隔日報酬:平均 %+.1f%%、最差 %+.1f%%、標準差 %.1f%%" % (v[h >= h.quantile(.95)].mean(), 100 * al.ret.shift(-1)[h >= h.quantile(.95)].mean(), 100 * al.ret.shift(-1)[h >= h.quantile(.95)].min(), 100 * al.ret.shift(-1)[h >= h.quantile(.95)].std()))
print("1997-10 逐日:", {str(k.date()): (round(100 * a, 1), round(100 * b, 1)) for k, a, b in zip(al["1997-10-09":"1997-10-29"].index, al["1997-10-09":"1997-10-29"].prev, al["1997-10-09":"1997-10-29"].pnl)})
