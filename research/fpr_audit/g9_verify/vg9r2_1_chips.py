# -*- coding: utf-8 -*-
from vg9_fast import *

w = real_seg(); a = w["a"]; irx = w["irx"]; B = book([w["seg"][0]], [C], last=True)[C]; i, j, s = B["i"], B["j"], B["side"]; d = (B["out"] - B["day"]).astype(int)
K = ["INTC", "AMD", "TXN", "AMAT", "ADI", "KLAC", "MU", "LRCX", "TER", "MCHP"]
for nm, st in (("從 1994-05 起算", "1994-05-04"), ("從 1993-01 起算", "1993-01-04")):
    r = pd.DataFrame({k: yf(k).c.pct_change() for k in K}).sort_index(); r = r[(r.index >= st) & (r.index < SPLIT)]; e = (1 + r.clip(-.5, 1).mean(axis=1).fillna(0)).cumprod(); p = pd.Series(synth3(e.to_numpy(), e.index, irx), index=e.index); q = p.reindex(a.index).to_numpy(); v = s * (q[j] / q[i] - 1) - np.where(s > 0, FUND * d, 0) - BASE
    lo = int(np.searchsorted(e.index, pd.Timestamp("1994-05-04"))); b = book([(e.index.to_numpy().astype("datetime64[D]"), p.to_numpy(), prep(feats_f(e.to_numpy())), lo)], [C], last=True)[C]; print(nm, "損益改用 10 檔等權 PF %.3f(%d 筆);訊號也改 PF %.3f(%d 筆)" % (pf(v), len(v), pf(b["net"]), len(b["net"])))
