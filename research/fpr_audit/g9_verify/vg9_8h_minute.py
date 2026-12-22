# -*- coding: utf-8 -*-
from vg9_fast import *

k = pd.read_pickle(G9 + "/perp_SOXLUSDT_1m.pkl"); t = pd.to_datetime(k.open_time, unit="ms", utc=True).dt.tz_convert("America/New_York"); k["d"] = t.dt.tz_localize(None).dt.normalize(); k["m"] = t.dt.hour * 60 + t.dt.minute
X = yf("SOXX"); L = yf("SOXL"); q = k[(k.m >= 955) & (k.m <= 965)].pivot(index="d", columns="m", values="close"); v = k[(k.m >= 955) & (k.m <= 965)].pivot(index="d", columns="m", values="quote_volume"); q = q[q.index.isin(X.index) & (q.index != "2026-11-27")]
f = feats_f(X.c.to_numpy(), X.h.to_numpy(), X.l.to_numpy()); F = pd.DataFrame({a: f[a] for a in ("ibs", "r2", "s200", "c", "z3")}, index=X.index).reindex(q.index)
ret = lambda a, b: q[b] / q[a] - 1
print("收盤附近每分鐘成交額中位(USDT):", {int(c): int(v[c].median()) for c in (958, 959, 960, 961)})
for nm, m in (("全部", F.c > 0), ("IBS<0.2", F.ibs < .2), ("IBS>0.8", F.ibs > .8), ("RSI2<10", F.r2 < 10), ("RSI2>90", F.r2 > 90), ("RSI2<10 且在 SMA200 上", (F.r2 < 10) & (F.c > F.s200)), ("z3<−1", F.z3 < -1)):
    a, b, c = ret(959, 960)[m], ret(958, 959)[m], ret(959, 965)[m]; o = (q[959] / L.c.reindex(q.index) - 1)[m]
    print("  %-22s n %3d | 15:59→16:00 那根 %+.2f%%(t %.1f)| 15:58→15:59 %+.2f%% | 15:59→16:05 %+.2f%%(t %.1f)| 15:59 對 ETF 官方收盤 %+.2f%%" % (nm, m.sum(), a.mean() * 100, tstat(a), b.mean() * 100, c.mean() * 100, tstat(c), o.mean() * 100))
