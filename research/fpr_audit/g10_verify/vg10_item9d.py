# -*- coding: utf-8 -*-
from vg10_core2 import *
import vg10_core2 as V2
from vg10_item9b import ledger
C = core(); S = lambda v: v.mean() / v.std() * 252 ** .5
d = V2._cache["II"]; idx = d["idx"]; cd = caldays(idx); t = C[1].target.values
print("\n######## 合成三倍 vs 真 SOXL(2010–2026)"); x = load("SOXX"); x = x[x.index <= END]; rs = pd.Series(synth3(x.close.values, x.index), x.index).reindex(idx).fillna(0).values
for lab, r in (("真 SOXL", d["r"]), ("合成三倍 SOXX", rs), ("純三倍 SOXX(無融資)", 3 * np.nan_to_num(x.close.pct_change().reindex(idx).values))):
    h, p, dq = account(t, r, cd, rel="max"); q = stats(p); print("   %-22s S %.2f MAR %.2f 對帳PF %.2f" % (lab, q["S"], q["mar"], pf(ledger(h, dq, r, cd)[:, 1])))
y = load("SOXL"); y = y[y.index <= END]; oo = (y.open.shift(-1) / y.open - 1).reindex(idx).fillna(0).values; h, p, dq = account(np.r_[0, t[:-1]], np.r_[0, oo[:-1]], cd, rel="max"); q = stats(p)
print("   隔日開盤成交:S %.2f MAR %.2f 對帳PF %.2f(同日收盤 %.2f)" % (q["S"], q["mar"], pf(ledger(h, dq, np.r_[0, oo[:-1]], cd)[:, 1]), stats(C[1].pnl)["S"]))
print("######## 漏單:每次該調整時有 5% / 10% / 20% 機率沒執行(隔天再試)")
rng = np.random.default_rng(3)
for pr in (.05, .1, .2):
    o = []
    for s in C:
        z = []
        for _ in range(8):
            w = s.target.values.copy(); miss = rng.random(len(w)) < pr; r = s.ret.values; c = caldays(s.index); h = 0.; p = np.zeros(len(w))
            for i in range(len(w)):
                p[i] = h * r[i] - max(h, 0) * .00039 * c[i]; h *= 1 + r[i]; k = w[i]
                if not miss[i] and ((k == 0 and h) or k * h < 0 or abs(k - h) > .25 * max(abs(k), abs(h), 1e-12)): p[i] -= abs(k - h) * .0007; h = k
            z.append(stats(p)["S"])
        o.append(np.mean(z))
    print("   %.0f%%:S %.2f / %.2f" % (pr * 100, *o))
print("######## 永續:訊號用官方收盤,收盤後才成交")
k = pd.read_pickle(os.path.join(RAW, "perp_SOXLUSDT_1m.pkl")); z = pd.to_datetime(k.open_time, unit="ms", utc=True).dt.tz_convert("America/New_York"); k["day"] = z.dt.strftime("%Y-%m-%d").values; k["m"] = (z.dt.hour * 60 + z.dt.minute).values
F = pd.read_csv(os.path.join(RAW, "funding_SOXLUSDT.csv")); tt = pd.Series(t, idx)
for off in (0, 1, 5, 16, 30, 60, 120):
    e = np.where(k.day == "2026-11-27", 780, 960); g = k[k.m.values == e + off - 1]; g = g[g.day >= "2026-05-18"].set_index(pd.to_datetime(g[g.day >= "2026-05-18"].day)); g = g[g.index.isin(idx) & (g.index <= "2026-12-18")]; r = g.close.pct_change().fillna(0).values; ts = g.open_time.values + 60000; fd = np.array([0.] + [F.r.values[(F.t.values > ts[i - 1]) & (F.t.values <= ts[i])].sum() for i in range(1, len(g))]); h, p, dq = account(tt.reindex(g.index).values, r, caldays(g.index), rel="max", fund_actual=fd); q = stats(p); print("   收盤後 %3d 分鐘成交:%d 日 合計 %+.1f%% S %.2f 回撤 %.1f%% 當分鐘成交額中位 %.0f 萬" % (off, len(g), p.sum() * 100, q["S"], q["dd"] * 100, g.quote_volume.median() / 1e4))
