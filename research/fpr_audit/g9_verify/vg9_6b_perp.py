# -*- coding: utf-8 -*-
from vg9_fast import *

k = pd.read_pickle(G9 + "/perp_SOXLUSDT_1m.pkl"); print("1m 欄位", list(k.columns), len(k), pd.Timestamp(k.open_time.iloc[0], unit="ms"), pd.Timestamp(k.open_time.iloc[-1], unit="ms"))
t = pd.to_datetime(k.open_time, unit="ms", utc=True).dt.tz_convert("America/New_York")
k["d"] = t.dt.tz_localize(None).dt.normalize(); k["m"] = t.dt.hour * 60 + t.dt.minute
soxx, soxl = yf("SOXX"), yf("SOXL"); fu = pd.read_csv(G9 + "/funding_SOXLUSDT.csv")
half = {pd.Timestamp("2026-11-27")}
rows = []
for d, g in k[(k.m >= 9 * 60 + 30) & (k.m <= 16 * 60 + 5)].groupby("d"):
    if d not in soxl.index: continue
    e = 13 * 60 if d in half else 16 * 60
    q = g.set_index("m")
    if not {e - 2, e - 1, e} <= set(q.index): continue
    rows.append((d, q.close[e - 2], q.close[e - 1], q.close[e], q.high[(q.index < e)].max(), q.low[(q.index < e)].min(), q.open_time[e - 1] + 60000, q.close.get(e + 5, np.nan)))
P = pd.DataFrame(rows, columns=["d", "p58", "p59", "p60", "hi", "lo", "ts", "p65"]).set_index("d")
print("永續交易日", len(P), P.index[0].date(), P.index[-1].date())
prev = lambda s: s.shift(1).reindex(P.index)
est = prev(soxx.c) * (1 + (P.p58 / prev(soxl.c) - 1) / 3)
e = est / soxx.c.reindex(P.index) - 1; print("SOXX 15:59 推估 − 官方收盤:標準差 %.3f%% 最大 %.2f%%;永續 15:59 收盤 − SOXL 官方收盤:平均 %+.3f%% 標準差 %.3f%% 最大 %.2f%%;16:00 那根 平均 %+.3f%% 標準差 %.3f%%" % (
    e.std() * 100, e.abs().max() * 100, (P.p59 / soxl.c.reindex(P.index) - 1).mean() * 100, (P.p59 / soxl.c.reindex(P.index) - 1).std() * 100, (P.p59 / soxl.c.reindex(P.index) - 1).abs().max() * 100, (P.p60 / soxl.c.reindex(P.index) - 1).mean() * 100, (P.p60 / soxl.c.reindex(P.index) - 1).std() * 100))
sig = {}
for d in P.index:
    h = np.concatenate([soxx.c[soxx.index < d].to_numpy()[-700:], [est[d]]]); f = feats_f(h)
    sig[d] = {a: f[a][-1] for a in ("c", "s200", "s5", "r2", "z3")}
F = pd.DataFrame(sig).T
o = feats_f(soxx.c.to_numpy()); O = pd.DataFrame({a: o[a] for a in ("c", "s200", "s5", "r2", "z3")}, index=soxx.index).reindex(P.index)


def rule(F, nm):
    up, dn = F.c > F.s200, F.c < F.s200
    a, b = (F.r2 < 5, F.r2 > 95) if nm == "C" else (F.z3 < -1.25, F.z3 > 1.25)
    return (up & a).to_numpy(), (dn & b).to_numpy(), (F.c > F.s5).to_numpy(), (F.c < F.s5).to_numpy()


def fund(t0, t1, s):
    m = (fu.t > t0) & (fu.t <= t1); return s * fu.r[m].sum()


for nm in ("C", "R"):
    for src, X in (("15:59 推估", F), ("官方收盤", O)):
        L, S, XL, XS = rule(X, nm)
        for px_nm in ("p59", "p60", "p65"):
            q = trades(P.index, L, S, XL, XS, P[px_nm].to_numpy(), 10, keep_open=True)
            if not len(q): print(nm, src, "無交易"); continue
            q["fr"] = [fund(P.ts.iloc[i], P.ts.iloc[j], s) for i, j, s in zip(q.i, q.j, q.side)]; q["n2"] = q.gross - q.fr - BASE
            print("%s 訊號=%s 成交=%s:n %d PF %.2f 合計 %+.1f%%  (資金費改用估計:PF %.2f)" % (nm, src, px_nm, len(q), pf(q.n2), q.n2.sum() * 100, pf(q.net)))
            if src == "15:59 推估" and px_nm == "p59":
                q["mae"] = [(P.lo.iloc[i + 1:j + 1].min() / P.p59.iloc[i] - 1) if s > 0 else (1 - P.hi.iloc[i + 1:j + 1].max() / P.p59.iloc[i]) for i, j, s in zip(q.i, q.j, q.side)]
                print(q[["day", "out", "side", "hold", "gross", "fr", "n2", "mae"]].round(4).to_string(index=False))
                q[["day", "out", "side", "n2", "gross"]].to_csv(TMP + "/my_perp_%s.csv" % nm, index=False)
    for a, b, n in zip(rule(F, nm), rule(O, nm), ("多進", "空進", "多出", "空出")):
        d = np.flatnonzero(a != b); print("   訊號不一致(推估 vs 官方)", n, len(d), [str(P.index[i].date()) for i in d][:6], end=" ")
    print()
for nm in ("C", "R"):
    L, S, XL, XS = rule(O, nm); q = trades(P.index, L, S, XL, XS, soxl.c.reindex(P.index).to_numpy(), 10, keep_open=True); print("同期 ETF 官方收盤", nm, len(q), "PF %.2f 合計 %+.1f%%" % (pf(q.net), q.net.sum() * 100), [(str(a.date()), round(b, 3)) for a, b in zip(q.day, q.net)])
fu["d"] = pd.to_datetime(fu.t, unit="ms"); print("資金費:%s ~ %s,平均每 8h %.5f%%、每日 %.4f%%;為零的比例 %.0f%%;最高單期 %.3f%%" % (fu.d.min(), fu.d.max(), fu.r.mean() * 100, fu.r.mean() * 300, (fu.r == 0).mean() * 100, fu.r.max() * 100))
m = fu.groupby(fu.d.dt.to_period("M")).r.agg(["mean", "sum", "count"]); print((m["mean"] * 300 * 100).round(3).to_dict() if False else {str(a): round(b * 300, 4) for a, b in m["mean"].items()})
