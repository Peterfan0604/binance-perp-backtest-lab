# -*- coding: utf-8 -*-
from scipy.signal import lfilter
from vg9_fast import *

w = real_seg(); c = w["b"].c.to_numpy(); D, px, _, lo = w["seg"][1]; n = len(c); rg = np.random.default_rng(8)
lr = np.concatenate([[0], np.diff(np.log(c))]); g = np.diff(c); u, d = np.maximum(g, 0), np.maximum(-g, 0)
au = np.concatenate([[0], lfilter([.5], [1, -.5], u, zi=[.5 * u[0]])[0]]); ad = np.concatenate([[0], lfilter([.5], [1, -.5], d, zi=[.5 * d[0]])[0]]); cs = np.concatenate([[0], np.cumsum(c)])
s4, s199 = np.full(n, np.nan), np.full(n, np.nan); s4[4:] = cs[4:n] - cs[:n - 4]; s199[199:] = cs[199:n] - cs[:n - 199]; m19 = pd.Series(lr).rolling(19).sum().shift(1).to_numpy(); q19 = pd.Series(lr ** 2).rolling(19).sum().shift(1).to_numpy(); vol = pd.Series(lr).rolling(20).std().bfill().to_numpy()
pc, pa, pd_ = np.concatenate([[c[0]], c[:-1]]), np.concatenate([[0], au[:-1]]), np.concatenate([[0], ad[:-1]])


def one(sig, fill):
    q = c * (1 + rg.normal(0, 1, n) * sig); z = q - pc; r2 = 100 * (pa + np.maximum(z, 0)) / np.maximum(pa + pd_ + np.abs(z), 1e-12); lq = np.log(q / pc); mu = (m19 + lq) / 20; sd = np.sqrt((q19 + lq ** 2 - 20 * mu ** 2) / 19); z3 = np.full(n, np.nan); z3[3:] = np.log(q[3:] / c[:-3]) / (sd[3:] * np.sqrt(3))
    up, dn, xl, xs = q > (s199 + q) / 200, q < (s199 + q) / 200, q > (s4 + q) / 5, q < (s4 + q) / 5; p = px * (1 + rg.normal(0, 1, n) * fill); o = []
    for a, b in ((up & (r2 < 5), dn & (r2 > 95)), (up & (z3 < -1.25), dn & (z3 > 1.25))):
        v = []
        for s, E, X in ((1, a, xl), (-1, b, xs)):
            I, J = leg(np.flatnonzero(E), np.flatnonzero(X).tolist(), 10, n, lo, True); v.append(s * (p[J] / p[I] - 1) - (FUND * (D[J] - D[I]).astype(int) if s > 0 else 0) - BASE)
        o.append(pf(np.concatenate(v)))
    return o


print("自檢 0 誤差:", np.round(one(0, 0), 3))
pv = vol[w["b"].index >= "2026-05-15"].mean()
for nm, s, f in (("作者:每天 0.22% / 0.20%", .0022, .0020), ("依波動縮放(永續期 = 0.22% / 0.20%)", .0022 * vol / pv, .0020 * vol / pv), ("只縮放一半", .0022 * np.sqrt(vol / pv), .0020 * np.sqrt(vol / pv))):
    r = np.array([one(s, f) for _ in range(1500)]); print("%-34s C 中位 %.2f(10–90%% %.2f~%.2f)≥2 %.0f%% | R 中位 %.2f(%.2f~%.2f)≥2 %.0f%%" % (nm, np.median(r[:, 0]), *np.quantile(r[:, 0], [.1, .9]), 100 * (r[:, 0] >= 2).mean(), np.median(r[:, 1]), *np.quantile(r[:, 1], [.1, .9]), 100 * (r[:, 1] >= 2).mean()))
k = pd.read_pickle(G9 + "/perp_SOXLUSDT_1m.pkl"); t = pd.to_datetime(k.open_time, unit="ms", utc=True).dt.tz_convert("America/New_York"); k["d"] = t.dt.tz_localize(None).dt.normalize(); k["m"] = t.dt.hour * 60 + t.dt.minute
p = k[k.m == 958].set_index("d").close; x, L = yf("SOXX").c, yf("SOXL").c; ix = p.index.intersection(x.index).difference([pd.Timestamp("2026-11-27")]); e = x.shift(1)[ix] * (1 + (p[ix] / L.shift(1)[ix] - 1) / 3) / x[ix] - 1; a = (x / x.shift(1) - 1).abs()[ix]
print("推估誤差:全部標準差 %.3f%%;當日 |漲跌| 小於中位 %.3f%%、大於中位 %.3f%%;最大四分之一 %.3f%%;與 |漲跌| 的相關 %.2f;SOXX 每日波動 永續期 %.2f%% / 2010 後 %.2f%%" % (e.std() * 100, e[a <= a.median()].std() * 100, e[a > a.median()].std() * 100, e[a > a.quantile(.75)].std() * 100, e.abs().corr(a), x.pct_change()[ix].std() * 100, x.pct_change()[x.index >= SPLIT].std() * 100))
