# -*- coding: utf-8 -*-
from vg9_fast import *

w = real_seg(); irx = w["irx"]; L0 = yf("SOXL"); a, b, lo = w["a"], w["b"], w["lo"]
f0, f1 = feats_f(a.c, a.h.to_numpy(), a.l.to_numpy()), feats_f(b.c, b.h.to_numpy(), b.l.to_numpy())
p0 = w["seg"][0][1]; p1 = w["soxl"].to_numpy(); D0, D1 = w["seg"][0][0], w["seg"][1][0]
c = a.c.to_numpy(); pp = np.concatenate([[np.nan], p0[:-1]]); cp = np.concatenate([[np.nan], c[:-1]])
lo0, hi0, op0 = pp * (1 + 3 * (a.l.to_numpy() / cp - 1)), pp * (1 + 3 * (a.h.to_numpy() / cp - 1)), np.full(len(c), np.nan)
S1 = L0.reindex(b.index); lo1, hi1, op1 = S1.l.to_numpy(), S1.h.to_numpy(), S1.o.to_numpy()


def sim(f, D, px, lw, hg, op, start, key="C", stop=None, lag=0, ent="c", ext="c", last=True):
    up, dn = f["c"] > f["s200"], f["c"] < f["s200"]; osc = (f["r2"] < 5, f["r2"] > 95) if key == "C" else (f["z3"] < -1.25, f["z3"] > 1.25)
    R_ = []; n = len(px)
    for s, E, X in ((1, up & osc[0], f["c"] > f["s5"]), (-1, dn & osc[1], f["c"] < f["s5"])):
        if lag: E = np.concatenate([np.zeros(lag, bool), E[:-lag]]); X = np.concatenate([np.zeros(lag, bool), X[:-lag]])
        i = start
        while i < n - 1:
            if not E[i]: i += 1; continue
            e = i; pe = px[i] if ent == "c" else op[i + 1]; j = i + 1; mae = 0.0; st = False
            while True:
                bad = lw[j] if s > 0 else hg[j]; m = s * (bad / pe - 1)
                if stop and m <= -stop:
                    lim = pe * (1 - s * stop); q = lim if not np.isfinite(op[j]) else (min(op[j], lim) if s > 0 else max(op[j], lim)); pxo = q; st = True; mae = min(mae, m); break
                mae = min(mae, m)
                if X[j] or j - i >= 10 or j == n - 1: pxo = px[j] if ext == "c" else op[min(j + 1, n - 1)]; break
                j += 1
            d = int((D[j] - D[e]).astype(int)); R_.append((D[e], s, s * (pxo / pe - 1) - (FUND * d if s > 0 else 0) - BASE, mae, j - e, st)); i = j
    return pd.DataFrame(R_, columns=["day", "side", "net", "mae", "hold", "stop"])


W0, W1 = (f0, D0, p0, lo0, hi0, op0, 0), (f1, D1, p1, lo1, hi1, op1, lo)
print("== A. 停損完整表(1994–2010 / 2010–2026)")
for key in ("C", "R"):
    for st in (None, .10, .15, .20, .25, .30, .35, .40):
        x, y = sim(*W0, key=key, stop=st), sim(*W1, key=key, stop=st); print("  %s 停損 %-5s %.2f(%d,觸發%d) / %.2f(%d,觸發%d)  最差 %+.0f%% / %+.0f%%" % (key, st, pf(x.net), len(x), x.stop.sum(), pf(y.net), len(y), y.stop.sum(), x.net.min() * 100, y.net.min() * 100))
    x, y = sim(*W0, key=key, lag=1), sim(*W1, key=key, lag=1); print("  %s 晚一天 %.2f / %.2f" % (key, pf(x.net), pf(y.net)), end=" | ")
    y = sim(*W1, key=key, ent="o"); print("隔日開盤進、收盤出 %.2f" % pf(y.net), end=" | "); y = sim(*W1, key=key, ent="o", ext="o"); print("隔日開盤進出 %.2f" % pf(y.net))
    x, y = sim(*W0, key=key), sim(*W1, key=key); print("  %s 最大浮虧:1994–2010 %.0f%%(空單 %.0f%%)/ 2010–2026 %.0f%%;浮虧超過 20%% 的筆數 %d/%d / %d/%d" % (key, x.mae.min() * 100, x[x.side < 0].mae.min() * 100, y.mae.min() * 100, (x.mae < -.2).sum(), len(x), (y.mae < -.2).sum(), len(y)))

print("== B. 執行誤差模擬(2010–2026,C / R;訊號用官方收盤 × (1+誤差),成交 = SOXL 收盤 × (1+誤差))")
sx = b.c.to_numpy(); n = len(sx); rg = np.random.default_rng(11); lr = np.concatenate([[0], np.diff(np.log(sx))]); vol = pd.Series(lr).rolling(20).std().bfill().to_numpy()
pv = vol[b.index >= "2026-05-15"].mean(); print("  永續期間 SOXX 20 日波動 %.2f%%/日,全期 %.2f%%" % (pv * 100, vol[lo:].mean() * 100))
d = np.diff(sx); u, dd = np.maximum(d, 0), np.maximum(-d, 0); au, ad = np.zeros(n), np.zeros(n); au[1], ad[1] = u[0], dd[0]
for i in range(2, n): au[i], ad[i] = (au[i - 1] + u[i - 1]) / 2, (ad[i - 1] + dd[i - 1]) / 2
s4 = np.concatenate([np.full(4, np.nan), [sx[i - 4:i].sum() for i in range(4, n)]]); s199 = np.concatenate([np.full(199, np.nan), [sx[i - 199:i].sum() for i in range(199, n)]])


def noisy(eps):
    q = sx * (1 + eps); g = q - np.concatenate([[sx[0]], sx[:-1]]); A = (np.concatenate([[0], au[:-1]]) + np.maximum(g, 0)) / 2; Z = (np.concatenate([[0], ad[:-1]]) + np.maximum(-g, 0)) / 2
    r2 = 100 * A / np.maximum(A + Z, 1e-12); l3 = np.concatenate([np.full(3, np.nan), np.log(q[3:] / sx[:-3])]); lq = np.log(q / np.concatenate([[sx[0]], sx[:-1]]))
    m19 = pd.Series(lr).rolling(19).sum().shift(1).to_numpy(); q19 = pd.Series(lr ** 2).rolling(19).sum().shift(1).to_numpy(); mu = (m19 + lq) / 20; sd = np.sqrt((q19 + lq ** 2 - 20 * mu ** 2) / 19)
    return dict(c=q, s200=(s199 + q) / 200, s5=(s4 + q) / 5, r2=r2, z3=l3 / (sd * np.sqrt(3)))


z = noisy(np.zeros(n)); print("  自檢:誤差 0 時 C %.3f R %.3f" % tuple(pf(sim(z, D1, p1, lo1, hi1, op1, lo, key=k).net) for k in ("C", "R")))
for nm, ss, sf in (("推估誤差 0.22%×(當日波動/永續期波動)、成交誤差 0.2%", .00216, .0020), ("推估誤差 0.22%、成交誤差 0.5%(16:00 那根)", .00216, .0049), ("推估誤差加倍、成交 0.5%", .00432, .0049)):
    r = {"C": [], "R": []}
    for _ in range(150):
        k = vol / pv; f = noisy(rg.normal(0, ss, n) * k); pn = p1 * (1 + rg.normal(0, sf, n) * k)
        for kk in ("C", "R"): r[kk].append(pf(sim(f, D1, pn, lo1, hi1, op1, lo, key=kk).net))
    print("  %s:" % nm, " | ".join("%s 中位 %.2f [5%%~95%%:%.2f~%.2f] PF≥2 %.0f%%" % (kk, np.median(v), *np.quantile(v, [.05, .95]), 100 * np.mean(np.array(v) >= 2)) for kk, v in r.items()))
print("== C. 只有進場吃到系統性不利偏差(做多買貴、做空賣便宜)")
for kk in ("C", "R"):
    v = sim(*W1, key=kk).net.to_numpy(); print("  %s" % kk, {"%.2f%%" % (e * 100): round(pf(v - e), 2) for e in (0, .001, .002, .003, .0047, .006, .01)})
