# -*- coding: utf-8 -*-
from vg9_fast import *

US = ["^NDX", "^GSPC", "^DJI", "^RUT", "XLK", "XLF", "XLE", "XLI", "XLY", "XLV", "XLB", "XLP", "XLU"]
INTL = ["^N225", "^GDAXI", "^FTSE", "^FCHI", "^HSI", "^KS11", "^TWII", "^AXJO", "^GSPTSE", "^BVSP", "^BSESN", "^SSMI", "^AEX", "^MXX"]
CH = ["NVDA", "AMD", "INTC", "MU", "AMAT", "LRCX", "KLAC", "TXN", "ADI", "TSM", "ASML", "QCOM", "MCHP", "TER"]
irx = yf("^IRX"); D = lambda ix: ix.to_numpy().astype("datetime64[D]"); S0 = np.datetime64("2010-03-11"); w = real_seg()


def s3(c, ix, lev=3):
    r = pd.Series(c, index=ix).pct_change().fillna(0).to_numpy(); y = irx["c"].reindex(irx.index.union(ix)).ffill().reindex(ix).fillna(0).to_numpy() / 100
    return np.cumprod(1 + lev * r - (((lev - 1) * y + .0095) / 252 if lev > 1 else 0))


def one(sym, lev, key=C, start="1990-01-02"):
    d = yf(sym); d = d[d.index <= "2026-12-21"]; lo = int(np.searchsorted(d.index, pd.Timestamp(start))); return book([(D(d.index), s3(d.c.to_numpy(), d.index, lev), prep(feats_f(d.c.to_numpy())), lo)], [key], last=True)[key]


for grp, nm, lev in ((INTL, "海外", 3), (CH, "半導體個股一倍", 1), (US, "美股 13 檔", 3)):
    X = {t: one(t, lev) for t in grp}; o = [pf(b["net"][b["day"] < S0]) for b in X.values()]; z = [pf(b["net"][b["day"] >= S0]) for b in X.values()]; al = [pf(b["net"]) for b in X.values()]
    v = pd.concat([pd.Series(b["net"], index=b["day"]) for b in X.values()]); g = v.groupby(level=0).mean(); a, q = g[g.index < pd.Timestamp("2010-03-11")], g[g.index >= pd.Timestamp("2010-03-11")]
    print("%-14s C:各檔 PF 中位 前 %.2f 後 %.2f 全 %.2f;按日 前 %+.2f%% PF %.2f t %.1f 後 %+.2f%% PF %.2f t %.1f" % (nm, np.median(o), np.median(z), np.median(al), a.mean() * 100, pf(a), tstat(a), q.mean() * 100, pf(q), tstat(q)))
USX = X
a = w["a"]; B = book([w["seg"][0]], [C])[C]; i, j, s, dy = B["i"], B["j"], B["side"], B["day"]


def alt(c, ix, nm):
    p = pd.Series(s3(c, ix), index=ix).reindex(a.index).to_numpy(); m = np.isfinite(p[i]) & np.isfinite(p[j]); d = (B["out"] - dy).astype(int); f = lambda P: (s * (P[j] / P[i] - 1) - np.where(s > 0, FUND * d, 0) - BASE)[m]
    print("  損益改用 %-14s 涵蓋 %d/%d 筆(%s 起)PF %.2f;同一批筆數用 ^SOX 合成價 PF %.2f" % (nm, m.sum(), len(i), str(ix[0].date()), pf(f(p)), pf(f(w["seg"][0][1]))))


R_ = pd.DataFrame({k: yf(k).c.pct_change() for k in CH}).sort_index(); R_ = R_[(R_.index >= "1990-01-02") & (R_.index < SPLIT)]
for nm, ks in (("9 檔", ["AMD", "INTC", "MU", "AMAT", "LRCX", "KLAC", "TXN", "ADI", "TER"]), ("10 檔(+QCOM)", ["AMD", "INTC", "MU", "AMAT", "LRCX", "KLAC", "TXN", "ADI", "TER", "QCOM"]), ("14 檔", CH)):
    m = R_[ks].mean(axis=1).fillna(0); e = (1 + m).cumprod(); alt(e.to_numpy(), e.index, "等權 " + nm); lo = int(np.searchsorted(e.index, pd.Timestamp("1994-05-04"))); b = book([(D(e.index), s3(e.to_numpy(), e.index), prep(feats_f(e.to_numpy())), lo)], [C])[C]; print("     訊號也改等權 %s:n %d PF %.2f" % (nm, len(b["net"]), pf(b["net"])))
for t in ("SMH", "SOXX"):
    d = yf(t); d = d[d.index < SPLIT]; alt(d.c.to_numpy(), d.index, t)
for nm, k in (("C", C), ("R", R)):
    b = book(w["seg"], [k], last=True)[k]
    for q in (0, 1):
        m = b["seg"] == q; o = np.argsort(b["out"][m], kind="stable"); v = b["net"][m][o]; e = np.concatenate([[1], np.cumprod(1 + .25 * v)]); yr = (b["out"][m].max() - b["day"][m].min()).astype(int) / 365.25; print("  %s 段%d 每筆 25%%:年化 %+.1f%% 回撤 %.0f%%" % (nm, q, 100 * (e[-1] ** (1 / yr) - 1), 100 * (1 - e / np.maximum.accumulate(e)).max()))
r = np.diff(w["soxl"].to_numpy()[w["lo"]:]) / w["soxl"].to_numpy()[w["lo"]:-1]; e = np.cumprod(1 + .25 * (r - FUND * 365 / 252)); yr = (D(w["b"].index)[-1] - S0).astype(int) / 365.25; print("  對照:SOXL 固定 25%% 每日再平衡(扣同樣資金費)年化 %+.1f%%,回撤 %.0f%%" % (100 * (e[-1] ** (1 / yr) - 1), 100 * (1 - e / np.maximum.accumulate(e)).max()))
b = book(w["seg"], [C], last=True)[C]; v = b["net"][b["seg"] == 1]; rs = v.mean() / v.std(ddof=1); se = 1 / np.sqrt(len(v))
u = [(lambda q: (q.mean() / q.std(ddof=1), len(q)))(x["net"][x["day"] >= S0]) for x in USX.values()]; m = np.array([x[0] for x in u]); vs = np.array([1 / x[1] for x in u]); mu = np.average(m, weights=1 / vs); tau2 = max(m.var(ddof=1) - vs.mean(), 0)
print("2010 後每筆 平均/標準差:SOXL %.3f(se %.3f);美股 13 檔平均 %.3f、檔間標準差 %.3f(扣抽樣誤差後 %.3f)" % (rs, se, mu, m.std(ddof=1), np.sqrt(tau2)))
for t in (.05, .08, .12, .2):
    k = (rs / se ** 2 + mu / t ** 2) / (1 / se ** 2 + 1 / t ** 2); sd = 1 / np.sqrt(1 / se ** 2 + 1 / t ** 2); f = lambda z: pf(v - (rs - z) * v.std(ddof=1)); print("  檔間真差異 %.2f → 收縮後 %.3f ± %.3f → PF %.2f(80%% 區間 %.2f~%.2f),P(PF≥2) ≈ %.0f%%" % (t, k, sd, f(k), f(k - 1.2816 * sd), f(k + 1.2816 * sd), 100 * np.mean([f(z) >= 2 for z in np.random.default_rng(0).normal(k, sd, 4000)])))
