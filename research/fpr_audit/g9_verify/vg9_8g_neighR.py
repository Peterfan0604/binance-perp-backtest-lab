# -*- coding: utf-8 -*-
from vg9_fast import *

w = real_seg(); W = []
for q, d in enumerate((w["a"], w["b"])):
    W.append((d.c.to_numpy(), w["seg"][q][0], w["seg"][q][1], w["seg"][q][3]))


def pfs(q, k=3, th=1.25, tl=200, ex=5, mh=10, vn=20):
    c, D, px, lo = W[q]; lr = np.concatenate([[np.nan], np.diff(np.log(c))]); sd = pd.Series(lr).rolling(vn).std().to_numpy(); z = np.full(len(c), np.nan); z[k:] = np.log(c[k:] / c[:-k]); z /= sd * np.sqrt(k); m, s = sma(c, tl), sma(c, ex); v = []
    with np.errstate(invalid="ignore"):
        for sd_ in (1, -1):
            E = (c > m) & (z < -th) if sd_ > 0 else (c < m) & (z > th); X = c > s if sd_ > 0 else c < s
            I, J = leg(np.flatnonzero(E), np.flatnonzero(X).tolist(), mh, len(c), lo, True)
            if len(I): v.append(sd_ * (px[J] / px[I] - 1) - (FUND * (D[J] - D[I]).astype(int) if sd_ > 0 else 0) - BASE)
    return np.concatenate(v)


def pr(nm, L):
    print("%-12s" % nm, "  ".join("%s: %.2f(%d)/%.2f(%d)" % (t, pf(a), len(a), pf(b), len(b)) for t, a, b in L))
print("R 的鄰近參數:PF 1994–2010(n)/2010–2026(n)")
pr("門檻", [(t, pfs(0, th=t), pfs(1, th=t)) for t in (.75, 1, 1.1, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2)])
pr("回看天數", [(t, pfs(0, k=t), pfs(1, k=t)) for t in (1, 2, 3, 4, 5, 7, 10)])
pr("波動天數", [(t, pfs(0, vn=t), pfs(1, vn=t)) for t in (10, 15, 20, 30, 60)])
pr("趨勢線", [(t, pfs(0, tl=t), pfs(1, tl=t)) for t in (50, 100, 150, 200, 250, 300)])
pr("出場均線", [(t, pfs(0, ex=t), pfs(1, ex=t)) for t in (2, 3, 4, 5, 6, 8, 10)])
G = np.array([(pf(pfs(0, k=k, th=t, tl=l, ex=e)), pf(pfs(1, k=k, th=t, tl=l, ex=e))) for k in (2, 3, 4, 5) for t in (1, 1.25, 1.5) for l in (100, 150, 200, 250) for e in (3, 4, 5, 6, 8)])
print("鄰近網格 %d 格:1994–2010 中位 %.2f、2010–2026 中位 %.2f(四分位 %.2f~%.2f),2010 後 ≥2 的 %.0f%%,兩段都 ≥2 的 %.0f%%;R 在 2010 後排第 %.0f%% 分位" % (len(G), *np.median(G, 0), *np.quantile(G[:, 1], [.25, .75]), 100 * (G[:, 1] >= 2).mean(), 100 * (G >= 2).all(1).mean(), 100 * (G[:, 1] <= pf(pfs(1))).mean()))
d = pd.read_csv(OUT + "/g9d_wf_t.csv"); print("走查 2024 年後的樣本外交易:\n", d[d.day >= "2024-06-01"][["day", "out", "side", "net", "rule"]].round(3).to_string(index=False))
c = pd.read_csv(TMP + "/my_trades_C.csv", parse_dates=["day"]); y = c[c.day >= "2010-03-11"].groupby(c.day.dt.year).net.agg(n="size", 合計="sum", PF=pf).round(2); print("C 逐年 2010 後:\n", y.T.to_string()); print("PF<1 的年份", int((y.PF < 1).sum()), "/", len(y), ";2015 後虧錢年份", int((y[y.index >= 2015]["合計"] < 0).sum()), "/", int((y.index >= 2015).sum()))
