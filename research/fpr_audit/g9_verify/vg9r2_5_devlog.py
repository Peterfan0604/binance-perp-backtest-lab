# -*- coding: utf-8 -*-
from vg9_fast import *

w = real_seg(); vix = yf("^VIX").c; irx = yf("^IRX"); V = {}
for q, d in enumerate((w["a"], w["b"])):
    c = d.c.to_numpy(); f = feats_f(c, d.h.to_numpy(), d.l.to_numpy()); D, px, _, lo = w["seg"][q]; v = vix.reindex(d.index).ffill().to_numpy(); dd = c / d.c.rolling(252, min_periods=60).max().to_numpy() - 1
    with np.errstate(invalid="ignore"):
        for nm, m in (("P1", np.ones(len(c), bool)), ("20%內", dd > -.2), ("20%外", dd <= -.2)):
            I, J = leg(np.flatnonzero((f["ibs"] < .2) & (v > 20) & m), np.flatnonzero(f["r2"] > 50).tolist(), 10, len(c), lo, True); V.setdefault(nm, []).append(px[J] / px[I] - 1 - FUND * (D[J] - D[I]).astype(int) - BASE)
for nm, v in V.items(): a = np.concatenate(v); print("%s 32 年 n%d PF %.2f t %.1f(1994–2010 %.2f / 2010–2026 %.2f)" % (nm, len(a), pf(a), tstat(a), pf(v[0]), pf(v[1])))
CH = ["AMD", "INTC", "MU", "AMAT", "LRCX", "KLAC", "TXN", "ADI", "TER"]; r = pd.DataFrame({k: yf(k).c.pct_change() for k in CH}).sort_index(); r = r[(r.index >= "1980-01-02") & (r.index <= "1994-05-03")]; e = (1 + r.mean(axis=1).fillna(0)).cumprod()
S = {"9 檔等權": e}; S.update({t: yf(t).c for t in ("^GSPC", "^NDX", "^RUT", "^FTSE", "^N225", "^HSI")})
print("1980-01 ~ 1994-05(合成三倍;C / R)與同期日報酬一階自相關:")
for t, s in S.items():
    s = s[(s.index >= "1979-01-01") & (s.index <= "1994-05-03")]
    if len(s) < 700: continue
    px = synth3(s.to_numpy(), s.index, irx); lo = int(np.searchsorted(s.index, pd.Timestamp("1980-01-02"))); B = book([(s.index.to_numpy().astype("datetime64[D]"), px, prep(feats_f(s.to_numpy())), lo)], [C, R]); q = s.pct_change().dropna(); q = q[(q.index >= "1980-01-02")]
    q2 = q[(q.index < "1987-10-01") | (q.index > "1987-12-31")]; print("  %-8s 自相關 %+.2f(去掉 87 年第 4 季 %+.2f)C %.2f(%d)R %.2f(%d)" % (t, q.autocorr(1), q2.autocorr(1), pf(B[C]["net"]), len(B[C]["net"]), pf(B[R]["net"]), len(B[R]["net"])))
P = []
for t in ("^SOX", "^GSPC", "^NDX", "^RUT", "^DJI", "^FTSE", "^N225", "^HSI", "^GDAXI", "^FCHI", "^TWII", "^KS11", "^AXJO", "^GSPTSE"):
    s = yf(t).c; s = s[(s.index >= "1970-01-01") & (s.index <= "2026-12-21")]; px = synth3(s.to_numpy(), s.index, irx); B = book([(s.index.to_numpy().astype("datetime64[D]"), px, prep(feats_f(s.to_numpy())), 0)], [C, R]); q = s.pct_change()
    for a in range(1980, 2025, 5):
        m = (q.index.year >= a) & (q.index.year < a + 5); y = B[C]["day"].astype("datetime64[Y]").astype(int) + 1970; z = B[C]["net"][(y >= a) & (y < a + 5)]; yr = B[R]["day"].astype("datetime64[Y]").astype(int) + 1970; zr = B[R]["net"][(yr >= a) & (yr < a + 5)]
        if m.sum() > 800 and len(z) >= 12: P.append((t, a, q[m].autocorr(1), z.mean() / z.std(), zr.mean() / zr.std()))
P = pd.DataFrame(P, columns="t a ac c r".split()); print("14 個指數 × 5 年一格共 %d 格:自相關 對 每筆比值 的秩相關 C %.2f、R %.2f;自相關 > +0.05 的格子 C 平均比值 %.2f、R %.2f(%d 格);< −0.05 的 C %.2f、R %.2f(%d 格)" % (len(P), P.ac.corr(P.c, "spearman"), P.ac.corr(P.r, "spearman"), P.c[P.ac > .05].mean(), P.r[P.ac > .05].mean(), (P.ac > .05).sum(), P.c[P.ac < -.05].mean(), P.r[P.ac < -.05].mean(), (P.ac < -.05).sum()))
