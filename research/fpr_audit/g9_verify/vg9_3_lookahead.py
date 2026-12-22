# -*- coding: utf-8 -*-
import os, sys
from vg9_fast import *

sys.path.insert(0, ROOT); os.chdir(ROOT)
import soxl_lab3 as G3, soxl_lab4 as G4

CUTS = [pd.Timestamp(x) for x in ("1997-06-30", "1999-12-31", "2001-09-17", "2004-03-15", "2007-12-31", "2009-03-09", "2010-03-10", "2011-08-08", "2013-01-02", "2015-12-31", "2018-12-24", "2020-03-23", "2021-06-30", "2022-10-14", "2024-08-05", "2025-04-08", "2026-10-15")]
full = real_seg(); Bf = book(full["seg"], FAM); of, pickf = walkf(Bf, FAM)
D = lambda ix: ix.to_numpy().astype("datetime64[D]")


def cut_seg(c):
    a, b = full["a"][full["a"].index <= c], full["b"][full["b"].index <= c]
    s = [(D(a.index), synth3(a["c"].to_numpy(), a.index, full["irx"][full["irx"].index <= c]), prep(feats_f(a.c, a.h.to_numpy(), a.l.to_numpy())), 0)]
    if c >= SPLIT:
        s.append((D(b.index), full["soxl"].reindex(b.index).to_numpy(), prep(feats_f(b.c, b.h.to_numpy(), b.l.to_numpy())), full["lo"]))
    return s


bad = chkd = badp = np_ = bads = 0
for c in CUTS:
    s = cut_seg(c); B = book(s, FAM); cd = np.datetime64(c.date())
    for k in FAM:
        x, y = Bf[k], B[k]; m = x["out"] <= cd
        X = list(zip(x["day"][m], x["out"][m], x["side"][m], np.round(x["net"][m], 12))); Y = list(zip(y["day"], y["out"], y["side"], np.round(y["net"], 12)))
        chkd += len(X); bad += X != Y
        for q in range(len(s)):
            for w in (0, 1):
                e0 = full["seg"][q][2][0][k[:2]][w]; e1 = s[q][2][0][k[:2]][w]
                bads += not np.array_equal(e0[e0 < len(s[q][0])], e1)
    if c.year >= 2003:
        _, p = walkf(B, FAM, y1=c.year); np_ += len(p); badp += sum(pickf[y] != p[y] for y in p)
print("A 我的引擎:截斷 %d 個日期 × 144 條:比對 %d 筆交易,不一致的(規則×日期)%d;進場訊號不一致 %d;逐年挑選比對 %d 次、不一致 %d" % (len(CUTS), chkd, bad, bads, np_, badp))

fr = G4.frames(); Bk = {k: G4.book(fr, k) for k in G4.FAMILY}; day = np.concatenate([f.index.to_numpy() for f in fr]).astype("datetime64[D]"); o0, p0 = G4.walk(Bk, day); p0 = dict(p0)
bad = chkd = badp = np_ = 0
for c in CUTS[::2] + [CUTS[7], CUTS[13]]:
    e = str(c.date())
    f2 = [G4.build("^SOX", None, G3.SEALED[0], min(e, G3.SEALED[1]))] + ([G4.build("SOXX", "SOXL", G3.SEEN[0], e)] if e >= G3.SEEN[0] else [])
    n0 = len(fr[0]); B2 = {k: G4.book(f2, k) for k in G4.FAMILY}; last = pd.Timestamp(f2[-1].index[-1])
    for k in G4.FAMILY:
        x, y = Bk[k], B2[k]; x = x[x.out < last]; y = y[y.out < last]
        chkd += len(x); bad += not (x[["day", "out", "side"]].reset_index(drop=True).equals(y[["day", "out", "side"]].reset_index(drop=True)) and np.allclose(x.net, y.net, atol=1e-12))
    if c.year >= 2003:
        d2 = np.concatenate([f.index.to_numpy() for f in f2]).astype("datetime64[D]"); o, p = G4.walk(B2, d2); np_ += len(p); badp += sum(p0[a] != b for a, b in p)
print("B 被驗程式:比對 %d 筆交易,不一致的(規則×日期)%d;逐年挑選比對 %d 次、不一致 %d" % (chkd, bad, np_, badp))

worst = 10 ** 9; viol = 0
for y in range(2003, 2027):
    lim = np.searchsorted(day, np.datetime64("%d-01-01" % y)) - 15
    for k in G4.FAMILY:
        b = Bk[k]; h = b[b.i < lim]
        gap = (pd.Timestamp("%d-01-01" % y) - h.out.max()).days; worst = min(worst, gap); viol += (h.out >= pd.Timestamp("%d-01-01" % y)).sum()
print("C 年初挑選:用到尚未出場交易的次數 %d;列入的最後一筆出場日距年初最近 %d 天" % (viol, worst))
f0, f1 = fr
print("暖身:^SOX 第一個 SMA200 有值列 %d(%s),之前訊號數 %d;SOXX 段在 2010-03-11 時 SMA200 有值 %s、252 日高點用到的列數 ≥252: %s" % (np.flatnonzero(f0.sma200.notna())[0], f0.index[np.flatnonzero(f0.sma200.notna())[0]].date(),
      sum(int(e.iloc[:199].sum()) for k in G4.FAMILY for _, e, _, _ in G4.legs(f0, k)), bool(np.isfinite(f1.sma200.iloc[0])), int((yf("SOXX").index < SPLIT).sum()) >= 252))
def rsi_sma(c, n=2):
    d = np.diff(c); u, w = np.maximum(d, 0), np.maximum(-d, 0); au, ad = u[:n].mean(), w[:n].mean(); out = np.full(len(c), np.nan)
    for i in range(n, len(c)):
        if i > n: au += (u[i - 1] - au) / n; ad += (w[i - 1] - ad) / n
        out[i] = 100 * au / (au + ad) if au + ad else 50
    return out
c = full["a"]["c"].to_numpy(); print("RSI 種子法不同,第 200 列以後最大差 %.1e" % np.nanmax(np.abs(rsi_sma(c)[200:] - rsi_f(c)[200:])))
