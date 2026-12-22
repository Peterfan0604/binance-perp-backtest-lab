# -*- coding: utf-8 -*-
from vg9_fast import *

CH = ["NVDA", "AMD", "INTC", "MU", "AMAT", "LRCX", "KLAC", "TXN", "ADI", "TSM", "ASML", "QCOM", "MCHP", "TER"]
irx = yf("^IRX"); S = {k: yf(k) for k in CH}
print({k: str(v.index[0].date()) for k, v in S.items()})


def ew(syms, a, b, col="c"):
    r = pd.DataFrame({k: S[k][col].pct_change() for k in syms}).sort_index(); r = r[(r.index >= a) & (r.index <= b)]
    r = r[r.notna().any(axis=1)]
    m = r.mean(axis=1); return (1 + m.fillna(0)).cumprod(), r


def rules(ix, c, px, a, b, h=None, l=None):
    seg = [(ix.to_numpy().astype("datetime64[D]"), px, prep(feats_f(c, h, l)), 0)]
    B = book(seg, [C, R]); o = {}
    for nm, k in (("C", C), ("R", R)):
        t = B[k]; m = (t["day"] >= np.datetime64(a)) & (t["day"] <= np.datetime64(b)); v, s = t["net"][m], t["side"][m]
        o[nm] = (len(v), pf(v), tstat(v), pf(v[s > 0]), int((s > 0).sum()), pf(v[s < 0]), int((s < 0).sum()), v.mean())
    return o


def fmt(o): return " | ".join("%s n%d PF %.2f t %.1f(多 %.2f n%d / 空 %.2f n%d)平均 %+.2f%%" % ((k,) + v[:7] + (v[7] * 100,)) for k, v in o.items())


nine = [k for k in CH if S[k].index[0] < pd.Timestamp("1986-01-01")]
print("1986 以前就有的:", len(nine), nine)
for nm, a, b in (("1980-01-02 ~ 1994-05-03", "1980-01-02", "1994-05-03"), ("1980-01-02 ~ 1994-12-31", "1980-01-02", "1994-12-31")):
    e, r = ew(nine, a, b); px = synth3(e.to_numpy(), e.index, irx)
    print("等權 9 檔", nm, "列", len(e), fmt(rules(e.index, e.to_numpy(), px, a, b)))
    rr = e.pct_change().dropna(); print("    日報酬自相關:", {"%d-%d" % (y0, y1): round(rr[(rr.index.year >= y0) & (rr.index.year <= y1)].autocorr(1), 3) for y0, y1 in ((1980, 1984), (1985, 1989), (1990, 1994))})
e, r = ew(nine, "1980-01-02", "1994-05-03", "adj"); print("  用 adjclose:", fmt(rules(e.index, e.to_numpy(), synth3(e.to_numpy(), e.index, irx), "1980-01-02", "1994-05-03")))
e, r = ew(nine, "1980-01-02", "1994-05-03"); print("  一倍、無融資:", fmt(rules(e.index, e.to_numpy(), e.to_numpy(), "1980-01-02", "1994-05-03")))
for a, b in (("1980-01-02", "1994-05-03"),):
    w = {}
    for k in nine:
        d = S[k][(S[k].index >= a) & (S[k].index <= b)]; w[k] = rules(d.index, d.c.to_numpy(), d.c.to_numpy(), a, b)["C"][:3]
    print("  個股一倍 C:", {k: "n%d %.2f" % (v[0], v[1]) for k, v in w.items()})
for t in ("^GSPC", "^NDX", "^RUT", "^DJI", "^FTSE", "^N225", "^HSI"):
    d = yf(t); d = d[(d.index >= "1962-01-01") & (d.index <= "2026-12-21")]; px = synth3(d.c.to_numpy(), d.index, irx); o = []
    for a, b in (("1980-01-02", "1994-05-03"), ("1994-05-04", "2010-03-10"), ("2010-03-11", "2026-12-21")):
        if d.index[0] < pd.Timestamp(b) - pd.Timedelta(days=900): o.append("%s %s" % (a[:4], "n%d PF %.2f t %.1f" % rules(d.index, d.c.to_numpy(), px, a, b)["C"][:3]))
    print("  %-6s 三倍 C:" % t, " ; ".join(o))
for a, b in (("1994-05-04", "2010-03-10"), ("2010-03-11", "2026-12-21")):
    e, r = ew([k for k in CH], "1980-01-02", "2026-12-21"); print("  全部等權(當時已上市)", a[:4], fmt(rules(e.index, e.to_numpy(), synth3(e.to_numpy(), e.index, irx), a, b)))
    e, r = ew(nine, "1980-01-02", "2026-12-21"); print("  同 9 檔等權          ", a[:4], fmt(rules(e.index, e.to_numpy(), synth3(e.to_numpy(), e.index, irx), a, b)))
sox = yf("^SOX").c.pct_change().dropna(); soxx = yf("SOXX").c.pct_change().dropna()
print("SOX 自相關:", {"%d-%d" % (a, b): round(sox[(sox.index.year >= a) & (sox.index.year <= b)].autocorr(1), 3) for a, b in ((1994, 1999), (2000, 2004), (2005, 2009), (2010, 2014), (2015, 2019), (2020, 2022), (2023, 2026), (1995, 2004), (2020, 2026))})
