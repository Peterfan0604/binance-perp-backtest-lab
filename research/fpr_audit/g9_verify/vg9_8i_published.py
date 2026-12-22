# -*- coding: utf-8 -*-
from vg9_fast import *

w = real_seg(); B = book(w["seg"], FAM, last=True); g = lambda k, q: pf(B[k]["net"][B[k]["seg"] == q])
print("SMA200 順勢 + SMA5 出場(出場照公開寫法),只換超買超賣指標:PF 1994–2010(n)/2010–2026(n)")
for o in ("rsi5", "rsi10", "ibs10", "ibs20", "3d", "hl10", "hl20", "z3", "z5"):
    k = (o, "200", "sma5"); print("  %-6s %.2f(%d)/%.2f(%d)%s" % (o, g(k, 0), (B[k]["seg"] == 0).sum(), g(k, 1), (B[k]["seg"] == 1).sum(), "  ← C" if o == "rsi5" else "  ← R(掃描後挑)" if o == "z3" else ""))
v = [(o, g((o, "200", "sma5"), 1)) for o in ("rsi5", "rsi10", "ibs10", "ibs20", "3d", "hl10")]; print("  6 個公開指標 2010 後 PF 中位 %.2f" % np.median([x[1] for x in v]))
for q, d in enumerate((w["a"], w["b"])):
    c = d.c.to_numpy(); s = pd.Series(c); l7, h7, m = s.rolling(7).min().to_numpy(), s.rolling(7).max().to_numpy(), sma(c, 200); D, px, lo = w["seg"][q][0], w["seg"][q][1], w["seg"][q][3]
    for mh in (10, 10 ** 6):
        r = []
        for sd in (1, -1):
            E = (c > m) & (c <= l7) if sd > 0 else (c < m) & (c >= h7); X = c >= h7 if sd > 0 else c <= l7; I, J = leg(np.flatnonzero(E), np.flatnonzero(X).tolist(), mh, len(c), lo, True); r.append(sd * (px[J] / px[I] - 1) - (FUND * (D[J] - D[I]).astype(int) if sd > 0 else 0) - BASE)
        x = np.concatenate(r); print("  Double 7(%s,最長 %s 日):n %d PF %.2f(多 %.2f 空 %.2f)" % (("1994–2010", "2010–2026")[q], mh if mh < 1000 else "不限", len(x), pf(x), pf(r[0]), pf(r[1])))
