# -*- coding: utf-8 -*-
from vg9_fast import *

L = yf("SOXL"); D = lambda ix: ix.to_numpy().astype("datetime64[D]")
hdr = "%-26s" % "訊號來源"
for key, nm in ((C, "C"), (R, "R"), (("rsi5", "200", "rsi50"), "C 出場改 RSI50"), (("rsi10", "200", "sma5"), "RSI2 10/90")):
    print("==", nm, "2010-03-11 ~ 2026-12-21,損益 = SOXL 收盤")
    ref = None
    for s, col in (("SOXX", "c"), ("SOXX", "adj"), ("^SOX", "c"), ("SMH", "c"), ("SOXL", "c"), ("SOXL", "adj"), ("^NDX", "c"), ("QQQ", "c"), ("^GSPC", "c"), ("SPY", "c")):
        d = yf(s); d = d[(d.index <= L.index[-1]) & (d.index >= "1990-01-01")]; px = L.c.reindex(d.index).to_numpy(); lo = int(np.searchsorted(d.index, SPLIT))
        ok = np.isfinite(px[lo:]).all()
        B = book([(D(d.index), px, prep(feats_f(d[col].to_numpy())), lo)], [key])[key]; v, sd = B["net"], B["side"]; m = np.isfinite(v)
        days = set(zip(B["day"].tolist(), sd.tolist()))
        if ref is None: ref = days
        print("  %-6s %-4s n %3d PF %.2f 壓力 %.2f t %.1f | 多 %.2f(%d) 空 %.2f(%d) | 進場日和 SOXX 版重疊 %d%%%s" % (s, col, m.sum(), pf(v[m]), pf(v[m] - .0016), tstat(v[m]), pf(v[m & (sd > 0)]), (m & (sd > 0)).sum(), pf(v[m & (sd < 0)]), (m & (sd < 0)).sum(), 100 * len(days & ref) / len(ref), "" if ok else "(有缺價)"))
irx = yf("^IRX"); X = yf("^SOX"); print("== 2001-07 ~ 2010-03,損益 = 三倍合成(用各自指數)")
for s in ("^SOX", "SOXX", "SMH"):
    d = yf(s); d = d[(d.index < SPLIT)]; px = synth3(d.c.to_numpy(), d.index, irx); lo = max(int(np.searchsorted(d.index, pd.Timestamp("2002-06-01"))), 0)
    for key, nm in ((C, "C"), (R, "R")):
        B = book([(D(d.index), px, prep(feats_f(d.c.to_numpy())), lo)], [key])[key]; print("  %-5s %s n %d PF %.2f" % (s, nm, len(B["net"]), pf(B["net"])))
