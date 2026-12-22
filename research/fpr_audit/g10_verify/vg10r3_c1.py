# -*- coding: utf-8 -*-
from vg10_core2 import *
import sys; sys.path.insert(0, ROOT); os.chdir(ROOT)
import soxl_lab5 as N, soxl_lab as L, soxl_lab3 as G


def want(tic, day, px, held):
    s = load(tic); s = s[s.index <= day]; v = VIX.reindex(s.index).ffill().values; I, pa, pb, A, B = signals(s, v); a, b = pa.mean(1), pb.mean(1); r = np.log(s.close).diff(); ac = r.rolling(756).corr(r.shift(1)).iloc[-1]; t = target(0 * a if ac >= .10 else a, b, I["sd20"])[-1]
    out = []
    for h in held:
        go = h is None or (t == 0 and h != 0) or t * h < 0 or abs(t - h) > .25 * max(abs(t), abs(h), 1e-12); w = t if go else h; st = None if w == 0 or (w > 0 and w <= .10) else px * (1 - .10 / w); out.append((h, go, w, st))
    return t, ac, out


bad = n = 0
for tic, day in (("SOXX", "2026-12-21"), ("SOXX", "2020-02-27"), ("SOXX", "2018-02-05"), ("SOXX", "2012-12-10"), ("^SOX", "1997-10-27"), ("^SOX", "1997-05-05")):
    d = pd.Timestamp(day); x = G.rd(tic); x = x[x.index <= d]; y = G.rd("SOXL"); y = y[y.index <= d] if tic == "SOXX" else x.assign(close=np.arange(len(x)) * .01 + 20.); px = float(y.close.iloc[-1]); t0 = want(tic, d, px, [None])[0]; H = [None, 0., t0, t0 * .76, t0 * .74, t0 * 1.32, t0 * 1.35, -t0, .09, .5, -.3]; t, ac, W = want(tic, d, px, H)
    for h, go, w, st in W:
        lines, v = N.signal_text({"SOXX": x, "^VIX": G.rd("^VIX"), "SOXL": y}, (d + pd.Timedelta(hours=17)).tz_localize(L.NY), h); k = next(q for q in lines if q.startswith("單日虧損上限")); ok = v["move"] == go and abs(v["after"] - w) < 1e-9 and ((v["stop_price"] is None) == (st is None)) and (st is None or abs(v["stop_price"] - st) < 1e-6) and v["stop"] == (ac >= .10) and ((st is None and "不用掛" in k) or (st is not None and ("跌到" if w > 0 else "漲到") in k and "%.2f" % st in k)) and (h is None or any(("調整到" if go else "不用動") in q for q in lines)); n += 1; bad += not ok
        if not ok: print("**不同**", tic, day, h, v["move"], go, v["after"], w, v["stop_price"], st, k)
    print(tic, day, "目標 %+.3f 自相關 %.3f 停用 %s:%d 種 held 都對" % (t, ac, ac >= .10, len(H)))
print("合計 %d 組,不同 %d" % (n, bad))
x, y, v = G.rd("SOXX"), G.rd("SOXL"), G.rd("^VIX"); print("\n".join(N.signal_text({"SOXX": x, "^VIX": v, "SOXL": y}, pd.Timestamp("2026-12-21 15:58", tz=L.NY), .45)[0]))
print("--held 打成百分比(12 而不是 0.12)會怎樣:", next(q for q in N.signal_text({"SOXX": x, "^VIX": v, "SOXL": y}, pd.Timestamp("2026-12-22 03:00", tz=L.NY), -3.)[0] if q.startswith("單日")))
