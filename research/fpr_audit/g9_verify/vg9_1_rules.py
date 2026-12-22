# -*- coding: utf-8 -*-
import sys
import numpy as np, pandas as pd
from vg9_core import *

sox, soxx, soxl, irx = yf("^SOX"), yf("SOXX"), yf("SOXL"), yf("^IRX")
print("SOX", sox.index[0].date(), sox.index[-1].date(), len(sox), "| SOXX", soxx.index[0].date(), len(soxx), "| SOXL", soxl.index[0].date(), len(soxl))


def ind(c, ddof=1):
    lr = np.concatenate([[np.nan], np.diff(np.log(c))])
    z = np.full(len(c), np.nan)
    z[3:] = np.log(c[3:] / c[:-3])
    z = z / (rstd(lr, 20, ddof) * np.sqrt(3))
    return dict(c=c, s200=sma(c, 200), s5=sma(c, 5), r2=rsi(c, 2), z3=z)


def rule(k, f):
    c, up, dn = f["c"], f["c"] > f["s200"], f["c"] < f["s200"]
    if k == "C":
        L, S = up & (f["r2"] < 5), dn & (f["r2"] > 95)
    else:
        L, S = up & (f["z3"] < -1.25), dn & (f["z3"] > 1.25)
    return L, S, c > f["s5"], c < f["s5"]


def segs(k, mh=10, ddof=1, keep_open=False):
    a = sox[sox.index < SPLIT]
    p = synth3(a["c"].to_numpy(), a.index, irx)
    f = ind(a["c"].to_numpy(), ddof)
    t1 = trades(a.index, *rule(k, f), p, mh, keep_open=keep_open)
    b = soxx[soxx.index <= soxl.index[-1]]
    q = soxl["c"].reindex(b.index).to_numpy()
    f = ind(b["c"].to_numpy(), ddof)
    lo = int(np.searchsorted(b.index, SPLIT))
    t2 = trades(b.index, *rule(k, f), q, mh, lo=lo, keep_open=keep_open)
    return t1, t2


if __name__ == "__main__":
    for k in ("C", "R"):
        for mh in (10, None):
            for ddof in ((1,) if k == "C" else (1, 0)):
                t1, t2 = segs(k, mh, ddof)
                for nm, t in (("1994-2010", t1), ("2010-2026", t2)):
                    l, s = t[t.side == 1], t[t.side == -1]
                    print(k, "maxhold", mh, "ddof", ddof, nm, "n", len(t), "PF %.3f 壓力 %.3f | 多 %d %.2f 空 %d %.2f | 平均 %.2f%% t %.2f 最差 %.1f%% 最長 %d" % (
                        pf(t.net), pf(t.net_s), len(l), pf(l.net), len(s), pf(s.net), t.net.mean() * 100, tstat(t.net), t.net.min() * 100, t.hold.max()))
    for k in ("C", "R"):
        d = pd.read_csv(OUT + "/g9d_trades_%s.csv" % k, parse_dates=["day", "out"])
        m = pd.concat(segs(k), ignore_index=True)
        j = d.merge(m, on=["day", "side"], how="outer", suffixes=("_d", "_m"), indicator=True)
        print(k, "產物", len(d), "我的", len(m), j["_merge"].value_counts().to_dict())
        b = j[j._merge == "both"]
        print("  出場日不同:", int((b.out_d != b.out_m).sum()), " 淨報酬差最大: %.2e" % (b.net_d - b.net_m).abs().max(), " gross 差最大 %.2e" % (b.gross_d - b.gross_m).abs().max())
        x = j[(j._merge != "both") | (j.out_d != j.out_m) | ((j.net_d - j.net_m).abs() > 1e-6)]
        if len(x):
            print(x[["day", "side", "out_d", "out_m", "net_d", "net_m", "_merge"]].head(20).to_string())
        m.to_csv(TMP + "/my_trades_%s.csv" % k, index=False)
