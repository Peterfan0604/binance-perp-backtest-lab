# -*- coding: utf-8 -*-
import sys
import numpy as np, pandas as pd
from vg9_core import *

OSC = ["rsi5", "rsi10", "ibs10", "ibs20", "z3", "z5", "3d", "hl10", "hl20"]
TREND = ["200", "200&50"]
EXIT = ["sma5", "rsi50", "rsi70", "flip", "h1", "h3", "h5", "h10"]
FAM = [(o, t, x) for o in OSC for t in TREND for x in EXIT]
PURE = [k for k in FAM if k[0] in ("rsi5", "rsi10", "ibs10", "ibs20", "3d", "hl10") and k[1] == "200"]


def feats(d, hl_from="c"):
    c, h, l = d["c"].to_numpy(), d["h"].to_numpy(), d["l"].to_numpy()
    lr = np.concatenate([[np.nan], np.diff(np.log(c))])
    sd = rstd(lr, 20)
    f = {"c": c, "s200": sma(c, 200), "s50": sma(c, 50), "s5": sma(c, 5), "r2": rsi(c, 2), "r1": np.concatenate([[np.nan], c[1:] / c[:-1] - 1])}
    for k in (3, 5):
        z = np.full(len(c), np.nan); z[k:] = np.log(c[k:] / c[:-k]); f["z%d" % k] = z / (sd * np.sqrt(k))
    with np.errstate(all="ignore"):
        f["ibs"] = np.where(h > l, (c - l) / (h - l), np.nan)
    run = np.zeros(len(c))
    for i in range(1, len(c)):
        s = np.sign(c[i] - c[i - 1])
        run[i] = 0 if s == 0 else (run[i - 1] + s if np.sign(run[i - 1]) == s else s)
    f["run"] = run
    s = pd.Series(c)
    lo_src, hi_src = (s, s) if hl_from == "c" else (pd.Series(l), pd.Series(h))
    for k in (10, 20):
        f["ll%d" % k], f["hh%d" % k] = lo_src.rolling(k).min().to_numpy(), hi_src.rolling(k).max().to_numpy()
    return f


def sigs(f, key):
    o, t, x = key
    with np.errstate(invalid="ignore"):
        L, S = {"rsi5": (f["r2"] < 5, f["r2"] > 95), "rsi10": (f["r2"] < 10, f["r2"] > 90), "ibs10": (f["ibs"] < .1, f["ibs"] > .9),
                "ibs20": (f["ibs"] < .2, f["ibs"] > .8), "z3": (f["z3"] < -1.25, f["z3"] > 1.25), "z5": (f["z5"] < -1.5, f["z5"] > 1.5),
                "3d": (f["run"] <= -3, f["run"] >= 3), "hl10": (f["c"] <= f["ll10"], f["c"] >= f["hh10"]), "hl20": (f["c"] <= f["ll20"], f["c"] >= f["hh20"])}[o]
        up, dn = f["c"] > f["s200"], f["c"] < f["s200"]
        if t == "200&50":
            up, dn = up & (f["c"] < f["s50"]), dn & (f["c"] > f["s50"])
        no = np.zeros(len(f["c"]), bool)
        XL, XS, mh = {"sma5": (f["c"] > f["s5"], f["c"] < f["s5"], 10), "rsi50": (f["r2"] > 50, f["r2"] < 50, 10), "rsi70": (f["r2"] > 70, f["r2"] < 30, 10),
                      "flip": (f["r1"] > 0, f["r1"] < 0, 10), "h1": (no, no, 1), "h3": (no, no, 3), "h5": (no, no, 5), "h10": (no, no, 10)}[x]
    return L & up, S & dn, XL, XS, mh


def world():
    sox, soxx, soxl, irx = yf("^SOX"), yf("SOXX"), yf("SOXL"), yf("^IRX")
    a = sox[sox.index < SPLIT]
    b = soxx[soxx.index <= soxl.index[-1]]
    return [(a.index, feats(a), synth3(a["c"].to_numpy(), a.index, irx), 0),
            (b.index, feats(b), soxl["c"].reindex(b.index).to_numpy(), int(np.searchsorted(b.index, SPLIT)))]


def fam_trades(w, keys=FAM, keep_open=False):
    out = {}
    for k in keys:
        ts = []
        for q, (ix, f, px, lo) in enumerate(w):
            L, S, XL, XS, mh = sigs(f, k)
            ts.append(trades(ix, L, S, XL, XS, px, mh, lo=lo, keep_open=keep_open and q == len(w) - 1))
        t = pd.concat(ts, ignore_index=True)
        t["rule"] = "/".join(k)
        out[k] = t
    return out


def walk(ft, keys, y0=2003, y1=2026, minn=30, topk=1, gap_days=0, step=1, score="t", hist_years=None):
    ex = {k: (ft[k]["day"].to_numpy(), ft[k]["out"].to_numpy(), ft[k]["net"].to_numpy()) for k in keys}
    pick, oos = {}, []
    for y in range(y0, y1 + 1, step):
        cut = np.datetime64("%d-01-01" % y) - np.timedelta64(gap_days, "D")
        beg = np.datetime64("1900-01-01") if hist_years is None else np.datetime64("%d-01-01" % (y - hist_years))
        sc = []
        for k in keys:
            d, o, n = ex[k]
            h = n[(o < cut) & (d >= beg)]
            if len(h) < minn:
                continue
            if score == "t":
                v = tstat(h)
            elif score == "pf":
                v = pf(h)
            elif score == "half":
                m = len(h) // 2; v = min(pf(h[:m]), pf(h[m:]))
            sc.append((v, k))
        if not sc:
            continue
        sc.sort(key=lambda z: -z[0])
        pick[y] = [k for _, k in sc[:topk]]
        for k in pick[y]:
            t = ft[k]
            oos.append(t[(t.day >= "%d-01-01" % y) & (t.day < "%d-01-01" % (y + step))])
    o = pd.concat(oos, ignore_index=True) if oos else pd.DataFrame(columns=["net", "net_s", "day", "side"])
    return o, pick


def show(nm, o):
    b = boot_pf(o.net) if len(o) < 3000 else None
    dm = o.groupby("day").net.mean()
    print("%-34s n %5d PF %.3f %s 壓力 %.3f | t %.2f | 按進場日平均 PF %.2f t %.2f" % (nm, len(o), pf(o.net), "" if b is None else "[%.2f, %.2f]" % tuple(np.quantile(b, [.025, .975])), pf(o.net_s), tstat(o.net), pf(dm), tstat(dm)))


if __name__ == "__main__":
    import time
    t0 = time.time()
    w = world()
    ft = fam_trades(w)
    print("家族", len(FAM), "PURE", len(PURE), "秒", round(time.time() - t0, 1))
    pd.to_pickle(ft, TMP + "/ft.pkl")
    o, p = walk(ft, FAM)
    show("t 最高 1 條", o)
    print({y: "/".join(v[0]) for y, v in p.items()})
    o5, _ = walk(ft, FAM, topk=5); show("t 最高 5 條", o5)
    oh, ph = walk(ft, FAM, score="half"); show("前後半都好 1 條(min PF)", oh)
    oa, _ = walk(ft, FAM, topk=999); show("全部 144 條(有筆數限制)", oa)
    al = pd.concat([t[(t.day >= "2003-01-01")] for t in ft.values()]); show("全部 144 條(無限制)", al)
    op, pp = walk(ft, PURE); show("文獻常見 48 條 t 最高 1", op)
    print({y: "/".join(v[0]) for y, v in pp.items()})
    d = pd.read_csv(OUT + "/g9d_wf_t.csv", parse_dates=["day", "out"])
    j = d.merge(o, on=["day", "side"], how="outer", suffixes=("_d", "_m"), indicator=True)
    print("wf_t 產物", len(d), "我的", len(o), j["_merge"].value_counts().to_dict())
    b = j[j._merge == "both"]
    print("  規則不同", int((b.rule_d != b.rule_m).sum()), "出場不同", int((b.out_d != b.out_m).sum()), "淨差最大 %.1e" % (b.net_d - b.net_m).abs().max())
    x = j[j._merge != "both"]
    if len(x): print(x[["day", "side", "rule_d", "rule_m", "net_d", "net_m", "_merge"]].head(20).to_string())
    for nm, q in (("多 2003-10", (o.side == 1) & (o.day < "2010-03-11")), ("多 2010-26", (o.side == 1) & (o.day >= "2010-03-11")), ("空 2003-10", (o.side == -1) & (o.day < "2010-03-11")), ("空 2010-26", (o.side == -1) & (o.day >= "2010-03-11"))):
        print(nm, int(q.sum()), "%.2f" % pf(o.net[q]))
    s = np.sort(o.net)[::-1]
    print("去掉最好 k 筆 PF:", {k: round(pf(s[k:]), 2) for k in (1, 2, 3, 5, 6, 10)})
    o.to_csv(TMP + "/my_wf_t.csv", index=False)
