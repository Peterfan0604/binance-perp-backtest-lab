# -*- coding: utf-8 -*-
import time
from vg9_fast import *

w = real_seg(); vix = yf("^VIX").c; DAYS = [w["seg"][0][0], w["seg"][1][0]]; PX = [w["seg"][0][1], w["seg"][1][1]]; LO = [0, w["lo"]]


def table(d, vx):
    c, h, l = d.c.to_numpy(), d.h.to_numpy(), d.l.to_numpy(); f = feats_f(c, h, l); lr = np.concatenate([[np.nan], np.diff(np.log(c))]); rv = pd.Series(lr).rolling(20).std().to_numpy(); med = pd.Series(rv).rolling(252, min_periods=120).median().to_numpy()
    m60 = np.concatenate([np.full(60, np.nan), c[60:] / c[:-60] - 1]); dd = c / pd.Series(c).rolling(252, min_periods=60).max().to_numpy() - 1
    with np.errstate(invalid="ignore"):
        sig = {"rsi<5": f["r2"] < 5, "rsi<10": f["r2"] < 10, "rsi>90": f["r2"] > 90, "rsi>95": f["r2"] > 95, "ibs<.1": f["ibs"] < .1, "ibs<.2": f["ibs"] < .2, "ibs>.8": f["ibs"] > .8, "ibs>.9": f["ibs"] > .9,
               "z3<": f["z3"] < -1.25, "z3>": f["z3"] > 1.25, "z5<": f["z5"] < -1.5, "z5>": f["z5"] > 1.5, "3dn": f["run"] <= -3, "3up": f["run"] >= 3, "ll10": c <= f["ll10"], "hh10": c >= f["hh10"], "ll20": c <= f["ll20"], "hh20": c >= f["hh20"], "any": np.isfinite(c)}
        reg = {"all": np.isfinite(c), "c>200": c > f["s200"], "c<200": c < f["s200"], "c>50": c > f["s50"], "c<50": c < f["s50"], "50>200": f["s50"] > f["s200"], "50<200": f["s50"] < f["s200"], "rv低": rv < med, "rv高": rv > med,
               "vix>20": vx > 20, "vix<20": vx <= 20, "vix>28": vx > 28, "m60>0": m60 > 0, "m60<0": m60 < 0, "dd>-10": dd > -.1, "dd<-20": dd < -.2, "c>200&<50": (c > f["s200"]) & (c < f["s50"]), "c<200&>50": (c < f["s200"]) & (c > f["s50"])}
        up = np.flatnonzero(f["r1"] > 0).tolist(); dn = np.flatnonzero(f["r1"] < 0).tolist()
        ex = {"sma5": (np.flatnonzero(c > f["s5"]).tolist(), np.flatnonzero(c < f["s5"]).tolist(), 10), "rsi50": (np.flatnonzero(f["r2"] > 50).tolist(), np.flatnonzero(f["r2"] < 50).tolist(), 10), "rsi70": (np.flatnonzero(f["r2"] > 70).tolist(), np.flatnonzero(f["r2"] < 30).tolist(), 10),
              "flip": (up, dn, 10), "h1": ([], [], 1), "h2": ([], [], 2), "h3": ([], [], 3), "h5": ([], [], 5), "h10": ([], [], 10)}
    warm = np.isfinite(f["s200"]); return sig, reg, ex, warm


T = [table(w["a"], vix.reindex(w["a"].index).ffill().to_numpy()), table(w["b"], vix.reindex(w["b"].index).ffill().to_numpy())]
t0 = time.time(); keys, B = [], {}
for s in T[0][0]:
    for r in T[0][1]:
        E = [np.flatnonzero(T[q][0][s] & T[q][1][r] & T[q][3]) for q in (0, 1)]
        if len(E[0]) + len(E[1]) < 60: continue
        for sd in (1, -1):
            for x in T[0][2]:
                A = []
                for q in (0, 1):
                    X = T[q][2][x]; I, J = leg(E[q], X[0 if sd > 0 else 1], X[2], len(DAYS[q]), LO[q], False)
                    if len(I): d = (DAYS[q][J] - DAYS[q][I]).astype(int); A.append((DAYS[q][I], DAYS[q][J], sd * (PX[q][J] / PX[q][I] - 1) - (FUND * d if sd > 0 else 0) - BASE))
                if not A: continue
                k = (s, r, "多" if sd > 0 else "空", x); z = [np.concatenate([a[g] for a in A]) for g in range(3)]
                if len(z[2]) < 40: continue
                keys.append(k); B[k] = dict(day=z[0], out=z[1], side=np.full(len(z[0]), sd), net=z[2], seg=(z[0] >= np.datetime64("2010-03-11")).astype(int))
print("寬家族 %d 條,秒 %.0f" % (len(keys), time.time() - t0))
S0 = np.datetime64("2010-03-11")
for nm, kw in (("t 最高", {}), ("t 最高、≥50 筆", dict(minn=50)), ("PF 最高", dict(score="pf")), ("前後半都好", dict(score="half")), ("t 最高、每兩年", dict(step=2)), ("t 最高、起始 2008", dict(y0=2008))):
    t0 = time.time(); o, p = walkf(B, keys, topk=(1, 5, 20, 50), **kw); r = []
    for k in (1, 5, 20, 50):
        d, s, v = o[k]; g = pd.Series(v, index=d).groupby(level=0).mean(); g2 = g[g.index >= pd.Timestamp("2010-03-11")]; r.append("前%d條 n%d PF %.2f 按日 %.2f t %.1f(2010後 PF %.2f 按日 %.2f t %.1f)" % (k, len(v), pf(v), pf(g), tstat(g), pf(v[d >= S0]), pf(g2), tstat(g2)))
    print("%-16s" % nm, " | ".join(r)); 
    if nm == "t 最高": print("   逐年第一名:", {y: "/".join(k) for y, k in p.items()})
q = []
for k in keys:
    b = B[k]; a, z = b["net"][b["seg"] == 0], b["net"][b["seg"] == 1]
    if len(a) >= 30 and len(z) >= 30: q.append((k, pf(a), pf(z), ts(b["net"])))
g = [x for x in q if x[1] >= 2 and x[2] >= 2]; print("兩段各 ≥30 筆的 %d 條裡,兩段 PF 都 ≥2 的 %d 條;t 最高前 8:" % (len(q), len(g)), [("/".join(x[0]), round(x[1], 2), round(x[2], 2), round(x[3], 1)) for x in sorted(q, key=lambda z: -z[3])[:8]])
