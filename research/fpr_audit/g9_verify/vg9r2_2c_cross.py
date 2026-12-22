# -*- coding: utf-8 -*-
import itertools, time
from vg9_fast import *

w = real_seg(); vix = yf("^VIX").c; H20, INF = 20, 10 ** 6


def tab(d):
    c, h, l = d.c.to_numpy(), d.h.to_numpy(), d.l.to_numpy(); f = feats_f(c, h, l); s = pd.Series(c); lr = np.concatenate([[np.nan], np.diff(np.log(c))]); rv = pd.Series(lr).rolling(20).std().to_numpy() * np.sqrt(252); v = vix.reindex(d.index).ffill(); vr = (v / v.rolling(60).mean()).to_numpy(); v = v.to_numpy(); s20, s50 = sma(c, 20), f["s50"]; dd = c / s.rolling(252, min_periods=60).max().to_numpy() - 1
    neg, posi = lr < 0, lr > 0; sh = lambda a, k: np.concatenate([np.zeros(k, bool), a[:-k]])
    with np.errstate(invalid="ignore"):
        S = {"rsi2<5": f["r2"] < 5, "rsi2<10": f["r2"] < 10, "rsi2<20": f["r2"] < 20, "ibs<.1": f["ibs"] < .1, "ibs<.2": f["ibs"] < .2, "z3<-1.25": f["z3"] < -1.25, "z5<-1.5": f["z5"] < -1.5, "dn3": neg & sh(neg, 1) & sh(neg, 2), "ll10": c <= f["ll10"], "ll20": c <= f["ll20"],
             "rsi2>95": f["r2"] > 95, "rsi2>90": f["r2"] > 90, "rsi2>80": f["r2"] > 80, "ibs>.9": f["ibs"] > .9, "ibs>.8": f["ibs"] > .8, "z3>1.25": f["z3"] > 1.25, "z5>1.5": f["z5"] > 1.5, "up3": posi & sh(posi, 1) & sh(posi, 2), "hh10": c >= f["hh10"], "hh20": c >= f["hh20"], "any": c > 0}
        U, V = c > f["s200"], c < f["s200"]
        G = {"all": c > 0, "vix<15": v < 15, "vix<20": v < 20, "vix>20": v > 20, "vix>25": v > 25, "vix>30": v > 30, "up200": U, "dn200": V, "up50": c > s50, "dn50": c < s50, "dd<-30": dd < -.3, "rv<.35": rv < .35, "rv>.5": rv > .5, "vr>1.2": vr > 1.2, "vr<.9": vr < .9, "up200&vix>20": U & (v > 20), "dn200&vix>20": V & (v > 20), "dn200&vix>25": V & (v > 25), "dn200&up20": V & (c > s20), "up200&dn50": U & (c < s50), "up200&rv<.35": U & (rv < .35), "dn200&rv>.5": V & (rv > .5)}
        F = lambda a: np.flatnonzero(a).tolist()
        X = {1: {"rsi>50": (F(f["r2"] > 50), 10), "rsi>70": (F(f["r2"] > 70), 10), ">sma5": (F(c > f["s5"]), 10), "up": (F(lr > 0), 10), "h1": ([], 1), "h3": ([], 3), "h5": ([], 5), "h10": ([], 10), "h20": ([], 20), "<sma50": (F(c < s50), INF), "<sma200": (F(V), INF)},
             -1: {"rsi<50": (F(f["r2"] < 50), 10), "rsi<30": (F(f["r2"] < 30), 10), "<sma5": (F(c < f["s5"]), 10), "dn": (F(lr < 0), 10), "h1": ([], 1), "h3": ([], 3), "h5": ([], 5), "h10": ([], 10), "h20": ([], 20), ">sma20": (F(c > s20), INF), ">sma50": (F(c > s50), INF)}}
    return S, G, X


t0 = time.time(); T = [tab(w["a"]), tab(w["b"])]; rows = []; TR = {}
for s, g in itertools.product(T[0][0], T[0][1]):
    E = [np.flatnonzero(T[q][0][s] & T[q][1][g]) for q in (0, 1)]
    for sd in (1, -1):
        for x in T[0][2][sd]:
            r = []; dy = []
            for q in (0, 1):
                D, px, _, lo = w["seg"][q]; e, mh = T[q][2][sd][x]; I, J = leg(E[q], e, mh, len(D), lo, True)
                r.append(sd * (px[J] / px[I] - 1) - (FUND * (D[J] - D[I]).astype(int) if sd > 0 else 0) - BASE if len(I) else np.array([])); dy.append(D[I] if len(I) else np.array([], "datetime64[D]"))
            if len(r[0]) >= 30 and len(r[1]) >= 30:
                rows.append((s, g, sd, x, len(r[0]), pf(r[0]), ts(r[0]), len(r[1]), pf(r[1]), ts(r[1]))); TR[len(rows) - 1] = (np.concatenate(dy), np.concatenate(r))
d = pd.DataFrame(rows, columns="sig reg side exit n_old pf_old t_old n_new pf_new t_new".split()); print("規則數", len(d), "兩段都 PF≥2:", int(((d.pf_old >= 2) & (d.pf_new >= 2)).sum()), "秒 %.0f" % (time.time() - t0))
short = ~d.exit.isin(["<sma50", "<sma200", ">sma50", ">sma20", "h20"]); print("其中持有 10 日內的:", int(short.sum()))
L = ["rsi2<5", "rsi2<10", "rsi2<20", "ibs<.1", "ibs<.2", "z3<-1.25", "z5<-1.5", "dn3", "ll10", "ll20"]; Hh = ["rsi2>95", "rsi2>90", "rsi2>80", "ibs>.9", "ibs>.8", "z3>1.25", "z5>1.5", "up3", "hh10", "hh20"]
pull = ((d.side > 0) & d.reg.str.contains("up200") & d.sig.isin(L)) | ((d.side < 0) & d.reg.str.contains("dn200") & d.sig.isin(Hh))
for a, b in (("old", "new"), ("new", "old")):
    for nm, m in (("全部", short), ("順勢拉回", short & pull)):
        for k in (20, 50, 100):
            q = d[m].sort_values("t_" + a, ascending=False).head(k); print("  用 %s 挑(%s)前 %3d:當時中位 %.2f → 另一段中位 %.2f(四分位 %.2f~%.2f)≥2 %.0f%% >1 %.0f%%" % ({"old": "94–10", "new": "10–26"}[a], nm, k, q["pf_" + a].median(), q["pf_" + b].median(), q["pf_" + b].quantile(.25), q["pf_" + b].quantile(.75), 100 * (q["pf_" + b] >= 2).mean(), 100 * (q["pf_" + b] > 1).mean()))
    for nm, m in (("全部", short), ("順勢拉回", short & pull)):
        q = d[m & d["pf_" + a].between(2, 3.2) & (d["t_" + a] >= 3.2)]; print("  長得像 R(PF 2~3.2、t≥3.2)於 %s(%s):%d 條 → 另一段中位 %.2f ≥2 %.0f%%" % ({"old": "94–10", "new": "10–26"}[a], nm, len(q), q["pf_" + b].median(), 100 * (q["pf_" + b] >= 2).mean()))
d.to_pickle(TMP + "/r2_cross.pkl")
print("三折(每折約 10.6 年):用兩折挑『兩折 PF 都 ≥2、各 ≥20 筆』,看剩下那折")
ED = [np.datetime64(x) for x in ("1995-01-01", "2005-09-01", "2016-04-01", "2027-01-01")]; allm = []
for h in range(3):
    o = [k for k in range(3) if k != h]; Z = []
    for i, (dy, v) in TR.items():
        if not short[i]: continue
        p = [v[(dy >= ED[k]) & (dy < ED[k + 1])] for k in range(3)]
        if len(p[o[0]]) < 20 or len(p[o[1]]) < 20 or len(p[h]) < 15: continue
        a, b = pf(p[o[0]]), pf(p[o[1]])
        if a >= 2 and b >= 2: Z.append((ts(np.concatenate([p[o[0]], p[o[1]]])), pf(p[h]), i, bool(pull[i]), min(a, b)))
    Z.sort(reverse=True); z = np.array([(q[0], q[1], q[3]) for q in Z], float); nm = ("1995–2005", "2005–2016", "2016–2026")[h]; f = lambda x: "中位 %.2f(四分位 %.2f~%.2f)≥2 %.0f%% >1 %.0f%%" % (np.median(x), *np.quantile(x, [.25, .75]), 100 * (x >= 2).mean(), 100 * (x > 1).mean()) if len(x) else "無"
    print("  留 %s:符合 %d 條;全部 %s;t 前 20 條 %s;其中順勢拉回 %d 條 %s" % (nm, len(z), f(z[:, 1]), f(z[:20, 1]), int(z[:, 2].sum()), f(z[z[:, 2] > 0, 1]))); allm.append((np.median(z[:20, 1]), np.median(z[z[:, 2] > 0, 1]) if z[:, 2].any() else np.nan))
print("  三折平均:t 前 20 條 %.2f、順勢拉回 %.2f" % tuple(np.nanmean(np.array(allm), 0)))
