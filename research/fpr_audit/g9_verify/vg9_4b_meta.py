# -*- coding: utf-8 -*-
import sys
from concurrent.futures import ProcessPoolExecutor
import vg9_4_null as V
from vg9_fast import *

YRS = np.arange(2003, 2027); Y0 = np.array(["%d-01-01" % y for y in YRS], "datetime64[D]").astype(int)
EXN = ["sma5", "rsi50", "rsi70", "flip", "h1", "h3", "h5", "h10"]
ST = {"順200": ("W200", "W200&50"), "逆200": ("A200", "A200&50"), "不看狀態": ("N",), "順50": ("W50",), "逆50": ("A50",), "高波動": ("HV",), "低波動": ("LV",)}


def feat2(nc, nh, nl):
    f = feats_f(nc, nh, nl); lr = np.concatenate([[np.nan], np.diff(np.log(nc))]); rv = pd.Series(lr).rolling(20).std(); f["hv"] = (rv > rv.rolling(252, min_periods=120).median()).to_numpy(); f["wm"] = np.isfinite(f["s200"]); return f


def legsum(I, J, day, px, s):
    d = (day[J] - day[I]).astype(int); net = s * (px[J] / px[I] - 1) - (FUND * d if s > 0 else 0) - BASE; return day[I].astype(int), day[J].astype(int), net


def score(parts):
    if not parts: return None
    a, b, v = (np.concatenate([p[k] for p in parts]) for k in range(3)); r = np.argsort(b, kind="stable"); cs, c2 = np.concatenate([[0], np.cumsum(v[r])]), np.concatenate([[0], np.cumsum(v[r] ** 2)]); n = np.searchsorted(b[r], Y0, "left")
    with np.errstate(all="ignore"):
        m = cs[n] / n; sd = np.sqrt(np.maximum(c2[n] / n - m ** 2, 1e-18)); t = np.where(n >= 30, m / sd * np.sqrt(n), -np.inf)
    y = np.searchsorted(Y0, a, "right") - 1; ok = y >= 0; g = np.bincount(y[ok], np.clip(v[ok], 0, None), len(YRS)); l = np.bincount(y[ok], np.clip(-v[ok], 0, None), len(YRS)); k = np.bincount(y[ok], minlength=len(YRS)); return t, g, l, k


def fams(W):
    E, X = [], []
    for day, px, f, lo in W:
        with np.errstate(invalid="ignore"):
            O = {"rsi5": (f["r2"] < 5, f["r2"] > 95), "rsi10": (f["r2"] < 10, f["r2"] > 90), "ibs10": (f["ibs"] < .1, f["ibs"] > .9), "ibs20": (f["ibs"] < .2, f["ibs"] > .8), "z3": (f["z3"] < -1.25, f["z3"] > 1.25), "z5": (f["z5"] < -1.5, f["z5"] > 1.5),
                 "3d": (f["run"] <= -3, f["run"] >= 3), "hl10": (f["c"] <= f["ll10"], f["c"] >= f["hh10"]), "hl20": (f["c"] <= f["ll20"], f["c"] >= f["hh20"])}
            u, d, u5, d5 = f["c"] > f["s200"], f["c"] < f["s200"], f["c"] > f["s50"], f["c"] < f["s50"]; w = f["wm"]
            S = {"W200": (u, d), "W200&50": (u & d5, d & u5), "A200": (d, u), "A200&50": (d & u5, u & d5), "N": (w, w), "W50": (u5 & w, d5 & w), "A50": (d5 & w, u5 & w), "HV": (f["hv"] & w, f["hv"] & w), "LV": (~f["hv"] & w, ~f["hv"] & w)}
            Z = {"sma5": (f["c"] > f["s5"], f["c"] < f["s5"]), "rsi50": (f["r2"] > 50, f["r2"] < 50), "rsi70": (f["r2"] > 70, f["r2"] < 30), "flip": (f["r1"] > 0, f["r1"] < 0)}
        E.append((O, S)); X.append({k: ([np.flatnonzero(v[0]).tolist(), np.flatnonzero(v[1]).tolist()], 10) for k, v in Z.items()} | {k: ([[], []], m) for k, m in (("h1", 1), ("h3", 3), ("h5", 5), ("h10", 10))})
    out = {}
    for ty in ("反轉", "順勢"):
        for sn, sets in ST.items():
            R_ = {"對稱": [], "只多": [], "只空": []}
            for st in sets:
                for o in E[0][0]:
                    ent = [[np.flatnonzero(E[q][0][o][w if ty == "反轉" else 1 - w] & E[q][1][st][w]) for w in (0, 1)] for q in range(len(W))]
                    for x in EXN:
                        p = {0: [], 1: []}
                        for q, (day, px, f, lo) in enumerate(W):
                            Zx, mh = X[q][x]
                            for w, s in ((0, 1), (1, -1)):
                                I, J = leg(ent[q][w], Zx[w], mh, len(day), lo, False)
                                if len(I): p[w].append(legsum(I, J, day, px, s))
                        for nm, ps in (("對稱", p[0] + p[1]), ("只多", p[0]), ("只空", p[1])):
                            z = score(ps)
                            if z is not None: R_[nm].append(z)
            for nm, L in R_.items():
                T, G, Lo, K = (np.array([z[k] for z in L]) for k in range(4)); b = T.argmax(0); ok = np.isfinite(T.max(0)); yy = np.flatnonzero(ok); g, l, k = G[b[yy], yy].sum(), Lo[b[yy], yy].sum(), int(K[b[yy], yy].sum()); out[(ty, sn, nm)] = (g / l if l > 0 else np.nan, k)
    return out


def flip2(rng):
    keep = V.prep; V.prep = lambda f: f; ff = V.feats_f; V.feats_f = feat2
    try: s = V.flip_world(rng, True)
    finally: V.prep, V.feats_f = keep, ff
    return s


def one(seed):
    r = fams(flip2(np.random.default_rng([seed, 5]))); return [r[k] for k in sorted(r)]


def best(v, minn=60): return max([a for a, n in v if n >= minn and np.isfinite(a)] or [0.0])


if __name__ == "__main__":
    V.init(); W = [(V._W["seg"][q][0], V._W["seg"][q][1], feat2(d["c"].to_numpy(), d["h"].to_numpy(), d["l"].to_numpy()), [0, V._W["lo"]][q]) for q, d in enumerate((V._W["a"], V._W["b"]))]
    r = fams(W); ks = sorted(r); rv = [r[k] for k in ks]; print("真實世界各家族走查 PF(筆數),前 8:", [("/".join(k), round(r[k][0], 2), r[k][1]) for k in sorted(ks, key=lambda k: -(r[k][0] if r[k][1] >= 60 else 0))[:8]]); print("文件的家族(反轉/順200/對稱):", r[("反轉", "順200", "對稱")], " 42 個家族 PF 中位 %.2f" % np.nanmedian([a for a, n in rv]))
    n, s0 = int(sys.argv[1]), int(sys.argv[2])
    with ProcessPoolExecutor(4, initializer=V.init) as ex: N = np.array(list(ex.map(one, range(s0, s0 + n), chunksize=4)))
    np.save(TMP + "/meta_%d.npy" % s0, N); b = np.array([best(x) for x in N]); d = N[:, ks.index(("反轉", "順200", "對稱")), 0]; rb, rd = best(rv), r[("反轉", "順200", "對稱")][0]
    print("假世界 %d 個:文件家族單獨 PF 中位 %.2f 95%% %.2f(p=%.4f);任選最好家族 PF 中位 %.2f 95%% %.2f 99%% %.2f 最高 %.2f;p(最好家族 ≥ 3.10)=%.4f、p(≥ 真實最好 %.2f)=%.4f;任選最好家族 PF≥2 的機率 %.0f%%" % (n, np.nanmedian(d), np.nanquantile(d, .95), (1 + (d >= rd).sum()) / (1 + n), np.median(b), *np.quantile(b, [.95, .99]), b.max(), (1 + (b >= rd).sum()) / (1 + n), rb, (1 + (b >= rb).sum()) / (1 + n), 100 * (b >= 2).mean()))
