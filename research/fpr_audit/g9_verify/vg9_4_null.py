# -*- coding: utf-8 -*-
import sys
from concurrent.futures import ProcessPoolExecutor
from vg9_fast import *

_W = None


def init():
    global _W
    _W = real_seg()


def flip_world(rng, drift=True):
    seg = []
    for q, d in enumerate((_W["a"], _W["b"])):
        c, h, l = d["c"].to_numpy(), d["h"].to_numpy(), d["l"].to_numpy()
        r = c[1:] / c[:-1] - 1; rh = np.maximum(h[1:], c[1:]) / c[:-1] - 1; rl = np.minimum(l[1:], c[1:]) / c[:-1] - 1
        lo = [0, _W["lo"]][q]; m = r[max(lo - 1, 0):].mean() if drift else 0.0
        s = rng.integers(0, 2, len(r)).astype(bool)
        r2, h2, l2 = np.where(s, 2 * m - r, r), np.where(s, 2 * m - rl, rh), np.where(s, 2 * m - rh, rl)
        nc = np.concatenate([[c[0]], c[0] * np.cumprod(1 + r2)]); pc = nc[:-1]
        nh, nl = np.concatenate([[h[0]], pc * (1 + h2)]), np.concatenate([[l[0]], pc * (1 + l2)])
        if q == 0:
            px = synth3(nc, d.index, _W["irx"])
        else:
            y = _W["soxl"].to_numpy(); ry = np.full(len(y), 0.0); ry[lo + 1:] = y[lo + 1:] / y[lo:-1] - 1; my = ry[lo + 1:].mean() if drift else 0.0
            ry2 = np.where(np.concatenate([[False], s]), 2 * my - ry, ry); ry2[:lo + 1] = 0.0; px = np.cumprod(1 + ry2); px[:lo] = np.nan
        seg.append((_W["seg"][q][0], px, prep(feats_f(nc, nh, nl)), lo))
    return seg


def trend_shift(B, rng):
    pool, sh = {}, {}
    for q, (day, px, (E, Z, ud), lo) in enumerate(_W["seg"]):
        for w, s in ((0, 1), (1, -1)):
            p = np.flatnonzero(ud[w]); p = p[p >= lo]; pool[(q, s)] = p; sh[(q, s)] = int(rng.integers(5, len(p) - 5))
    out = {}
    for k, b in B.items():
        A = []
        for q, (day, px, _, lo) in enumerate(_W["seg"]):
            for s in (1, -1):
                m = (b["seg"] == q) & (b["side"] == s)
                if not m.any():
                    continue
                p = pool[(q, s)]; i = b["i"][m]; hold = b["j"][m] - i
                i2 = p[(np.searchsorted(p, i) + sh[(q, s)]) % len(p)]; j2 = i2 + hold; ok = j2 < len(day); i2, j2 = i2[ok], j2[ok]
                d = (day[j2] - day[i2]).astype(int); net = s * (px[j2] / px[i2] - 1) - (FUND * d if s > 0 else 0) - BASE
                A.append((day[i2], day[j2], np.full(len(i2), s), net, np.full(len(i2), q), i2, j2))
        z = [np.concatenate([a[t] for a in A]) for t in range(7)]; r = np.argsort(z[0], kind="stable")
        out[k] = dict(zip(("day", "out", "side", "net", "seg", "i", "j"), [a[r] for a in z]))
    return out


def one(a):
    kind, seed, what = a
    rng = np.random.default_rng([seed, 77])
    keys = FAM if what == "walk" else [C, R]
    if kind == "T":
        B = trend_shift(book(_W["seg"], keys), rng)
    else:
        B = book(flip_world(rng, drift=(kind == "S")), keys)
    r = []
    for k in (C, R):
        b = B[k]
        for q in (0, 1):
            v = b["net"][b["seg"] == q]; r += [pf(v) if len(v) else np.nan, ts(v), len(v)]
        r += [pf(b["net"]), ts(b["net"])]
    if what == "walk":
        for kk in (FAM, PURE):
            o, _ = walkf(B, kk, topk=(1, 5)); d, s, v = o[1]
            r += [pf(v), ts(v), len(v), pf(v[d >= np.datetime64("2010-03-11")]), pf(o[5][2])]
        m = [pf(b["net"][b["seg"] == 1]) for b in B.values()]; r += [np.median(m), max(m)]
    return r


if __name__ == "__main__":
    kind, n, s0, what = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    init(); B = book(_W["seg"], FAM if what == "walk" else [C, R]); real = []
    for k in (C, R):
        b = B[k]
        for q in (0, 1):
            v = b["net"][b["seg"] == q]; real += [pf(v), ts(v), len(v)]
        real += [pf(b["net"]), ts(b["net"])]
    if what == "walk":
        for kk in (FAM, PURE):
            o, _ = walkf(B, kk, topk=(1, 5)); d, s, v = o[1]; real += [pf(v), ts(v), len(v), pf(v[d >= np.datetime64("2010-03-11")]), pf(o[5][2])]
        m = [pf(b["net"][b["seg"] == 1]) for b in B.values()]; real += [np.median(m), max(m)]
    with ProcessPoolExecutor(4, initializer=init) as ex:
        N = np.array(list(ex.map(one, [(kind, s0 + i, what) for i in range(n)], chunksize=8)), float)
    np.save(TMP + "/null_%s_%s_%d.npy" % (kind, what, s0), N)
    nm = [a + " " + b for a in ("C", "R") for b in ("94–10 PF", "94–10 t", "94–10 n", "10–26 PF", "10–26 t", "10–26 n", "合計 PF", "合計 t")]
    if what == "walk":
        nm += [a + b for a in ("走查144 ", "走查48 ") for b in ("PF", "t", "n", "PF 2010後", "前5條 PF")] + ["144條 2010後 PF 中位", "144條 2010後 PF 最高"]
    print("假世界", kind, what, "世界數", len(N))
    for q, a in enumerate(nm):
        z = N[:, q]; z = z[np.isfinite(z)]
        print("  %-18s 真實 %7.2f | 假:中位 %6.2f  95%% %6.2f  99%% %6.2f 最高 %6.2f | p = %.4f%s" % (a, real[q], np.median(z), np.quantile(z, .95), np.quantile(z, .99), z.max(), (1 + (z >= real[q]).sum()) / (1 + len(z)), ("  PF≥2 的比例 %.1f%%" % (100 * (z >= 2).mean())) if "PF" in a else ""))
