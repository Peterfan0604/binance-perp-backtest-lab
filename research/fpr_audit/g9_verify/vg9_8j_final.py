# -*- coding: utf-8 -*-
import glob
from vg9_fast import *
from vg9_4b_meta import ST

ks = sorted([(ty, sn, nm) for ty in ("反轉", "順勢") for sn in ST for nm in ("對稱", "只多", "只空")]); A = np.concatenate([np.load(f) for f in sorted(glob.glob(TMP + "/meta_*.npy")) if not f.endswith("meta_1.npy")])
b = np.array([max([a for a, n in x if n >= 60 and np.isfinite(a)] or [0]) for x in A]); d = A[:, ks.index(("反轉", "順200", "對稱")), 0]
print("假世界 %d 個:42 家族任選最好 PF 中位 %.2f 95%% %.2f 99%% %.2f;≥2 的 %.0f%%;≥3.10 的 %d 個 → p=%.4f;文件家族單獨 p=%.4f" % (len(b), np.median(b), *np.quantile(b, [.95, .99]), 100 * (b >= 2).mean(), (b >= 3.095).sum(), (1 + (b >= 3.095).sum()) / (1 + len(b)), (1 + (d >= 3.095).sum()) / (1 + len(d))))
US = ["^NDX", "^GSPC", "^DJI", "^RUT", "XLK", "XLF", "XLE", "XLI", "XLY", "XLV", "XLB", "XLP", "XLU"]; irx = yf("^IRX"); S0 = np.datetime64("2010-03-11"); w = real_seg(); B = book(w["seg"], [C, R], last=True)
for nm, key in (("C", C), ("R", R)):
    u = []
    for s in US:
        x = yf(s); x = x[(x.index >= "1962-01-01") & (x.index <= "2026-12-21")]; p = synth3(x.c.to_numpy(), x.index, irx); z = book([(x.index.to_numpy().astype("datetime64[D]"), p, prep(feats_f(x.c.to_numpy())), int(np.searchsorted(x.index, pd.Timestamp("1990-01-02"))))], [key], last=True)[key]; q = z["net"][z["day"] >= S0]; u.append((q.mean() / q.std(ddof=1), len(q), pf(q)))
    v = B[key]["net"][B[key]["seg"] == 1]; r, se = v.mean() / v.std(ddof=1), 1 / np.sqrt(len(v)); m = np.array([a[0] for a in u]); mu = np.average(m, weights=[a[1] for a in u]); g = lambda t: pf(v - (r - t) * v.std(ddof=1))
    print("%s 2010 後:SOXL 比值 %.3f(se %.3f)、美股 13 檔平均 %.3f、PF 中位 %.2f、≥2 的 %d 檔" % (nm, r, se, mu, np.median([a[2] for a in u]), sum(a[2] >= 2 for a in u)), end=" | ")
    for t in (.08, .12, .2):
        k = (r / se ** 2 + mu / t ** 2) / (1 / se ** 2 + 1 / t ** 2); sd = 1 / np.sqrt(1 / se ** 2 + 1 / t ** 2); print("檔間差異 %.2f → PF %.2f [%.2f~%.2f] P≥2 %.0f%%" % (t, g(k), g(k - 1.2816 * sd), g(k + 1.2816 * sd), 100 * np.mean([g(z) >= 2 for z in np.random.default_rng(0).normal(k, sd, 3000)])), end="; ")
    print()
