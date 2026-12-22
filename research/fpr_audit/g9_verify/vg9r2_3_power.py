# -*- coding: utf-8 -*-
from vg9_fast import *

w = real_seg(); B = book(w["seg"], [C, R], last=True); rg = np.random.default_rng(4)


def shift(v, target):
    lo, hi = -.2, .2
    for _ in range(60):
        m = (lo + hi) / 2; lo, hi = (m, hi) if pf(v + m) < target else (lo, m)
    return v + lo


def power(a, b, n, reps=6000):
    g = lambda v: (lambda x: np.clip(x, 0, None).sum(1) / np.maximum(-np.clip(x, None, 0).sum(1), 1e-9))(v[rg.integers(0, len(v), (reps, n))]); return float((g(b) > np.quantile(g(a), .95)).mean())


if __name__ == "__main__":
    for nm, k, yr in (("R", R, 177 / 16.8), ("C", C, 85 / 16.8)):
        v = B[k]["net"]; v = v[B[k]["seg"] == 1]
        for a, b in ((1.5, 2.0), (1.0, 1.5), (1.0, 2.0)):
            A, Z = shift(v, a), shift(v, b); r = {}
            for n in (10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 700):
                r[n] = power(A, Z, n)
                if r[n] >= .85: break
            need = lambda p: next((n for n in r if r[n] >= p), None); f = lambda p: "%s 筆 ≈ %s 年" % (need(p), "%.0f" % (need(p) / yr) if need(p) else ">70")
            print("%s 真實 PF %.1f 對 %.1f:檢定力 80%% 要 %s;50%% 要 %s | 5 年(%d 筆)的檢定力 %.0f%%、10 年 %.0f%%" % (nm, a, b, f(.8), f(.5), round(5 * yr), 100 * power(A, Z, round(5 * yr)), 100 * power(A, Z, round(10 * yr))))
    for nm, k, yr in (("R", R, 177 / 16.8), ("C", C, 85 / 16.8)):
        v = B[k]["net"]; v = shift(v[B[k]["seg"] == 1], 1.75)
        for y in (1, 3, 5, 10):
            n = max(2, round(y * yr)); x = v[rg.integers(0, len(v), (20000, n))]; g = np.clip(x, 0, None).sum(1) / np.maximum(-np.clip(x, None, 0).sum(1), 1e-9); print("  %s 真實 PF 1.75,%d 年(%d 筆):觀察值 10–90%% %.2f ~ %.2f,看到 ≥2 的機率 %.0f%%、<1 的機率 %.0f%%" % (nm, y, n, *np.quantile(np.minimum(g, 99), [.1, .9]), 100 * (g >= 2).mean(), 100 * (g < 1).mean()))
