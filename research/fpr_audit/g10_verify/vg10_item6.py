# -*- coding: utf-8 -*-
from vg10_core2 import *
from vg10_item1 import statement
from vg10_item3 import data, evaluate, line

core(); import vg10_core2 as V2


def show(n, p, extra=""):
    q = stats(p); print("  %-34s S %.2f 年化 %5.1f%% 回撤 %5.1f%% MAR %.2f %s" % (n, q["S"], q["ann"] * 100, q["dd"] * 100, q["mar"], extra)); return q


def b1(cost, scale=True):
    y = load("SOXL"); o, h, l, c = (y[k] for k in ("open", "high", "low", "close")); sg = (c / o - 1).abs().rolling(14).mean().shift(1); pc = c.shift(1)
    U = np.maximum(o, pc) * (1 + sg); D = np.minimum(o, pc) * (1 - sg); hu, hd = h >= U, l <= D; g = pd.Series(np.nan, index=y.index)
    g[hu & ~hd] = (c / U - 1)[hu & ~hd]; g[hd & ~hu] = (1 - c / D)[hd & ~hu]; b = hu & hd; g[b] = np.minimum(D / U - 1, 1 - U / D)[b]; g = g[sg.notna() & g.notna()]
    lg = (hu.reindex(g.index)); net = g - .00013 * lg - cost
    if scale:
        s = load("SOXX"); sd = np.log(s.close).diff().rolling(20).std().shift(1).reindex(g.index); net = net * np.minimum(1, .02 / (3 * sd))
    return net[net.index <= END]


C = core(); bx = C[1].pnl
print("== 2010-03-11 ~ 2026-12-21 同口徑")
for c in (.0014, .0020, .0030):
    for sc in (False, True):
        n = b1(c, sc); p = n.reindex(bx.index).fillna(0); show("B1 成本 %.2f%% %s" % (c * 100, "波動縮放" if sc else "固定名目"), p.values, "PF %.2f n %d 與核心相關 %+.2f" % (pf(n), len(n), np.corrcoef(p, bx)[0, 1]))
for c in (.0014, .0020, .0030):
    x = [account(s.target.values, s.ret.values, caldays(s.index), rel="max", cost=c) for s in C]; show("核心 成本 %.2f%%(1995–2010)" % (c * 100), x[0][1]); show("核心 成本 %.2f%%(2010–2026)" % (c * 100), x[1][1])
p = b1(.0020, True).reindex(bx.index).fillna(0); z = p / p.std() * bx.std()
for w in (.25, .5, 1.):
    show("核心 + %.2f 倍風險的 B1(0.20%%)" % w, (bx + w * z).values)

print("== R、P1、R+P1、對照(1995–2010 | 2010–2026)")
for nm in ("I", "II"):
    d = V2._cache[nm]; I = d["I"]; r, sd, idx = d["r"], d["sd"], d["idx"]; print(nm)
    z0 = np.zeros(len(r), bool)
    with np.errstate(invalid="ignore"):
        up, dn = I["c"] > I["sma200"], I["c"] < I["sma200"]; xl, xs = I["c"] > I["sma5"], I["c"] < I["sma5"]
        R = run_rules([(None, (I["z3"] < -1.25) & up, xl, (I["z3"] > 1.25) & dn, xs, 10)], True, False)[:, 0].astype(float)
        P = lambda v: run_rules([(None, (I["ibs"] < .2) & (I["vix"] > v), I["rsi2"] > 50, z0, z0, 10)], True, False)[:, 0].astype(float)
        al = np.ones(len(r)); L_ = np.isfinite(sd).astype(float)
        cand = {"R": R, "P1(VIX>20)": P(20), "P1(VIX>25)": P(25), "一直抱(波動縮放)": L_, "SMA200 上才抱": np.where(up, 1., 0.), "VIX>20/25/30 平均就抱(不看超賣)": sum((I["vix"] > v).astype(float) for v in (20, 25, 30)) / 3}
    out = {}
    for n, w in cand.items():
        q, pn = evaluate(w, 0 * w, sd, r, idx); out[n] = pn; print("  %-28s" % n, line(q))
    for v in ("P1(VIX>20)", "P1(VIX>25)"):
        a, b = out["R"], out[v]; show("R + " + v + " 等風險", a / a.std() + b / b.std() if True else 0)
    cp = C[0 if nm == "I" else 1].pnl.values
    print("   核心對『VIX>門檻就抱』迴歸:", end=" "); X = np.c_[np.ones(len(cp)), out["VIX>20/25/30 平均就抱(不看超賣)"], out["一直抱(波動縮放)"]]; be, *_ = np.linalg.lstsq(X, cp, rcond=None); e = cp - X @ be; se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * e.var(ddof=3)); print("alpha 年化 %.1f%% t %.2f;beta VIX抱 %.2f 長抱 %.2f;殘差 S %.2f" % (be[0] * 25200, be[0] / se[0], be[1], be[2], (e + be[0]).mean() / e.std() * 252 ** .5))
