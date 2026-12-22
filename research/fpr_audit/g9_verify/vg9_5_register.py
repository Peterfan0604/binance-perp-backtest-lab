# -*- coding: utf-8 -*-
from scipy.stats import norm
from vg9_fast import *

US = ["^NDX", "^GSPC", "^DJI", "^RUT", "XLK", "XLF", "XLE", "XLI", "XLY", "XLV", "XLB", "XLP", "XLU"]
vix, irx = yf("^VIX").c, yf("^IRX"); OLD = pd.Timestamp("2010-03-10"); END = pd.Timestamp("2026-12-21")


def s3(c, ix):
    r = pd.Series(c, index=ix).pct_change().fillna(0).to_numpy(); y = irx["c"].reindex(irx.index.union(ix)).ffill().reindex(ix).fillna(0).to_numpy() / 100
    return np.cumprod(1 + 3 * r - (2 * y + .0095) / 252)


def frame(sym, a, b, px=None):
    d = yf(sym); d = d[d.index <= b]; f = feats_f(d.c, d.h.to_numpy(), d.l.to_numpy()); f["vix"] = vix.reindex(d.index).ffill().to_numpy()
    lr = np.concatenate([[np.nan], np.diff(np.log(d.c.to_numpy()))]); f["rv"] = pd.Series(lr).rolling(20).std().to_numpy() * np.sqrt(252)
    f["dd"] = d.c.to_numpy() / d.c.rolling(252, min_periods=60).max().to_numpy() - 1
    p = s3(d.c.to_numpy(), d.index) if px is None else yf(px).c.reindex(d.index).to_numpy()
    return f, p, d.index, int(np.searchsorted(d.index, a))


def run(F, E, X, mh, side=1, last=True):
    f, p, ix, lo = F; day = ix.to_numpy().astype("datetime64[D]")
    with np.errstate(invalid="ignore"):
        I, J = leg(np.flatnonzero(E(f)), np.flatnonzero(X(f)).tolist(), mh, len(ix), lo, last)
    if not len(I): return pd.DataFrame(dict(day=[], net=[], net_s=[]))
    d = (day[J] - day[I]).astype(int); g = side * (p[J] / p[I] - 1) - (FUND * d if side > 0 else 0)
    return pd.DataFrame(dict(day=ix[I], hold=J - I, net=g - BASE, net_s=g - STRESS))


P1 = (lambda f: (f["ibs"] < .2) & (f["vix"] > 20), lambda f: f["r2"] > 50, 10)
P2 = (lambda f: (f["c"] > f["s200"]) & (f["rv"] < .35), lambda f: (f["c"] < f["s200"]) | (f["rv"] > .40), 10 ** 9)
near = (lambda f: P1[0](f) & (f["dd"] > -.2), P1[1], 10); deep = (lambda f: P1[0](f) & (f["dd"] <= -.2), P1[1], 10)
boot = lambda v, n=20000: float((np.random.default_rng(1).choice(v, (n, len(v))).mean(1) <= 0).mean())
sealed = frame("^SOX", "1994-05-04", OLD); seen = frame("SOXX", "2010-03-11", END, "SOXL")
for nm, r in (("P1", P1), ("P2", P2)):
    a, b = run(sealed, *r), run(seen, *r); pb = boot(a.net.to_numpy()); hit = pf(a.net) >= 2 and len(a) >= 30 and pf(b.net) >= 2
    print("%s 封存 %.2f(n%d)壓力 %.2f | 已看過 %.2f(n%d)| 拔靴 p %.3f | 達標=%s 拔靴過=%s → %s" % (nm, pf(a.net), len(a), pf(a.net_s), pf(b.net), len(b), pb, hit, pb < .025, "成立(還要看時機對照)" if hit and pb < .025 else "不成立(拔靴這關就沒過)"))
one = lambda a: (float(a.mean() / np.sqrt(a.var() / len(a))), float(norm.sf(a.mean() / np.sqrt(a.var() / len(a)))))
two = lambda a, b: (lambda z: (float(z), float(norm.sf(z))))((a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)))
byday = lambda L: pd.concat([t for t in L if len(t)]).groupby("day").net.mean()
Fs = {t: frame(t, "1990-01-02", END) for t in US}
A = {t: run(F, *near) for t, F in Fs.items()}; Z = {t: run(F, *deep) for t, F in Fs.items()}; Q = {t: run(F, *P2) for t, F in Fs.items()}
a, z = byday(A.values()), byday(Z.values()); o = a[a.index <= OLD]
wins = sum(pf(A[t].net) > pf(Z[t].net) for t in US)
print("P1b (a) %d 天 平均 %+.2f%% t %.2f p %.3f → %s;(b) %+.2f%% 對 %+.2f%% t %.2f p %.3f → %s;(c) %d/13 → %s" % (len(o), o.mean() * 100, *one(o), one(o)[1] < .05, a.mean() * 100, z.mean() * 100, *two(a, z), two(a, z)[1] < .05, wins, wins >= 9))
m1 = np.median([pf(Q[t].net[Q[t].day <= OLD]) for t in US]); m2 = np.median([pf(Q[t].net[Q[t].day > OLD]) for t in US]); print("P2 外部 PF 中位 %.2f / %.2f → %s" % (m1, m2, min(m1, m2) >= 2))
U = lambda f: f["c"] > f["s200"]; V = lambda f: f["c"] < f["s200"]
RL = (lambda f: U(f) & (f["z3"] < -1.25), lambda f: f["c"] > f["s5"], 10); RS = (lambda f: V(f) & (f["z3"] > 1.25), lambda f: f["c"] < f["s5"], 10)
AL = (lambda f: V(f) & (f["z3"] < -1.25), RL[1], 10); AS = (lambda f: U(f) & (f["z3"] > 1.25), RS[1], 10)
l, s = [run(F, *RL) for F in Fs.values()], [run(F, *RS, side=-1) for F in Fs.values()]; al, as_ = [run(F, *AL) for F in Fs.values()], [run(F, *AS, side=-1) for F in Fs.values()]
r, ag = byday(l + s), byday(al + as_); t1, t2, t3 = one(r[r.index <= OLD]), one(r[r.index > OLD]), two(r, ag); t4, t5 = one(byday(l)), one(byday(s))
ok = [t1[1] < .05, t2[1] < .05, t3[1] < .05, t4[1] < .05 and t5[1] < .05]
print("R 1: %d 天 %+.2f%% t %.1f p %.3f|2: %d 天 %+.2f%% t %.1f p %.3f|3: %+.2f%% 對 %+.2f%% p %.3f|4: 多 %+.2f%% t %.1f 空 %+.2f%% t %.1f → 過 %d 項 → %s" % ((r.index <= OLD).sum(), r[r.index <= OLD].mean() * 100, *t1, (r.index > OLD).sum(), r[r.index > OLD].mean() * 100, *t2, r.mean() * 100, ag.mean() * 100, t3[1], byday(l).mean() * 100, t4[0], byday(s).mean() * 100, t5[0], sum(ok), {4: "成立", 3: "部分成立"}.get(sum(ok), "不成立")))
med = np.median([pf(pd.concat([a, b]).net) for a, b in zip(l, s)]); print("R 各檔 PF 中位 %.2f" % med)
CL = (lambda f: U(f) & (f["r2"] < 5), RL[1], 10); CS = (lambda f: V(f) & (f["r2"] > 95), RS[1], 10); CAL = (lambda f: V(f) & (f["r2"] < 5), RL[1], 10); CAS = (lambda f: U(f) & (f["r2"] > 95), RS[1], 10)
l, s = [run(F, *CL) for F in Fs.values()], [run(F, *CS, side=-1) for F in Fs.values()]; r, ag = byday(l + s), byday([run(F, *CAL) for F in Fs.values()] + [run(F, *CAS, side=-1) for F in Fs.values()])
t1, t2, t3, t4, t5 = one(r[r.index <= OLD]), one(r[r.index > OLD]), two(r, ag), one(byday(l)), one(byday(s)); ok = [t1[1] < .05, t2[1] < .05, t3[1] < .05, t4[1] < .05 and t5[1] < .05]
print("〔補〕C 套同樣四項:1 %+.2f%% t %.1f|2 %+.2f%% t %.1f p %.3f|3 順 %+.2f%% 對 逆 %+.2f%% p %.3f|4 多 t %.1f 空 t %.1f → 過 %d 項 %s" % (r[r.index <= OLD].mean() * 100, t1[0], r[r.index > OLD].mean() * 100, *t2, r.mean() * 100, ag.mean() * 100, t3[1], t4[0], t5[0], sum(ok), ok))
X = {t: (pf(np.concatenate([a.net[a.day <= OLD], b.net[b.day <= OLD]])), pf(np.concatenate([a.net[a.day > OLD], b.net[b.day > OLD]])), pf(b.net[b.day > OLD])) for t, a, b in zip(US, l, s)}
print("   C 各檔 PF(前 / 後 / 後段空方):", {k: "%.2f/%.2f/%.2f" % v for k, v in X.items()}); print("   中位:前 %.2f 後 %.2f" % (np.median([v[0] for v in X.values()]), np.median([v[1] for v in X.values()])), "後段 ≥2 的檔數", sum(v[1] >= 2 for v in X.values()))
