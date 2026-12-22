# -*- coding: utf-8 -*-
from vg10_core2 import *
import vg10_core2 as V2
from vg10_item9b import ledger
print("\n########")
C = core(); S = lambda v: v.mean() / v.std() * 252 ** .5


def run(d, w, r=None):
    r = d["r"] if r is None else r; cd = caldays(d["idx"]); h, p, dq = account(w, r, cd, rel="max"); return p, h, dq, pf(ledger(h, dq, r, cd)[:, 1])


def boot(p, q, block=60, reps=2000, seed=8):
    rng = np.random.default_rng(seed); n = len(p); s = rng.integers(0, n - block, (reps, n // block + 1)); o = []
    for k in range(reps):
        i = (s[k][:, None] + np.arange(block)).ravel()[:n]; o.append(S(p[i]) - S(q[i]))
    o = np.array(o); return o.std(), (o <= 0).mean()


for nm, s in zip(("I", "II"), C):
    d = V2._cache[nm]; I = d["I"]; k = np.nan_to_num(np.minimum(1, .02 / (3 * d["sd"]))); z0 = np.zeros(len(k), bool); print("==", nm)
    with np.errstate(invalid="ignore"):
        up, dn = I["c"] > I["sma200"], I["c"] < I["sma200"]; VH = sum((I["vix"] > v).astype(float) for v in (20, 25, 30)) / 3; R = run_rules([(None, (I["z3"] < -1.25) & up, I["c"] > I["sma5"], (I["z3"] > 1.25) & dn, I["c"] < I["sma5"], 10)], True, False)[:, 0].astype(float)
    cand = {"核心": s.target.values, "VIX>20/25/30 就抱": VH * k, "一直抱": k * 1., "SMA200 上就抱": np.where(up, k, 0.), "規則 R(每天照波動縮放)": R * k}
    fix = np.zeros(len(k)); cur = 0.
    for i in range(len(k)):
        prev = R[i - 1] if i else 0.
        cur = R[i] * k[i] if R[i] != 0 and R[i] != prev else (cur if R[i] != 0 else 0.); fix[i] = cur
    cand["規則 R(進場時定大小)"] = fix; P = {}
    for n, w in cand.items():
        p, h, dq, f = run(d, w); q = stats(p); P[n] = p; print("  %-22s S %.2f MAR %.2f PF %.2f" % (n, q["S"], q["mar"], f))
    for n in ("VIX>20/25/30 就抱", "規則 R(每天照波動縮放)", "規則 R(進場時定大小)"):
        se, pr = boot(P["核心"], P[n]); print("     核心 − %s:%+.2f ± %.2f,≤0 機率 %.0f%%" % (n, S(P["核心"]) - S(P[n]), se, pr * 100))
al = pd.concat([s.pnl for s in C]); r1 = al.rolling(252).sum().dropna(); print("任意連續 252 日:虧損比例 %.0f%%、最差 %.1f%%(%s);跨段接起來算" % ((r1 <= 0).mean() * 100, r1.min() * 100, r1.idxmin().date())); r2 = pd.concat([s.pnl.rolling(252).sum().dropna() for s in C]); print("  各段內:虧損比例 %.0f%%、最差 %.1f%%" % ((r2 <= 0).mean() * 100, r2.min() * 100))
L = []
for s in C:
    q = ledger(s.held.values, s.dq.values, s.ret.values, caldays(s.index)); L.append(pd.Series(q[:, 1], s.index[q[:, 0].astype(int)]))
L = pd.concat(L); w = []
for t1 in al.index[251::5]:
    t0 = al.index[al.index.get_loc(t1) - 251]; b = L[(L.index >= t0) & (L.index <= t1)]; w.append(pf(b))
w = np.array(w); print("任意連續一年對帳單 PF < 1.5 的比例 %.0f%%、< 1 的 %.0f%%" % ((w < 1.5).mean() * 100, (w < 1).mean() * 100))
for lab, keep in (("只 ibs10", ("ibs10",)), ("只 ibs20", ("ibs20",)), ("ibs10+ibs20", ("ibs10", "ibs20"))):
    o = []
    for nm in ("I", "II"):
        d = V2._cache[nm]; n = d["names"]; ia = [i for i, q in enumerate(n[:144]) if q[0] in keep]; ib = [i for i, q in enumerate(n[144:]) if q[0] in keep]; o.append(run(d, target(d["pa"][:, ia].mean(1), d["pb"][:, ib].mean(1), d["sd"]))[3])
    print("  ", lab, "PF %.2f / %.2f" % tuple(o))
for c in (.0105, .011, .0115, .012):
    o = []
    for nm, s in zip(("I", "II"), C):
        d = V2._cache[nm]; cd = caldays(d["idx"]); h, p, dq = account(s.target.values, d["r"], cd, rel="max", cost=c); o.append(pf(ledger(h, dq, d["r"], cd, cost=c)[:, 1]))
    print("   來回 %.2f%%:PF %.2f / %.2f" % (c * 100, *o))
