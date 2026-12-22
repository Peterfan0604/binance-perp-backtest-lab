# -*- coding: utf-8 -*-
import sys
from vg10_core2 import *


def fast_ab(A, B):
    nA, nB = len(A), len(B)
    el = np.array([r[1] for r in A] + [r[3] for r in A] + [r[1] for r in B]).T.copy(); xl = np.array([r[2] for r in A] + [r[4] for r in A] + [r[2] for r in B]).T.copy()
    mh = np.array([r[5] for r in A] * 2 + [r[5] for r in B]); n, m = el.shape; wa = np.r_[np.ones(nA), -np.ones(nA), np.zeros(nB)] / nA; wb = np.r_[np.zeros(2 * nA), np.ones(nB)] / nB
    p = np.zeros(m, bool); age = np.zeros(m, int); P = np.zeros((n, m), bool)
    for i in range(n):
        age += 1; p &= ~(xl[i] | (age >= mh)); go = el[i] & ~p; p |= go; age[go] = 0; P[i] = p
    return P @ wa, P @ wb


def base(nm):
    if nm == "I":
        s = load("^SOX"); s = s[s.index < SPLIT]; k = s.index >= BEG; r3 = None
    else:
        s = load("SOXX"); s = s[s.index <= END]; k = s.index >= SPLIT; r3 = load("SOXL").close.reindex(s.index).pct_change().values
    v = VIX.reindex(s.index).ffill().values; c = s.close.values; cp = np.r_[np.nan, c[:-1]]
    return dict(s=s, v=v, k=k, idx=s.index, c=c, lr=np.log(c / cp), up=np.log(s.high.values / cp), dn=np.log(s.low.values / cp), r3=r3, fin=(2 * IRX.reindex(s.index).ffill().values / 100 + .0095) / 252, cd=caldays(s.index[k]), nm=nm)


def pnl_of(d, px, r, shift=None):
    I = indicators(px, d["v"], zwin=20)
    if shift is None:
        A, B = rules(I)
    else:
        keep = osc_conds
        import vg10_core as V1
        def rolled(J):
            lo, hi = keep(J); k0 = np.flatnonzero(d["k"])[0]; f = lambda z: np.r_[z[:k0], np.roll(z[k0:], shift)]
            return {q: f(z) for q, z in lo.items()}, {q: f(z) for q, z in hi.items()}
        V1.osc_conds = rolled
        try:
            A, B = V1.rules(I)
        finally:
            V1.osc_conds = keep
    if d["nm"] == "I":
        k = d["k"]; A = [(q[0], q[1] & k, q[2], q[3] & k, q[4], q[5]) for q in A]; B = [(q[0], q[1] & k, q[2], q[3], q[4], q[5]) for q in B]
    a, b = fast_ab(A, B); k = d["k"]; out = []
    for x, y in ((a, b), (a, 0 * b), (0 * a, b)):
        out.append(account(target(x[k], y[k], I["sd20"][k]), np.nan_to_num(r[k]), d["cd"], rel="max")[1])
    return out


def world(d, rng, kind):
    s = d["s"]
    if kind == "flip":
        m = np.nanmean(d["lr"][d["k"]]); g = rng.random(len(d["lr"])) < .5; lr = np.where(g, 2 * m - d["lr"], d["lr"]); up = np.where(g, 2 * m - d["dn"], d["up"]); dn = np.where(g, 2 * m - d["up"], d["dn"]); lr[0] = 0; up[0] = dn[0] = 0
        c = d["c"][0] * np.exp(np.cumsum(lr)); cp = np.r_[c[0], c[:-1]]; px = pd.DataFrame(dict(close=c, high=np.maximum(cp * np.exp(up), c), low=np.minimum(cp * np.exp(dn), c)), index=s.index); r1 = np.exp(lr) - 1; r0 = np.exp(d["lr"]) - 1
        r = 3 * r1 - d["fin"] if d["r3"] is None else 3 * r1 + (d["r3"] - 3 * r0)
        return pnl_of(d, px, r)
    r = 3 * (np.exp(d["lr"]) - 1) - d["fin"] if d["r3"] is None else d["r3"]; return pnl_of(d, s, r, shift=int(rng.integers(60, d["k"].sum() - 60)))


if __name__ == "__main__":
    kind, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); D = [base("I"), base("II")]; rng = np.random.default_rng(seed); S = lambda x: x.mean() / x.std(ddof=1) * 252 ** .5
    real = [pnl_of(d, d["s"], 3 * (np.exp(d["lr"]) - 1) - d["fin"] if d["r3"] is None else d["r3"]) for d in D]; ref = core(); assert all(np.allclose(real[i][0], ref[i].pnl.values, atol=1e-12) for i in (0, 1))
    R0 = np.array([[S(real[0][j]), S(real[1][j]), S(np.r_[real[0][j], real[1][j]])] for j in range(3)]); W = []
    if kind == "block":
        T = [c.target.values for c in ref]
        for _ in range(n):
            q = []
            for t, c, d in zip(T, ref, D):
                m = len(t); o = int(rng.integers(0, 40)); cut = [np.arange(max(0, z), min(m, z + 40)) for z in range(o - 40, m, 40)]; cut = [z for z in cut if len(z)]; i = np.concatenate([cut[z] for z in rng.permutation(len(cut))]); q.append(account(t[i], c.ret.values, d["cd"], rel="max")[1])
            W.append([[S(q[0]), S(q[1]), S(np.r_[q[0], q[1]])]] * 3)
    else:
        for _ in range(n):
            q = [world(d, rng, kind) for d in D]; W.append([[S(q[0][j]), S(q[1][j]), S(np.r_[q[0][j], q[1][j]])] for j in range(3)])
    W = np.array(W); np.save("C:/Users/peter/.claude/jobs/4cc411d4/tmp/verify3/null_%s_%d.npy" % (kind, seed), W)
    for j, nm in enumerate(("核心", "只A", "只B")):
        print(kind, nm, " | ".join("%s 實際 %.2f 對照中位 %.2f 標準差 %.2f 最高 %.2f p=%.4f" % (e, R0[j, i], np.median(W[:, j, i]), W[:, j, i].std(), W[:, j, i].max(), (1 + (W[:, j, i] >= R0[j, i]).sum()) / (1 + n)) for i, e in enumerate(("95–10", "10–26", "合計"))))
        if kind == "block": break
