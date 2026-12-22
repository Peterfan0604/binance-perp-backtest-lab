# -*- coding: utf-8 -*-
import sys
from vg10_core2 import *
from vg10_item1 import statement


def data(nm):
    if nm == "I":
        s = load("^SOX"); s = s[s.index < SPLIT]; r = synth3(s.close.values, s.index); k = s.index >= BEG
    else:
        s = load("SOXX"); s = s[s.index <= END]; r = load("SOXL").close.reindex(s.index).pct_change().values; k = s.index >= SPLIT
    v = VIX.reindex(s.index).ffill().values
    return s, v, r, k


def rank(x, n):
    return pd.Series(x).rolling(n).apply(lambda w: (w <= w[-1]).mean(), raw=True).values


def my_defs(s, v, mh=10):
    c, h, l = s.close.values, s.high.values, s.low.values; C = pd.Series(c); I = indicators(s, v, zwin=20)
    r2, r3, r4 = wilder_rsi(c, 2), wilder_rsi(c, 3), wilder_rsi(c, 4); cum = r2 + np.r_[np.nan, r2[:-1]]
    m20, s20 = C.rolling(20).mean().values, C.rolling(20).std(ddof=0).values; pb = (c - (m20 - 2 * s20)) / (4 * s20)
    d5 = c / I["sma5"] - 1; run = I["run"]; hh, ll = pd.Series(h).rolling(10).max().values, pd.Series(l).rolling(10).min().values; wr = -100 * (hh - c) / (hh - ll)
    h7, l7 = C.rolling(7).max().values, C.rolling(7).min().values
    with np.errstate(invalid="ignore"):
        lo = dict(rsi3=r3 < 15, rsi4=r4 < 25, cum=cum < 35, pb0=pb < 0, pb1=pb < .1, d2=run <= -2, d4=run <= -4, dist=d5 < -.025, wr=wr < -90, l7=c <= l7)
        hi = dict(rsi3=r3 > 85, rsi4=r4 > 75, cum=cum > 165, pb0=pb > 1, pb1=pb > .9, d2=run >= 2, d4=run >= 4, dist=d5 > .025, wr=wr > -10, l7=c >= h7)
        m150, m250, m50, m200 = (C.rolling(n).mean().values for n in (150, 250, 50, 200)); mom = np.r_[np.full(252, np.nan), c[252:] / c[:-252] - 1]
        TR = dict(s150=(c > m150, c < m150), s250=(c > m250, c < m250), mom=(mom > 0, mom < 0), cross=(m50 > m200, m50 < m200))
        V = pd.Series(v); rv = pd.Series(I["sd20"])
        PN = dict(v10=v > 1.05 * V.rolling(10).mean().values, v20=v > 1.10 * V.rolling(20).mean().values, p80=rank(v, 252) > .8, p90=rank(v, 252) > .9, rv80=rank(I["sd20"], 252) > .8)
        m10 = C.rolling(10).mean().values; ph, pl = np.r_[np.nan, h[:-1]], np.r_[np.nan, l[:-1]]; z = np.zeros(len(c), bool)
        EX = dict(sma10=(c > m10, c < m10, mh), brk=(c > ph, c < pl, mh), r65=(r2 > 65, r2 < 35, mh), r455=(r4 > 55, r4 < 45, mh), two=(run >= 2, run <= -2, mh), h2=(z, z, 2), h4=(z, z, 4), h7=(z, z, 7))
    return I, lo, hi, TR, PN, EX


def build_rules(lo, hi, TR, PN, EX, k):
    z = np.zeros(len(k), bool)
    A = [((o, t, x), lo[o] & TR[t][0] & k, EX[x][0], hi[o] & TR[t][1] & k, EX[x][1], EX[x][2]) for o in lo for t in TR for x in EX]
    B = [((o, p, x), lo[o] & PN[p] & k, EX[x][0], z, z, EX[x][2]) for o in lo for p in PN for x in EX]
    return A, B


def evaluate(a, b, sd, r, idx, w=1.23):
    cd = caldays(idx); h, p, dq = account(target(a, b, sd, w=w), r, cd, rel="max"); q = stats(p); q["pf"] = pf(statement(h, dq, r, inc_fund=True, cd=cd)); q["expo"] = np.abs(h).mean()
    return q, p


def line(q):
    return "S %.3f 年化 %.1f%% 回撤 %.1f%% MAR %.2f 對帳單PF %.2f 平均|部位| %.1f%%" % (q["S"], q["ann"] * 100, q["dd"] * 100, q["mar"], q["pf"], q["expo"] * 100)


if __name__ == "__main__":
    mode = sys.argv[1]; core(); allp = []
    for nm in ("I", "II"):
        d = V2 = None
        import vg10_core2 as V2
        d = V2._cache[nm]
        if mode == "clean":
            keep = {"rsi5", "rsi10", "ibs10", "ibs20", "3d", "hl10"}
            ia = [i for i, q in enumerate(d["names"][:144]) if q[0] in keep and q[1] == "200"]; ib = [i for i, q in enumerate(d["names"][144:]) if q[0] in keep]
            a, b = d["pa"][:, ia].mean(1), d["pb"][:, ib].mean(1); q, p = evaluate(a, b, d["sd"], d["r"], d["idx"]); print(nm, "乾淨版 A %d 條 B %d 條" % (len(ia), len(ib)), line(q))
        else:
            s, v, r, k = data(nm); mh = int(sys.argv[2]) if len(sys.argv) > 2 else 10
            I, lo, hi, TR, PN, EX = my_defs(s, v, mh); A, B = build_rules(lo, hi, TR, PN, EX, k if nm == "I" else np.ones(len(k), bool))
            pa, pb = run_rules(A, True, False)[k], run_rules(B, True, False)[k]; r = np.nan_to_num(r[k]); sd = I["sd20"][k]; idx = s.index[k]
            a, b = pa.mean(1), pb.mean(1); q, p = evaluate(a, b, sd, r, idx); print(nm, "我的定義 A %d 條 B %d 條" % (len(A), len(B)), line(q))
            for n, (x, y) in dict(只A=(a, 0 * b), 只B=(0 * a, b)).items():
                print("    ", n, line(evaluate(x, y, sd, r, idx)[0]))
            pq = np.corrcoef(p, core()[0 if nm == "I" else 1].pnl)[0, 1]; print("     和文件策略日損益相關 %.2f" % pq)
            sa, sb = (evaluate(*z, sd, r, idx)[1].std() for z in ((a, 0 * b), (0 * a, b))); q2, _ = evaluate(a, b, sd, r, idx, w=sa / sb); print("     風險相等倍數 %.2f →" % (sa / sb), line(q2))
            rng = np.random.default_rng(5); names_a, names_b = [x[0] for x in A], [x[0] for x in B]; S = []
            for _ in range(200):
                O = set(rng.choice(list(lo), 5, False)); T = set(rng.choice(list(TR), 2, False)); P = set(rng.choice(list(PN), 2, False)); X = set(rng.choice(list(EX), 4, False))
                ia = [i for i, n in enumerate(names_a) if n[0] in O and n[1] in T and n[2] in X]; ib = [i for i, n in enumerate(names_b) if n[0] in O and n[1] in P and n[2] in X]
                t = target(pa[:, ia].mean(1), pb[:, ib].mean(1), sd); x = np.zeros(len(t)); x[1:] = t[:-1] * r[1:] - np.maximum(t[:-1], 0) * .00039 * caldays(idx)[1:]; x -= .0007 * np.abs(np.diff(t, prepend=0)); S.append(stats(x)["S"])
            print("     每一維隨機抽一半定義 200 次的 S:10%% %.2f 中位 %.2f 90%% %.2f 最低 %.2f" % tuple(np.percentile(S, [10, 50, 90, 0])))
            by = {}
            for i, n in enumerate(names_a + names_b):
                fam = "A" if i < len(names_a) else "B"; x = (pa[:, i] if fam == "A" else pb[:, i - len(names_a)]).astype(float) * np.minimum(1, .02 / (3 * sd)); y = np.zeros(len(x)); y[1:] = x[:-1] * r[1:] - np.maximum(x[:-1], 0) * .00039 * caldays(idx)[1:]; y -= .0007 * np.abs(np.diff(x, prepend=0))
                for g in n:
                    by.setdefault((fam, g), []).append(stats(y)["S"] if y.std() > 0 else np.nan)
            print("     單一規則 S 中位(各維):", " ".join("%s:%s %.2f" % (f, g, np.nanmedian(z)) for (f, g), z in by.items()))
        allp.append(pd.Series(p))
    q = stats(pd.concat(allp)); print("合計 S %.3f 年化 %.1f%% 回撤 %.1f%% MAR %.2f" % (q["S"], q["ann"] * 100, q["dd"] * 100, q["mar"]))
