# -*- coding: utf-8 -*-
import sys
from vg10_item3 import *

mode, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed)
ctx = {}
for nm in ("I", "II"):
    s, v, r, k = data(nm); c = s.close.values; C = pd.Series(c); lr = np.diff(np.log(c), prepend=np.nan); sd = pd.Series(lr).rolling(20).std().values
    I = indicators(s, v, zwin=20); m20, s20 = C.rolling(20).mean().values, C.rolling(20).std(ddof=0).values
    ctx[nm] = dict(c=c, C=C, v=v, V=pd.Series(v), sd=sd, k=k, kk=k if nm == "I" else np.ones(len(k), bool), r=np.nan_to_num(r[k]), idx=s.index[k], I=I, rsi={q: wilder_rsi(c, q) for q in (2, 3, 4, 5)}, pb=(c - (m20 - 2 * s20)) / (4 * s20),
                   rank=rank(v, 252), sma={})


def sma(x, q):
    if q not in x["sma"]:
        x["sma"][q] = x["C"].rolling(q).mean().values
    return x["sma"][q]


def draw():
    P = []
    for fam, m in (("A", 144), ("B", 216)):
        for _ in range(m):
            t = rng.choice(["rsi", "ibs", "z", "run", "hl", "pb"]); o = dict(rsi=(rng.integers(2, 6), rng.uniform(5, 30)), ibs=(rng.uniform(.05, .3),), z=(rng.choice([2, 3, 4, 5, 7, 10]), rng.uniform(.75, 2)), run=(rng.integers(2, 5),), hl=(rng.integers(5, 31),), pb=(rng.uniform(-.1, .2),))[t]
            tr = (int(rng.integers(100, 301)), int(rng.integers(20, 81)) if rng.random() < .5 else 0)
            q = rng.random(); pn = ("abs", rng.uniform(18, 32)) if mode == "abs" or q < 1 / 3 else ("rel", (int(rng.choice([10, 20, 50])), rng.uniform(1.0, 1.2))) if q < 2 / 3 else ("pct", rng.uniform(.6, .95))
            e = rng.choice(["sma", "rsi", "flip", "hold"]); ex = dict(sma=(int(rng.integers(3, 16)),), rsi=(rng.uniform(40, 75),), flip=(), hold=(int(rng.integers(1, 11)),))[e]
            P.append((fam, t, o, tr, pn, e, ex))
    return P


def conds(x, P):
    out = []; c, I = x["c"], x["I"]; z0 = np.zeros(len(c), bool)
    with np.errstate(invalid="ignore"):
        for fam, t, o, tr, pn, e, ex in P:
            if t == "rsi": q = x["rsi"][o[0]]; lo, hi = q < o[1], q > 100 - o[1]
            elif t == "ibs": lo, hi = I["ibs"] < o[0], I["ibs"] > 1 - o[0]
            elif t == "z":
                m = np.full(len(c), np.nan); m[o[0]:] = np.log(c[o[0]:] / c[:-o[0]]); q = m / (x["sd"] * o[0] ** .5); lo, hi = q < -o[1], q > o[1]
            elif t == "run": lo, hi = I["run"] <= -o[0], I["run"] >= o[0]
            elif t == "hl":
                key = ("mm", o[0])
                if key not in x["sma"]: x["sma"][key] = (x["C"].rolling(o[0]).min().values, x["C"].rolling(o[0]).max().values)
                lo, hi = c <= x["sma"][key][0], c >= x["sma"][key][1]
            else: lo, hi = x["pb"] < o[0], x["pb"] > 1 - o[0]
            mh = 10
            if e == "sma": m = sma(x, ex[0]); xl, xs = c > m, c < m
            elif e == "rsi": xl, xs = x["rsi"][2] > ex[0], x["rsi"][2] < 100 - ex[0]
            elif e == "flip": xl, xs = I["r1"] > 0, I["r1"] < 0
            else: xl = xs = z0; mh = ex[0]
            if fam == "A":
                m = sma(x, tr[0]); up, dn = c > m, c < m
                if tr[1]: m2 = sma(x, tr[1]); up, dn = up & (c < m2), dn & (c > m2)
                out.append((None, lo & up & x["kk"], xl, hi & dn & x["kk"], xs, mh))
            else:
                g = x["v"] > pn[1] if pn[0] == "abs" else x["v"] > pn[1][1] * x["V"].rolling(pn[1][0]).mean().values if pn[0] == "rel" else x["rank"] > pn[1]
                out.append((None, lo & g & x["kk"], xl, z0, z0, mh))
    return out


rows = []
for j in range(n):
    P = draw(); rec = []; al = []
    for nm in ("I", "II"):
        x = ctx[nm]; R = run_rules(conds(x, P), True, False)[x["k"]]; q, p = evaluate(R[:, :144].mean(1), R[:, 144:].mean(1), x["sd"][x["k"]], x["r"], x["idx"]); rec += [q["S"], q["mar"], q["pf"]]; al.append(p)
    q = stats(np.concatenate(al)); rows.append(rec + [q["S"], q["mar"]])
R = pd.DataFrame(rows, columns=["S1", "MAR1", "PF1", "S2", "MAR2", "PF2", "S", "MAR"]); print(mode, "隨機參數", n, "組"); print(R.quantile([0, .1, .5, .9, 1]).round(2).to_string())
R.to_csv("C:/Users/peter/.claude/jobs/4cc411d4/tmp/verify3/rand_%s_%d.csv" % (mode, seed), index=False)
