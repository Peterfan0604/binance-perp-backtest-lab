# -*- coding: utf-8 -*-
import os, sys
from vg9_fast import *

x = yf("SOXX").c; EDGE = .25


def mine(c):
    c = np.asarray(c, float); p0 = c[-1]; g = np.diff(c); au = ad = 0.0
    for i, d in enumerate(g):
        u, w = max(d, 0), max(-d, 0); au, ad = (u, w) if i == 0 else ((au + u) / 2, (ad + w) / 2)
    line = c[-199:].sum() / 199; lo, hi = p0 * (1 - EDGE), p0 * (1 + EDGE); o = {}
    t = p0 + ad - 19 * au; t = min(t, p0) if au > 0 else p0; a, b = max(line, lo), min(t, hi); o["C多"] = (b, a) if b > a else None
    t = p0 - au + 19 * ad; t = max(t, p0) if ad > 0 else p0; a, b = max(t, lo), min(line, hi); o["C空"] = (a, b) if b > a else None
    r19 = np.diff(np.log(c[-20:])); z = lambda p: np.log(p / c[-3]) / (np.std(np.concatenate([r19, [np.log(p / p0)]]), ddof=1) * np.sqrt(3))
    q = np.linspace(lo, hi, 200001); v = np.log(q / c[-3]); s1, s2, l = r19.sum(), (r19 ** 2).sum(), np.log(q / p0); sd = np.sqrt((s2 + l * l - (s1 + l) ** 2 / 20) / 19); zz = v / (sd * np.sqrt(3))
    m = (zz < -1.25) & (q > line); o["R多"] = (q[m].max(), q[m].min()) if m.any() else None; m = (zz > 1.25) & (q < line); o["R空"] = (q[m].min(), q[m].max()) if m.any() else None
    o["出場"] = c[-4:].mean(); o["SMA200"] = c[-200:].mean(); return o


print("今天(到 %s):" % x.index[-1].date(), {k: (tuple(np.round(v, 2)) if isinstance(v, tuple) else v if v is None else round(float(v), 2)) for k, v in mine(x.to_numpy()).items()}); print("最近 5 個收盤:", x.iloc[-5:].round(2).to_dict())
D = x.index.to_numpy().astype("datetime64[D]"); f = feats_f(x.to_numpy()); E, Z, ud = prep(f)
for nm, k in (("C", C), ("R", R)):
    for s, w in ((1, 0), (-1, 1)):
        e, z = E[k[:2]][w], Z[k[2]]; I, J = leg(e, z[0][w], 10, len(x), 0, False); last = e[e > (J[-1] if len(J) else -1)]; last = last if len(last) else e[e >= (J[-1] if len(J) else 0)]
        nx = [i for i in e if i >= (J[-1] if len(J) else 0) and not (len(I) and i == I[-1])]
        if nx: print("  %s %s未平倉:%s 進(%.2f),已 %d 個交易日" % (nm, "多" if s > 0 else "空", x.index[nx[0]].date(), x.iloc[nx[0]], len(x) - 1 - nx[0]))
sys.path.insert(0, ROOT); os.chdir(ROOT); import soxl_lab4 as G4
NT, NH = int(sys.argv[1]), int(sys.argv[2]); rg = np.random.default_rng(int(sys.argv[3])); T = np.sort(rg.choice(np.arange(2300, len(x) - 1), NT, replace=False)); worst = 0; bad = []; n = dict.fromkeys(("C多", "C空", "R多", "R空"), 0); act = 0
for i in T:
    c = x.iloc[:i + 1]; a, b = mine(c.to_numpy()), G4.levels(c)
    if abs(a["出場"] - b["exit"]) > 1e-9: bad.append((i, "出場線"))
    for k in n:
        u, v = a[k], b[k]; v = None if v[0] is None else v; stepw = c.iloc[-1] * .0005
        if (u is None) != (v is None):
            if u is not None and abs(u[0] - u[1]) < 2 * stepw: continue
            bad.append((str(x.index[i].date()), k, u, v)); continue
        if u is None: continue
        n[k] += 1; e = max(abs(u[0] - v[0]), abs(u[1] - v[1])) / stepw; worst = max(worst, e)
        if e > 1.01: bad.append((str(x.index[i].date()), k, u, v))
    p = x.iloc[i + 1]
    for k, (nm, w) in {"C多": ("rsi5", 0), "C空": ("rsi5", 1), "R多": ("z3", 0), "R空": ("z3", 1)}.items():
        real = (i + 1) in set(E[(nm, "200")][w].tolist()); u = a[k]; pred = u is not None and (min(u) <= p <= max(u)); act += real; bad += [(str(x.index[i + 1].date()), k, "隔天實際", real, "預測", pred)] if real != pred and abs(p / x.iloc[i] - 1) < EDGE else []
print("歷史 %d 天:有觸發價的次數" % NT, n, ";和被驗程式的差最大 %.2f 格(1 格 = 0.05%%);隔天真的觸發 %d 次;不一致:" % (worst, act), bad[:6])
full = {}
for nm, k in (("C", C), ("R", R)):
    P = [None] * len(x)
    for s, w in ((1, 0), (-1, 1)):
        I, J = leg(E[k[:2]][w], Z[k[2]][0][w], 10, len(x), 0, True)
        for i, j in zip(I, J):
            for t in range(i, j): P[t] = (s, i)
        if len(J) and J[-1] == len(x) - 1: P[len(x) - 1] = (s, I[-1])
        for i in E[k[:2]][w]:
            if P[i] is None: P[i] = (s, i)
    full[nm] = P
err = 0; tot = 0; ex = []
for t in list(rg.choice(np.arange(2300, len(x)), NH, replace=False)) + [len(x) - 1]:
    h = G4.holding(x.iloc[:t + 1])
    for nm in "CR":
        a = full[nm][t]; b = h.get(nm); tot += a is not None; same = (a is None and b is None) or (a is not None and b is not None and b[0] == a[0] and b[1] == x.index[a[1]] and b[3] == t - a[1]); err += not same
        if not same: ex.append((str(x.index[t].date()), nm, a, b))
print("虛擬部位 %d 天 × 2 規則(其中有部位 %d):不一致 %d" % (NH + 1, tot, err), ex[:4])
