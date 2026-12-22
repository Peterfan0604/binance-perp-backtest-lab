import json
import os
import sys

import numpy as np
import pandas as pd

import qr_data
import soxl_lab as L
import soxl_lab3 as G

OUT, COST, STRESS = G.OUT, L.COST["base"], L.COST["stress"]
MH = 10
OSC = {"rsi5": (lambda f: f.rsi2 < 5, lambda f: f.rsi2 > 95), "rsi10": (lambda f: f.rsi2 < 10, lambda f: f.rsi2 > 90),
       "ibs10": (lambda f: f.ibs < .1, lambda f: f.ibs > .9), "ibs20": (lambda f: f.ibs < .2, lambda f: f.ibs > .8),
       "z3": (lambda f: f.z3 < -1.25, lambda f: f.z3 > 1.25), "z5": (lambda f: f.z5 < -1.5, lambda f: f.z5 > 1.5),
       "3d": (lambda f: f.run <= -3, lambda f: f.run >= 3), "hl10": (lambda f: f.c <= f.ll10, lambda f: f.c >= f.hh10), "hl20": (lambda f: f.c <= f.ll20, lambda f: f.c >= f.hh20)}
TREND = {"200": (lambda f: f.c > f.sma200, lambda f: f.c < f.sma200),
         "200&50": (lambda f: (f.c > f.sma200) & (f.c < f.sma50), lambda f: (f.c < f.sma200) & (f.c > f.sma50))}
EXIT = {"sma5": (lambda f: f.c > f.sma5, lambda f: f.c < f.sma5, MH), "rsi50": (lambda f: f.rsi2 > 50, lambda f: f.rsi2 < 50, MH),
        "rsi70": (lambda f: f.rsi2 > 70, lambda f: f.rsi2 < 30, MH), "flip": (lambda f: f.r1 > 0, lambda f: f.r1 < 0, MH),
        "h1": (None, None, 1), "h3": (None, None, 3), "h5": (None, None, 5), "h10": (None, None, 10)}
FAMILY = [(o, t, x) for o in OSC for t in TREND for x in EXIT]
PURE = [k for k in FAMILY if k[0] in ("rsi5", "rsi10", "ibs10", "ibs20", "3d", "hl10") and k[1] == "200"]
C, R = ("rsi5", "200", "sma5"), ("z3", "200", "sma5")
ERAS = [(1994, 1999), (2000, 2003), (2004, 2007), (2008, 2010), (2011, 2014), (2015, 2019), (2020, 2022), (2023, 2026)]


def more(f):
    r = np.log(f.c).diff(); s = np.sign(r)
    f["r1"], f["sma50"] = r, f.c.rolling(50).mean()
    f["z5"] = np.log(f.c / f.c.shift(5)) / (r.rolling(20).std() * 5 ** .5)
    f["run"] = s.groupby((s != s.shift()).cumsum()).cumsum()
    for n in (10, 20):
        f[f"hh{n}"], f[f"ll{n}"] = f.c.rolling(n).max(), f.c.rolling(n).min()
    return f


def build(under, lev, a, b):
    x = G.cut(G.rd(under), "1900", b); f = more(G.feats(x.open, x.high, x.low, x.close, x.close * np.nan))
    if lev is None:
        f = G.with_px(f, G.synth3(f.c, G.rd("^IRX").close.reindex(x.index, method="ffill").fillna(0) / 100))
    else:
        f = f.join(G.rd(lev)[["close", "low", "open", "high"]].set_axis(["yc", "yl", "yo", "yh"], axis=1), how="inner"); f = G.with_px(f, f.yc, f.yl, f.yo, hi=f.yh)
    return G.cut(f, a, b)


def frames():
    return [build("^SOX", None, *G.SEALED), build("SOXX", "SOXL", *G.SEEN)]


def legs(f, key):
    o, t, x = key; e = EXIT[x]
    return [(s, OSC[o][q](f) & TREND[t][q](f), e[q](f) if e[q] else None, e[2]) for q, s in enumerate((1, -1))]


def fast(f, enter, leave, mh, side):
    n = len(f); e = np.flatnonzero(enter.fillna(False).to_numpy(bool)[:n - 1]); x = np.flatnonzero(leave.fillna(False).to_numpy(bool)) if leave is not None else np.array([], int)
    I, J, i = [], [], 0
    while True:
        k = np.searchsorted(e, i)
        if k == len(e):
            return np.array(I, int), np.array(J, int)
        i = e[k]; q = np.searchsorted(x, i, "right"); j = min(x[q] if q < len(x) else n - 1, i + mh, n - 1)
        if j <= i:
            raise RuntimeError("出場沒有往後移(會無窮迴圈)")
        I.append(i); J.append(j); i = j


def book(fr, key, shift=None):
    out, off = [], 0
    for k, f in enumerate(fr):
        px = f.px.to_numpy(float); day = f.index.to_numpy()
        for s, e, x, mh in legs(f, key):
            I, J = fast(f, e, x, mh, s)
            if shift is not None:
                a = (I + shift[k]) % len(f); ok = a + J - I < len(f); I, J = a[ok], (a + J - I)[ok]
            d = (day[J] - day[I]).astype("timedelta64[D]").astype(int); g = s * (px[J] / px[I] - 1); u = G.FUND_DAY * d * (s > 0)
            out.append(pd.DataFrame(dict(i=I + off, day=day[I], out=day[J], side=s, hold=J - I, gross=g, fund=u, net=g - u - COST)))
        off += len(f)
    return pd.concat(out).sort_values(["i", "side"], kind="stable").reset_index(drop=True)


def ci(v, reps=10000, seed=5):
    v = np.asarray(v, float); x = v[np.random.default_rng(seed).integers(0, len(v), (reps, len(v)))]
    g = np.clip(x, 0, None).sum(1) / np.maximum(-np.clip(x, None, 0).sum(1), 1e-12)
    return dict(lo=float(np.quantile(g, .025)), hi=float(np.quantile(g, .975)), p_ge2=float((g >= 2).mean()), p_gt1=float((g > 1).mean()))


def pools(f):
    return [(s, np.flatnonzero(TREND["200"][q](f).fillna(False).to_numpy(bool)[:len(f) - MH])) for q, s in enumerate((1, -1))]


def timing_null(f, key, tr, reps=3000, seed=7):
    px, day = f.px.to_numpy(float), f.index.to_numpy(); rng = np.random.default_rng(seed); real, v = L.pf(tr.net), []
    legs_ = [(s, q, tr.hold[tr.side == s].to_numpy()) for s, q in pools(f)]
    for _ in range(reps):
        w = []
        for s, pool, h in legs_:
            if len(h):
                a = rng.choice(pool, len(h)); b = a + rng.permutation(h); d = (day[b] - day[a]).astype("timedelta64[D]").astype(int)
                w.append(s * (px[b] / px[a] - 1) - G.FUND_DAY * d * (s > 0) - COST)
        v.append(L.pf(np.concatenate(w)))
    return float((1 + np.sum(np.array(v) >= real)) / (1 + reps)), float(np.median(v))


def t_of(v):
    v = np.asarray(v, float); return float(v.mean() / v.std() * len(v) ** .5) if len(v) > 1 and v.std() > 0 else 0.


def summary(tr):
    v = tr.net; q = lambda s: tr.net[tr.side == s]
    return dict(n=len(v), pf=L.pf(v), stress=L.pf(v - (STRESS - COST)), mean=float(v.mean()), t=t_of(v), win=float((v > 0).mean()), worst=float(v.min()), pf_trim=L.pf(np.sort(v)[:-max(1, int(np.ceil(.05 * len(v))))]),
                long=[L.pf(q(1)), int(len(q(1)))], short=[L.pf(q(-1)), int(len(q(-1)))], **ci(v))


def show(n, s):
    print(f"  {n:26s} n={s['n']:3d} PF={s['pf']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}] 壓力={s['stress']:.2f} P(PF≥2)={s['p_ge2']:.0%} t={s['t']:+.1f} 勝率={s['win']:.0%} 每筆={s['mean']:+.2%} 最差={s['worst']:+.0%} "
          f"去頂5%={s['pf_trim']:.2f} 多={s['long'][0]:.2f}(n{s['long'][1]}) 空={s['short'][0]:.2f}(n{s['short'][1]})")


def walk(books, day, start=2003, top=1, metric="t"):
    yr = day.astype("datetime64[Y]").astype(int) + 1970; out, picks = [], []
    B = [(k, b.i.to_numpy(), b.net.to_numpy(), b) for k, b in books.items()]
    for y in range(start, int(yr[-1]) + 1):
        lim = np.searchsorted(day, np.datetime64(f"{y}-01-01")) - 15; sc = []
        for n, (k, i, v, b) in enumerate(B):
            w = v[i < lim]
            if len(w) >= 30:
                h = len(w) // 2; sc.append((t_of(w) if metric == "t" else min(L.pf(w[:h]), L.pf(w[h:])) if t_of(w) > 1.5 else -1., n))
        sc.sort(reverse=True); picks.append((y, "/".join(B[sc[0][1]][0])))
        out += [B[n][3][yr[B[n][1]] == y].assign(rule="/".join(B[n][0])) for _, n in sc[:top]]
    return pd.concat(out, ignore_index=True), picks


def wf_stats(o):
    d = o.groupby("i").net.mean(); return dict(n=len(o), pf=L.pf(o.net), days=len(d), pf_day=L.pf(d), t_day=t_of(d))


SETUPS = [("t", 1), ("t", 5), ("minpf", 1), ("minpf", 5), ("t", 10 ** 6)]


def null_world(seed):
    fr = frames(); day = np.concatenate([f.index.to_numpy() for f in fr]).astype("datetime64[D]"); rng = np.random.default_rng(seed)
    sh = [int(rng.integers(60, len(f) - 60)) for f in fr]; B = {k: book(fr, k, sh) for k in FAMILY}
    return [z for m, k in SETUPS for w in [wf_stats(walk(B, day, top=k, metric=m)[0])] for z in (w["pf"], w["t_day"])]


def wf(worlds=40, seed=1):
    fr = frames(); day = np.concatenate([f.index.to_numpy() for f in fr]).astype("datetime64[D]"); res = {}
    real = {k: book(fr, k) for k in FAMILY}
    for m, k in SETUPS:
        o, p = walk(real, day, top=k, metric=m); s = wf_stats(o); new = o.day >= pd.Timestamp(G.SEEN[0])
        s.update(ci=ci(o.net) if k == 1 else None, stress=L.pf(o.net - (STRESS - COST)), picks=p,
                 split={f"{a}{b}": [L.pf(q), int(len(q))] for a, sd in (("多", 1), ("空", -1)) for b, z in (("03–10", ~new), ("10–26", new)) for q in [o.net[(o.side == sd) & z]]})
        res[f"{m}/{k if k < 1000 else '全部'}"] = s; print(f"  {m:6s} 前 {k if k < 1000 else len(FAMILY):3d} 條: 樣本外 n={s['n']} PF={s['pf']:.2f} 壓力={s['stress']:.2f}|按日 {s['days']} 天 PF={s['pf_day']:.2f} t={s['t_day']:+.1f}|" + " ".join(f"{a}={v[0]:.2f}(n{v[1]})" for a, v in s["split"].items()))
        if k == 1:
            c = s["ci"]; print(f"         95% [{c['lo']:.2f}, {c['hi']:.2f}] P(PF≥2)={c['p_ge2']:.0%}  逐年挑中:", " ".join(f"{y % 100:02d}:{q}" for y, q in p))
            o.to_csv(os.path.join(OUT, f"g9d_wf_{m}.csv"), index=False, lineterminator="\n")
    o, _ = walk({k: real[k] for k in PURE}, day); s = wf_stats(o); res["只用文獻常見規則(t/1)"] = s; print(f"  只用文獻常見的 {len(PURE)} 條、挑 1 條: n={s['n']} PF={s['pf']:.2f} t={s['t_day']:+.1f}")
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        nul = np.array(list(ex.map(null_world, range(seed * 1000, seed * 1000 + worlds))))
    for q, (m, k) in enumerate(SETUPS):
        s = res[f"{m}/{k if k < 1000 else '全部'}"]; a, b = nul[:, 2 * q], nul[:, 2 * q + 1]
        s["null"] = dict(worlds=len(a), pf_median=float(np.median(a)), pf_max=float(a.max()), t_max=float(b.max()), p_pf=float((1 + (a >= s["pf"]).sum()) / (1 + len(a))), p_t=float((1 + (b >= s["t_day"]).sum()) / (1 + len(b))))
        print(f"  假世界 {m}/{k if k < 1000 else '全部'}: PF 中位 {np.median(a):.2f} 最高 {a.max():.2f};t 最高 {b.max():+.1f} → p(PF)={s['null']['p_pf']:.3f} p(t)={s['null']['p_t']:.3f}")
    save("g9d_walkforward.json", res)


def save(n, d):
    with open(os.path.join(OUT, n), "w", encoding="utf-8", newline="\n") as q:
        json.dump(d, q, ensure_ascii=False, indent=1, default=float)


def equity(tr, q):
    e = np.concatenate([[1.], np.cumprod(1 + q * tr.sort_values("out").net.to_numpy())]); y = (tr.out.max() - tr.day.min()).days / 365.25
    return float(e[-1] ** (1 / y) - 1), float((1 - e / np.maximum.accumulate(e)).max())


def run():
    fr = frames(); res = {}; seg = ("1994–2010 合成三倍", "2010–2026 SOXL")
    for nm, key in (("C 公開規則", C), ("R 掃描後挑的", R)):
        b = book(fr, key); parts = [b[b.i < len(fr[0])], b[b.i >= len(fr[0])]]; res[nm] = {}; print(f"== {nm} {'/'.join(key)}")
        for s, f, t in zip(seg, fr, parts):
            r = summary(t); r["timing_p"], r["timing_null_pf"] = timing_null(f, key, t); res[nm][s] = r; show(s, r); print(f"      時機對照 p={r['timing_p']:.4f}(隨機進場 PF 中位 {r['timing_null_pf']:.2f})")
        r = summary(b); res[nm]["合計"] = r; show("32 年合計", r); y = b.day.dt.year
        er = {f"{a}–{z}": {s: [L.pf(q), int(len(q))] for s, sd in (("多", 1), ("空", -1)) for q in [b.net[(y >= a) & (y <= z) & (b.side == sd)]]} for a, z in ERAS}; res[nm]["分期"] = er
        print("      分期(多 / 空):", "  ".join(f"{k}: {v['多'][0]:.1f}({v['多'][1]}) / {v['空'][0]:.1f}({v['空'][1]})" for k, v in er.items()))
        yy = {int(a): [L.pf(g), int(len(g))] for a, g in b.net.groupby(y)}; res[nm]["逐年"] = yy; print("      逐年 PF > 1:", sum(v[0] > 1 for v in yy.values()), "/", len(yy), "年;< 1 的年份:", " ".join(f"{a}:{v[0]:.2f}({v[1]})" for a, v in yy.items() if v[0] <= 1))
        eq = {f"{q:.0%}": [equity(t, q) for t in parts] for q in (.25, .5, 1.)}; res[nm]["資金曲線"] = eq
        print("      每筆名目佔權益 → 年化 / 最大回撤(1994–2010 | 2010–2026):", "  ".join(f"{k}: {a[0]:+.0%}/{a[1]:.0%} | {z[0]:+.0%}/{z[1]:.0%}" for k, (a, z) in eq.items()))
        b.to_csv(os.path.join(OUT, f"g9d_trades_{nm[0]}.csv"), index=False, lineterminator="\n")
    print("-- C 的敏感度(只報告):PF 1994–2010(n) / 2010–2026(n)"); sen = {}

    def two(n, fn):
        q = [fn(f) for f in fr]; sen[n] = [[L.pf(v), int(len(v))] for v in q]; print(f"  {n:22s} {L.pf(q[0]):.2f}({len(q[0])}) / {L.pf(q[1]):.2f}({len(q[1])})")

    def by_sim(f, key=C, **kw):
        return np.concatenate([L.net(t, "base") for s, e, x, mh in legs(f, key) for t in [G.sim(f, e, x if x is not None else f.c < 0, maxhold=mh, side=s, **kw)] if len(t)])
    for n, k in (("RSI2 10 / 90", ("rsi10", "200", "sma5")), ("出場 RSI2 穿越 50", ("rsi5", "200", "rsi50")), ("出場 首個反向日", ("rsi5", "200", "flip")), ("加 SMA50 另一側", ("rsi5", "200&50", "sma5"))):
        two(n, lambda f: by_sim(f, k))
    two("晚一天進出", lambda f: by_sim(f, lag=1))
    for s in (.15, .2, .25, .3):
        two(f"盤中停損 -{s:.0%}", lambda f: by_sim(f, stop=s))
    f = fr[1]; o, p = f.px_op.to_numpy(), f.px.to_numpy()
    for n, a, z in (("隔日開盤進、收盤出", 1, 0), ("隔日開盤進出", 1, 1)):
        v = np.concatenate([s * ((o[np.minimum(J + 1, len(p) - 1)] if z else p[J]) / o[I + a] - 1) - G.FUND_DAY * (f.index[J] - f.index[I]).days.to_numpy() * (s > 0) - COST for s, e, x, mh in legs(f, C) for I, J in [fast(f, e, x, mh, s)]])
        sen[n] = [None, [L.pf(v), int(len(v))]]; print(f"  {n:22s} —(^SOX 早年沒有真開盤價) / {L.pf(v):.2f}({len(v)})")
    res["C 敏感度"] = sen; save("g9d_results.json", res)


def variant(f, close, osc, thr, ma, ex):
    sm = lambda n: close.rolling(n).mean().reindex(f.index); t, x = sm(ma), sm(ex); lo, hi = (f.rsi2 < thr, f.rsi2 > 100 - thr) if osc == "rsi" else (f.z3 < -thr, f.z3 > thr)
    return pnl(f, [(1, (f.c > t) & lo, f.c > x, MH), (-1, (f.c < t) & hi, f.c < x, MH)])


def pnl(f, lg, px=None):
    px, out = f.px.to_numpy(float) if px is None else px, []
    for s, e, x, mh in lg:
        I, J = fast(f, e, x, mh, s); out.append(s * (px[J] / px[I] - 1) - G.FUND_DAY * (f.index[J] - f.index[I]).days.to_numpy() * (s > 0) - COST)
    return np.concatenate(out)


def seen(close):
    c0 = close.to_numpy(float); s = pd.Series(c0); d = s.diff(); u, v = (q.ewm(alpha=.5, adjust=False).mean().shift(1).to_numpy() for q in (d.clip(lower=0), -d.clip(upper=0)))
    lr = np.log(s).diff(); a19, q19 = lr.rolling(19).sum().shift(1).to_numpy(), (lr ** 2).rolling(19).sum().shift(1).to_numpy(); s4, s199 = s.rolling(4).sum().shift(1).to_numpy(), s.rolling(199).sum().shift(1).to_numpy()
    prior = (s.shift(1).to_numpy(), s.shift(3).to_numpy(), u, v, a19, q19, s4, s199)

    def g(c, k=slice(None)):
        p1, p3, u, v, a19, q19, s4, s199 = (z[k] for z in prior)
        up, dn = .5 * np.clip(c - p1, 0, None) + .5 * u, .5 * np.clip(p1 - c, 0, None) + .5 * v; x = np.log(c / p1)
        return pd.DataFrame(dict(c=c, rsi2=100 - 100 / (1 + up / np.maximum(dn, 1e-12)), sma5=(s4 + c) / 5, sma200=(s199 + c) / 200, z3=np.log(c / p3) / np.sqrt(3 * (q19 + x * x - (a19 + x) ** 2 / 20) / 19)), index=close.index if isinstance(k, slice) else None)
    return g


def noisy(f, close, reps=300, seed=1, sd_sig=.0022, sd_fill=.0020):
    c0, look, loc, rng, out = close.to_numpy(float), seen(close), close.index.get_indexer(f.index), np.random.default_rng(seed), {"C": [], "R": []}
    for _ in range(reps):
        g = look(c0 * (1 + rng.normal(0, sd_sig, len(c0)))).iloc[loc]; px = f.px.to_numpy(float) * (1 + rng.normal(0, sd_fill, len(f)))
        for k, key in (("C", C), ("R", R)):
            out[k].append(L.pf(pnl(g, legs(g, key), px)))
    return {k: dict(median=float(np.median(v)), lo=float(np.quantile(v, .1)), hi=float(np.quantile(v, .9)), ge2=float(np.mean(np.array(v) >= 2))) for k, v in out.items()}


def drop_best(net):
    s = np.sort(net); return [L.pf(s[:-2]), L.pf(s[:-5])]


def stress():
    fr = frames(); full = [G.rd("^SOX").close, G.rd("SOXX").close]; seg = ("1994–2010", "2010–2026"); res = {}
    for nm, key, osc, thr, near in (("C", C, "rsi", 5, (4, 5, 6)), ("R", R, "z", 1.25, (1.1, 1.25, 1.4))):
        b = book(fr, key); x = b[b.i >= len(fr[0])]; y = x.day.dt.year; w = lambda m: [L.pf(x.net[m]), int(m.sum())]; r = res[nm] = {}
        r["2010 年後分期"] = {f"{a}–{z}": w((y >= a) & (y <= z)) for a, z in ((2010, 2014), (2015, 2019), (2020, 2026), (2015, 2026), (2018, 2026))}
        r["2015 年後多 / 空"] = [w((y >= 2015) & (x.side == q)) for q in (1, -1)]
        r["跌破 2 的額外來回成本"] = float(next((c for c in np.arange(0, .05, .0001) if L.pf(x.net - c) < 2), np.nan)); r["去掉最好 2 / 5 筆"] = drop_best(x.net)
        r["門檻"] = {str(t): L.pf(variant(fr[1], full[1], osc, t, 200, 5)) for t in ((3, 4, 4.5, 5, 5.5, 6, 7, 8, 10) if osc == "rsi" else (1, 1.1, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75))}
        r["出場均線"] = {str(e): L.pf(variant(fr[1], full[1], osc, thr, 200, e)) for e in (3, 4, 5, 6, 7, 8, 10)}
        r["緊鄰 27 格"] = {q: dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()), ge2=int((v >= 2).sum())) for q, f, c in zip(seg, fr, full) for v in [np.array([L.pf(variant(f, c, osc, t, m, e)) for t in near for m in (150, 200, 250) for e in (4, 5, 6)])]}
        r["盤中最大浮虧"] = {q: float(min(G.sim(f, e, z, maxhold=mh, side=sd).mae.min() for sd, e, z, mh in legs(f, key))) for q, f in zip(seg, fr)}
    for k, v in noisy(fr[1], full[1]).items():
        res[k]["15:59 執行誤差"] = v
    for nm, r in res.items():
        print(f"== {nm}"); [print(f"  {k}: " + json.dumps(v, ensure_ascii=False, default=lambda q: round(float(q), 4)) if not isinstance(v, float) else f"  {k}: {v:.2%}") for k, v in json.loads(json.dumps(res[nm]), parse_float=lambda q: round(float(q), 4)).items()]
    save("g9d_stress.json", res)


def est_soxx(prev_x, prev_l, p):
    return prev_x * (1 + (p / prev_l - 1) / 3)


def real_fund(d, t, fund, s):
    return [fund(d.t.iloc[i] / 1000, d.t.iloc[i + h] / 1000, s) for i, h in zip(t.row, t.hold)]


def perp():
    k = pd.read_pickle(os.path.join(G.DIR, "perp_SOXLUSDT_1m.pkl")); y, x = G.rd("SOXL").close, G.rd("SOXX").close
    ft, fr = np.loadtxt(os.path.join(G.DIR, "funding_SOXLUSDT.csv"), delimiter=",", skiprows=1, unpack=True); fund = L.fund_real(ft, fr)
    d = G.perp_days(k, {pd.Timestamp(q) for q in G.L2.half_days(pd.to_datetime(k.open_time.iloc[[0, -1]], unit="ms"))}); d = d[d.index.isin(y.index)]
    est = est_soxx(x.shift(1).reindex(d.index), y.shift(1).reindex(d.index), d.p)
    rows = []
    for t in d.index:
        h = pd.concat([x[x.index < t], pd.Series([est[t]], index=[t])]).iloc[-600:]; u = more(G.feats(h, h, h, h, h * np.nan)).iloc[-1]; rows.append(u)
    f = pd.DataFrame(rows, index=d.index).assign(px=d.before, px_lo=d.l, px_hi=d.h, px_op=np.nan); ref = more(G.feats(*[G.rd("SOXX")[c] for c in ("open", "high", "low", "close")], x * np.nan)).reindex(d.index); res = {}
    print(f"永續 {d.index[0].date()} ~ {d.index[-1].date()} 共 {len(d)} 日;SOXX 15:59 推估對官方收盤差 {(est / x.reindex(d.index) - 1).std():.2%}")
    for nm, key in (("C", C), ("R", R)):
        agree = [float((a[1] == b[1]).mean()) for a, b in zip(legs(f, key), legs(ref, key))]
        for lab, col in (("15:59", d.before), ("16:00", d.after)):
            T = []
            for s, e, z, mh in legs(f, key):
                t = G.sim(f.assign(px=col), e, z, maxhold=mh, side=s)
                if len(t):
                    t["fund"] = real_fund(d, t, fund, s); T.append(t)
            t = pd.concat(T).sort_values("day").assign(net=lambda q: L.net(q, "base")); res[f"{nm} {lab}"] = dict(n=len(t), pf=L.pf(t.net), total=float(t.net.sum()), agree=agree)
            print(f"  {nm} @{lab}: n={len(t)} PF={L.pf(t.net):.2f} 合計 {t.net.sum():+.1%} 訊號與官方收盤一致 多 {agree[0]:.1%} / 空 {agree[1]:.1%}")
            if lab == "15:59":
                print(t[["day", "out", "side", "hold", "gross", "fund", "net", "mae", "why"]].round(4).to_string(index=False)); t.to_csv(os.path.join(OUT, f"g9d_trades_perp_{nm}.csv"), index=False, lineterminator="\n")
    save("g9d_perp.json", res)


def external():
    res = {}
    for grp, names, lev in (("美股組(三倍)", G.US, 3), ("海外組(三倍)", G.INTL, 3), ("半導體個股(一倍)", G.CHIPS, 1)):
        rows, W = [], []
        for t in names:
            f = more(G.index_frame(t, "1960", G.SEEN[1], lev=lev)); f = G.cut(f, "1990-01-02", G.SEEN[1]); b = book([f], C); o = b.day < G.SEEN[0]; W.append(b)
            rows.append(dict(sym=t, n=len(b), pf=L.pf(b.net), old=L.pf(b.net[o]), new=L.pf(b.net[~o]), long=L.pf(b.net[b.side > 0]), short=L.pf(b.net[b.side < 0])))
        q = pd.DataFrame(rows); print(f"\n== {grp}\n" + q.round(2).to_string(index=False)); a = pd.concat(W); s = {}
        for n, m in (("1990 ~ 2010-03", a.day < G.SEEN[0]), ("2010-03 ~ 2026", a.day >= G.SEEN[0]), ("只做多", a.side > 0), ("只做空", a.side < 0)):
            v = a[m].groupby("day").net.mean(); s[n] = dict(days=len(v), mean=float(v.mean()), pf=L.pf(v), t=t_of(v)); print(f"  {n}: {len(v)} 個進場日 平均 {v.mean():+.2%} PF {L.pf(v):.2f} t={t_of(v):+.1f}")
        res[grp] = dict(rows=rows, tests=s, median=float(q.pf.median()))
    save("g9d_external.json", res)


def levels(close):
    p0 = close.iloc[-1]; g = p0 * (1 + np.arange(-.25, .2501, .0005)); u = seen(pd.Series(np.r_[close.iloc[-260:], p0]))(g, -1)
    hit = {nm + ("多" if s > 0 else "空"): g[e.to_numpy(bool)] for nm, key in (("C", C), ("R", R)) for s, e, _, _ in legs(u, key)}
    r = dict(last=float(p0), sma200=float(close.iloc[-200:].mean()), exit=float(close.iloc[-4:].mean()))
    r.update({k: ((float(v.max()), float(v.min())) if "多" in k else (float(v.min()), float(v.max()))) if len(v) else (None, None) for k, v in hit.items()})
    return r


def holding(close):
    f = more(G.feats(*[close] * 4, close * np.nan)); f.index = pd.to_datetime(f.index); out = {}
    for nm, key in (("C", C), ("R", R)):
        for s, e, x, mh in legs(f, key):
            if bool(e.iloc[-1]):
                out[nm] = (s, f.index[-1], float(f.c.iloc[-1]), 0)
            I, J = fast(f, e, x, mh, s)
            if len(I) and J[-1] == len(f) - 1 and not bool(x.iloc[-1]) and J[-1] - I[-1] < mh:
                out[nm] = (s, f.index[I[-1]], float(f.c.iloc[I[-1]]), int(J[-1] - I[-1]))
    return out


def close_hour(day):
    return 13 if day in G.L2.half_days([pd.Timestamp(day)]) else 16


def next_close(now):
    d = now.date()
    while d.weekday() > 4 or (d == now.date() and now.hour >= close_hour(d)):
        d = (pd.Timestamp(d) + pd.Timedelta(days=1)).date()
    return d, close_hour(d)


def signal():
    import time

    import soxl_fetch
    x = soxl_fetch.yahoo("SOXX", "1d", period1=int(time.time()) - 500 * 86400, period2=int(time.time())); day = L.ny(x.ts, "s").dt.date; now = pd.Timestamp.now(tz=L.NY)
    c = pd.Series(x.close.to_numpy(float), index=day)
    if c.index[-1] == now.date() and now.hour < close_hour(now.date()):
        print(f"今天盤中 SOXX {c.iloc[-1]:.2f}(還沒收盤,只當參考)"); c = c.iloc[:-1]
    r = levels(c); p = r["last"]; w = lambda v: f"{v:.2f}(SOXX {v / p - 1:+.1%}、SOXL 約 {3 * (v / p - 1):+.0%})"
    print(f"SOXX {c.index[-1]} 收盤 {p:.2f},SMA200 {r['sma200']:.2f} → 目前在{'上方,只可能做多' if p > r['sma200'] else '下方,只可能做空'}")
    d, h = next_close(now); print(f"下一個收盤的觸發價({d} 紐約 {h - 1}:59 判斷{',這天是半日市' if h == 13 else ''};遇休市順延):")
    for k, n in (("C多", "C 做多:收盤 ≤"), ("R多", "R 做多:收盤 ≤"), ("C空", "C 做空:收盤 ≥"), ("R空", "R 做空:收盤 ≥")):
        print(f"  {n} " + (w(r[k][0]) + f";有效範圍到 {r[k][1]:.2f}" if r[k][0] else "±25% 內不會觸發"))
    print(f"  已有部位的出場線:多單收盤 > {r['exit']:.2f}、空單收盤 < {r['exit']:.2f}(或滿 10 個交易日)")
    h = holding(c)
    for k in ("C", "R"):
        print(f"  {k} 照規則目前" + (f"持有{'多' if h[k][0] > 0 else '空'}單:{h[k][1].date()} 進場(SOXX {h[k][2]:.2f}),已 {h[k][3]} 個交易日" if k in h else "空手"))
    print("  注意:兩條都沒有通過 PF ≥ 2 的驗收(文件 §13),這裡只供觀察。")


def selftest():
    ok = []

    def chk(n, c):
        ok.append(bool(c)); print(("PASS " if c else "FAIL ") + n)
    rng = np.random.default_rng(4); w = more(G.world(rng, 2500)); same = True
    for key in FAMILY[::7] + [C, R]:
        for s, e, x, mh in legs(w, key):
            I, J = fast(w, e, x, mh, s); t = G.sim(w, e, x if x is not None else w.c < 0, maxhold=mh, side=s)
            same &= len(I) == len(t) and (I == t.row.to_numpy()).all() and (J - I == t.hold.to_numpy()).all()
    chk("快速版和 soxl_lab3.sim 逐筆相同(22 條規則 × 多空)", same)
    b = book([w], C); chk("C:多單都在 SMA200 上且 RSI2 < 5,空單都在下且 RSI2 > 95", len(b) > 20 and all((r.c > r.sma200 and r.rsi2 < 5) if s > 0 else (r.c < r.sma200 and r.rsi2 > 95) for r, s in zip(w.iloc[b.i].itertuples(), b.side)))
    chk("C:出場 = 之後第一個收盤穿越 SMA5(或滿 10 日)", all(h == MH or ((w.c.iloc[i + h] > w.sma5.iloc[i + h]) if s > 0 else (w.c.iloc[i + h] < w.sma5.iloc[i + h])) for i, h, s in zip(b.i, b.hold, b.side) if i + h < len(w) - 1))
    i, a = 700, w.c.to_numpy(); lg = np.diff(np.log(a)); u = v = 0.
    for k in range(1, i + 1):
        q = a[k] - a[k - 1]; u, v = (u + max(q, 0)) / 2, (v + max(-q, 0)) / 2
    sd = np.std(lg[i - 20:i], ddof=1); r = w.iloc[i]
    chk("指標手算:SMA5 / 50 / 200、RSI2 遞迴、z3 / z5、10 日高、20 日低", np.allclose([r.sma5, r.sma50, r.sma200, r.rsi2, r.z3, r.z5, r.hh10, r.ll20],
        [a[i - 4:i + 1].mean(), a[i - 49:i + 1].mean(), a[i - 199:i + 1].mean(), 100 - 100 / (1 + u / v), np.log(a[i] / a[i - 3]) / (sd * 3 ** .5), np.log(a[i] / a[i - 5]) / (sd * 5 ** .5), a[i - 9:i + 1].max(), a[i - 19:i + 1].min()], rtol=1e-9))
    spec = {"rsi5": ("rsi2<5", "rsi2>95"), "rsi10": ("rsi2<10", "rsi2>90"), "ibs10": ("ibs<.1", "ibs>.9"), "ibs20": ("ibs<.2", "ibs>.8"), "z3": ("z3<-1.25", "z3>1.25"), "z5": ("z5<-1.5", "z5>1.5"), "3d": ("run<=-3", "run>=3"),
            "hl10": ("c<=ll10", "c>=hh10"), "hl20": ("c<=ll20", "c>=hh20"), "200": ("c>sma200", "c<sma200"), "200&50": ("c>sma200 and c<sma50", "c<sma200 and c>sma50"),
            "sma5": ("c>sma5", "c<sma5"), "rsi50": ("rsi2>50", "rsi2<50"), "rsi70": ("rsi2>70", "rsi2<30"), "flip": ("r1>0", "r1<0")}; u = w.iloc[250:]
    chk("家族三張表逐條對照文字定義(9 訊號、2 趨勢、8 出場,多空各一),而且每條都真的會發生", set(OSC) | set(TREND) | {k for k in EXIT if EXIT[k][0]} == set(spec) and all((t[q](u) == u.eval(spec[k][q])).all() and t[q](u).any() for T in (OSC, TREND, EXIT) for k, t in T.items() if k in spec for q in (0, 1))
        and [EXIT[k][2] for k in ("sma5", "rsi50", "rsi70", "flip", "h1", "h3", "h5", "h10")] == [10, 10, 10, 10, 1, 3, 5, 10] and all(EXIT[k][0] is None and EXIT[k][1] is None for k in ("h1", "h3", "h5", "h10")))
    chk("兩段資料不重疊、封存段止於 SOXL 上市前一天", G.SEALED == ("1994-05-04", "2010-03-10") and G.SEEN[0] == "2010-03-11")
    z = pools(w); gap = (w.c - w.sma200).to_numpy(); chk("時機對照:多只抽 SMA200 上、空只抽下,且後面還有 10 天", all(len(i) > 100 and (np.sign(gap[i]) == s).all() and i.max() < len(w) - 10 for s, i in z) and [s for s, _ in z] == [1, -1])
    v = np.sin(np.arange(60) * 1.7) * .05 + .004; x = v[np.random.default_rng(5).integers(0, 60, (10000, 60))]; d = np.array([L.pf(q) for q in x]); q = ci(v)
    chk("95% 區間 = 重抽 PF 的 2.5 / 97.5 百分位;P(PF ≥ 2)", np.allclose([q["lo"], q["hi"]], np.percentile(d, [2.5, 97.5])) and abs(q["p_ge2"] - np.mean(d >= 2)) < 1e-12)
    ft = L.fund_real(np.array([50., 150.]) * 1000, np.array([.001, .002])); d, t = pd.DataFrame(dict(t=[0, 100000, 200000])), pd.DataFrame(dict(row=[0, 1], hold=[2, 1]))
    chk("永續推估:SOXL +3% → SOXX +1%;資金費率為正時多付、空收", abs(est_soxx(100., 50., 51.5) - 101) < 1e-12 and np.allclose(real_fund(d, t, ft, 1), [.003, .002]) and np.allclose(real_fund(d, t, ft, -1), [-.003, -.002]))
    chk("去掉最好 2 / 5 筆", np.allclose(drop_best([.01, .02, .03, .04, .5, .6, -.1, -.2]), [.1 / .3, .01 / .3]))
    now = lambda s: pd.Timestamp(s, tz=L.NY); day = lambda s: pd.Timestamp(s).date()
    chk("半日市:12-24 與感恩節隔天 13:00 收;收盤後看下一個平日", [next_close(now(s)) for s in ("2026-12-24 12:30", "2026-12-22 16:00", "2026-11-25 17:00", "2026-11-27 13:00", "2026-07-02 09:00")]
        == [(day("2026-12-24"), 13), (day("2026-12-23"), 16), (day("2026-11-26"), 16), (day("2026-11-30"), 16), (day("2026-07-02"), 16)] and close_hour(day("2026-11-27")) == 13)
    q = pd.DataFrame(dict(c=100., rsi2=[4.99, 5, 50, 95, 95.01] * 2, z3=[-1.26, -1.25, 0, 1.25, 1.26] * 2, sma200=[99.] * 5 + [101.] * 5)); m = [[z.tolist() for _, z, _, _ in legs(q.assign(sma5=100., sma50=100.), k)] for k in (C, R)]
    chk("進場門檻:多 < 5 / < −1.25 且在 SMA200 上、空 > 95 / > 1.25 且在下", all(k == [[True] + [False] * 9, [False] * 9 + [True]] for k in m))
    OSC["_"], TREND["_"], EXIT["_"] = (lambda f: f.e > 0, lambda f: f.e < 0), (lambda f: f.c > 0,) * 2, (lambda f: f.x > 0, lambda f: f.x < 0, MH)
    h = pd.DataFrame(dict(c=1., px=[100, 100, 110, 100, 90.], e=[0, 1, 0, -1, 0], x=[0, 1, 1, -1, -1]), index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"])); q = book([h], ("_", "_", "_"))
    h2 = pd.DataFrame(dict(c=1., px=100., e=[0, 1] + [0] * 18, x=0), index=pd.bdate_range("2020-01-01", periods=20)); k = [G.sim(w, *z[1:3], maxhold=10, side=z[0]) for z in legs(w, C)]; k = pd.concat(k).sort_values(["row", "side"], kind="stable")
    chk("損益手算:進場當天的出場訊號不算;多 100→110 跨 3 個日曆日、空 100→90,扣資金費與 0.14% 成本;沒有出場訊號時剛好抱 10 日;真規則與 sim 淨報酬逐筆相等", np.allclose(q.net, [.1 - 3 * .00039 - .0014, .1 - .0014]) and q.side.tolist() == [1, -1]
        and book([h2], ("_", "_", "_")).hold.tolist() == [10] and np.allclose(b.net, L.net(k, "base")) and b.i.tolist() == k.row.tolist())
    z = book([w], C, [37]); y = b.assign(i=(b.i + 37) % len(w)); y = y[y.i + y.hold < len(w)].sort_values(["i", "side"], kind="stable"); p = w.px.to_numpy()
    chk("假世界:同一批交易整體往後移 37 列,方向與持有不變、用移動後的價格算損益", z.i.tolist() == y.i.tolist() and z.hold.tolist() == y.hold.tolist() and np.allclose(z.gross, z.side * (p[z.i + z.hold] / p[z.i] - 1)))
    dd = pd.bdate_range("1990-01-01", "2001-12-31"); at = lambda ds, v: pd.DataFrame(dict(i=dd.searchsorted(ds), day=ds, net=v, side=1, hold=1)); ev = dd[::10]; alt = lambda a, z, n: np.where(np.arange(n) % 2, z, a)
    A = at(ev, alt(.02, -.015, len(ev))); B0 = at(ev, np.where(ev >= "2000-01-01", .5, alt(.02, -.019, len(ev)))); late = dd[dd < "1997-10-01"][::60][-29:].append(dd[(dd > "1997-12-15") & (dd < "1997-12-24")][:1]); D = at(late, .05 + np.arange(30) * 1e-5)
    o, pk = walk({("A", "", ""): A, ("B", "", ""): B0}, dd.to_numpy().astype("datetime64[D]"), start=1999); o2, pk2 = walk({("A", "", ""): A, ("D", "", ""): D}, dd.to_numpy().astype("datetime64[D]"), start=1998)
    yy = A.day.dt.year; chk("走查手算:2000 年起才變好的規則要到 2001 年才會被挑中;年初還沒出場的交易不能算;樣本外只算當年", [q[0] for _, q in pk] == ["A", "A", "B"] and pk2[0][1][0] == "A"
        and o.net.round(12).tolist() == np.r_[A.net[yy == 1999], A.net[yy == 2000], B0.net[yy == 2001]].round(12).tolist())
    keep, uu = G.rd, w[["o", "h", "l", "c"]].set_axis(["open", "high", "low", "close"], axis=1); vv = pd.DataFrame({k: np.arange(len(uu)) * 1. + n for k, n in (("close", 1000), ("low", 900), ("open", 950), ("high", 1100))}, index=uu.index).iloc[600:]
    try:
        G.rd = lambda t: {"U": uu, "V": vv, "^IRX": pd.DataFrame(dict(close=5.), index=uu.index)}[t]; z0, z1 = str(uu.index[800].date()), str(uu.index[1200].date()); f1, f2 = build("U", "V", z0, z1), build("U", None, z0, z1)
        uu = uu.copy(); uu.iloc[1201:] *= 2; f3 = build("U", None, z0, z1)
    finally:
        G.rd = keep
    r = f2.c.iloc[1] / f2.c.iloc[0] - 1
    chk("接資料:SOXL 價格與訊號同一天、暖身用到起始日之前、截止日之後完全不讀、合成三倍含融資", f1.index[0] == w.index[800] and f1.index[-1] == w.index[1200] and np.allclose(f1[["px", "px_lo", "px_op", "px_hi"]].iloc[5], [1805, 1705, 1755, 1905])
        and abs(f1.sma200.iloc[0] - w.c.iloc[601:801].mean()) < 1e-9 and f2.equals(f3) and abs(f2.px.iloc[1] / f2.px.iloc[0] - (1 + 3 * r - (2 * .05 + .0095) / 252)) < 1e-12)
    chk("連漲連跌天數", more(G.feats(*[pd.Series([10, 11, 12, 11, 10, 9, 9.5])] * 5)).run.tolist()[1:] == [1, 2, -1, -2, -3, 1])
    c = w[["o", "h", "l", "c", "vix"]].copy(); c.iloc[1500:] *= 1.4; v = more(G.feats(*(c[k] for k in ("o", "h", "l", "c", "vix"))))
    chk("竄改未來不改變過去訊號(整個家族)", all(a[1].iloc[:1500].equals(z[1].iloc[:1500]) and (a[2] is None or a[2].iloc[:1500].equals(z[2].iloc[:1500])) for k in FAMILY for a, z in zip(legs(w, k), legs(v, k))))
    day = w.index.to_numpy().astype("datetime64[D]"); B = {k: book([w], k) for k in FAMILY[::9] + [C]}; o, p = walk(B, day, start=1966); lim = pd.Timestamp("1968-01-01")
    B2 = {k: q.assign(net=np.where(q.day >= lim, -q.net * 3, q.net)) for k, q in B.items()}; o2, p2 = walk(B2, day, start=1966)
    chk("走查:竄改 1968 年以後的損益,不影響 1968 年(含)以前挑的規則", p[:3] == p2[:3] and o[o.day < lim].net.tolist() == o2[o2.day < lim].net.tolist() and len(o) > 5)
    g, wfp = [], []
    for _ in range(12):
        z = more(G.world(rng, 2500)); q = {k: book([z], k) for k in FAMILY[::6] + [C, R]}; g.append([q[C].gross.mean(), q[R].gross.mean()]); wfp.append(L.pf(walk(q, z.index.to_numpy().astype("datetime64[D]"), start=1964)[0].net))
    g = np.array(g); tt = g.mean(0) / (g.std(0) / 12 ** .5); chk(f"無優勢世界:C / R 每筆毛報酬 t = {tt[0]:+.1f} / {tt[1]:+.1f};走查樣本外 PF 中位 {np.median(wfp):.2f}", (abs(tt) < 3.5).all() and np.median(wfp) < 1.3)
    h = w.c.iloc[:1200]; r = levels(h); u = lambda p: more(G.feats(*[pd.Series(np.r_[h.to_numpy(), p])] * 5)).iloc[-1]; good = True
    for k, key in (("C多", C), ("R多", R), ("C空", C), ("R空", R)):
        if r[k][0]:
            s = 1 if "多" in k else -1; f2 = lambda p: bool(legs(u(p).to_frame().T.astype(float), key)[0 if s > 0 else 1][1].iloc[0]); good &= f2(r[k][0]) and not f2(r[k][0] * (1 + s * .0011))
    p = r["exit"]; chk("觸發價:剛好觸發、再差 0.1% 就不觸發;出場線等價於收盤穿越 SMA5", good and u(p * 1.0001).c > u(p * 1.0001).sma5 and u(p * .9999).c < u(p * .9999).sma5)
    k = b[(b.hold >= 2) & (b.i > 400)].iloc[0]; hd = holding(w.c.iloc[:k.i + 2]); hx = holding(w.c.iloc[:k.i + k.hold + 1])
    chk("虛擬部位:交易中間報持有、出場後不再報", hd.get("C", (0,))[0] == k.side and hd["C"][3] == 1 and (hx.get("C") is None or hx["C"][3] == 0))
    full = w.c; pf_ = lambda f, key: L.pf(book([f], key).net); m100, m7 = w.assign(sma200=full.rolling(100).mean()), w.assign(sma5=full.rolling(7).mean())
    chk("鄰近版真的有換趨勢均線 / 出場均線 / 門檻", abs(L.pf(variant(w, full, "rsi", 5, 100, 5)) - pf_(m100, C)) < 1e-9 and abs(L.pf(variant(w, full, "z", 1.25, 200, 7)) - pf_(m7, R)) < 1e-9 and abs(L.pf(variant(w, full, "rsi", 10, 200, 5)) - pf_(w, ("rsi10", "200", "sma5"))) < 1e-9)
    n = 600; fake = full.iloc[:n].to_numpy() * (1 + rng.normal(0, .01, n)); g = seen(full.iloc[:n])(fake); rows = [250, 333, 417, 500, 599]; direct = []
    for i in rows:
        h = full.iloc[:i + 1].copy(); h.iloc[-1] = fake[i]; direct.append(more(G.feats(h, h, h, h, h * np.nan)).iloc[-1][["c", "rsi2", "sma5", "sma200", "z3"]].astype(float).tolist())
    chk("執行誤差:看到的收盤有誤差時,五個指標 = 用『昨天以前真收盤 + 今天有誤差的收盤』重算", np.allclose(g.iloc[rows].to_numpy(), direct, rtol=1e-8))
    chk("壓力檢驗的鄰近版在原參數等於原規則;執行誤差設 0 時等於原規則", all(abs(L.pf(variant(w, full, o, t, 200, 5)) - L.pf(book([w], key).net)) < 1e-9 for o, t, key in (("rsi", 5, C), ("z", 1.25, R)))
        and all(abs(noisy(w, full, reps=1, sd_sig=0, sd_fill=0)[n]["median"] - L.pf(book([w], key).net)) < 1e-6 for n, key in (("C", C), ("R", R))))
    print(f"soxl_lab4: {sum(ok)}/{len(ok)} 通過")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = [int(q) for q in sys.argv[2:] if q.isdigit()]
    cmd = next((f for n, f in (("--selftest", selftest), ("--run", run), ("--stress", stress), ("--wf", lambda: wf(*a)), ("--perp", perp), ("--external", external), ("--signal", signal)) if n in sys.argv), None)
    sys.exit(cmd() if cmd else print(__doc__))
