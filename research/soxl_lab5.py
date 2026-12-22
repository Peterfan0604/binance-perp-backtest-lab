import contextlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd

import soxl_lab as L
import soxl_lab3 as G
import soxl_lab4 as M

OUT, C1, FUND = G.OUT, L.COST["base"] / 2, G.FUND_DAY
TGT, CAP, RATIO, BAND, VIX_TH = .02, 1., 1.23, .25, (20, 25, 30)
AC_YEARS, AC_MAX, MIN_ORDER, LIMIT = 3, .10, 5., .10
CHIPS = ("INTC", "AMD", "TXN", "AMAT", "ADI", "KLAC", "MU", "LRCX", "TER")
PANIC = [(v, o, x) for v in VIX_TH for o in M.OSC for x in M.EXIT]
ERAS = [(1995, 1999), (2000, 2003), (2004, 2007), (2008, 2010), (2011, 2014), (2015, 2019), (2020, 2022), (2023, 2026)]


def indicators(h, l, c, vix, see=None):
    s = c if see is None else see; hi, lo = np.maximum(h, s), np.minimum(l, s); p, r = c.shift(1), np.log(c).diff(); x = np.log(s / p)
    f = pd.DataFrame(dict(c=s, vix=vix, ibs=(s - lo) / (hi - lo).where(hi > lo), r1=x))
    d = c.diff(); u, v = (q.ewm(alpha=.5, adjust=False).mean().shift(1).fillna(0) for q in (d.clip(lower=0), -d.clip(upper=0))); u, v = (u + (s - p).clip(lower=0)) / 2, (v + (p - s).clip(lower=0)) / 2
    f["rsi2"] = 100 - 100 / (1 + u / v)
    for n in (5, 50, 200):
        f[f"sma{n}"] = (c.rolling(n - 1).sum().shift(1) + s) / n
    a, q = r.rolling(19).sum().shift(1), (r ** 2).rolling(19).sum().shift(1); sd = np.sqrt((q + x * x - (a + x) ** 2 / 20) / 19)
    for n in (3, 5):
        f[f"z{n}"] = np.log(s / c.shift(n)) / (sd * n ** .5)
    g = np.sign(r); run = g.groupby((g != g.shift()).cumsum()).cumsum().shift(1); k = np.sign(x); f["run"] = np.where(np.sign(run) == k, run + k, k)
    for n in (10, 20):
        f[f"hh{n}"], f[f"ll{n}"] = np.maximum(c.rolling(n - 1).max().shift(1), s), np.minimum(c.rolling(n - 1).min().shift(1), s)
    f["sd"] = 3 * sd
    return f


def averages(f):
    n = len(f); no = np.zeros(n, bool); z = lambda g: g(f).fillna(False).to_numpy(bool) if g else no
    O, T, X = ({k: (z(v[0]), z(v[1])) for k, v in q.items()} for q in (M.OSC, M.TREND, M.EXIT)); V = {v: (f.vix > v).to_numpy(bool) for v in {k[0] for k in PANIC}}
    lg = [(O[o][i] & T[t][i], X[x][i], M.EXIT[x][2]) for i in (0, 1) for o, t, x in M.FAMILY] + [(O[o][0] & V[v], X[x][0], M.EXIT[x][2]) for v, o, x in PANIC]
    E, Q = (np.array([k[i] for k in lg]).T for i in (0, 1)); mh = np.array([k[2] for k in lg]); m = len(M.FAMILY); pos, age, a, b = np.zeros(len(lg), bool), np.zeros(len(lg), int), np.zeros(n), np.zeros(n)
    for t in range(n):
        age += 1; pos &= ~(Q[t] | (age >= mh)); new = E[t] & ~pos; pos |= new; age[new] = 0
        a[t], b[t] = np.count_nonzero(pos[:m]) - np.count_nonzero(pos[m:2 * m]), np.count_nonzero(pos[2 * m:])
    return a / m, b / len(PANIC)


def scale(sd):
    return np.nan_to_num(np.minimum(CAP, TGT / np.asarray(sd, float)))


def moves(h, w, band):
    return (w == 0 and h != 0) or w * h < 0 or abs(w - h) > band * max(abs(w), abs(h), 1e-12)


def account(w, ret, days, band=BAND, cost=C1, fund=None):
    w = np.asarray(w, float); h, x, H = 0., np.zeros(len(w)), np.zeros(len(w))
    for t in range(len(w)):
        x[t] = h * ret[t] - (max(h, 0) * FUND * days[t] if fund is None else h * fund[t]); h *= 1 + ret[t]
        if moves(h, w[t], band):
            x[t] -= abs(w[t] - h) * cost; h = w[t]
        H[t] = h
    return x, H


def guarded(w, ret, days, lo, hi, limit=LIMIT, slip=.01, halt=True, band=BAND, cost=C1):
    w = np.asarray(w, float); h, x, hit = 0., np.zeros(len(w)), []
    for t in range(len(w)):
        x[t] = -max(h, 0) * FUND * days[t]
        if h and h * (lo[t] if h > 0 else hi[t]) <= -limit:
            x[t] -= limit + abs(h) * (slip + cost); h = 0.; hit.append(t)
            if halt:
                break
        else:
            x[t] += h * ret[t]; h *= 1 + ret[t]
        if moves(h, w[t], band):
            x[t] -= abs(w[t] - h) * cost; h = w[t]
    return x, hit


def episodes(x, H):
    s, out, cur = np.sign(H), [], None
    for t in range(len(x)):
        a = s[t - 1] if t else 0
        if a:
            cur += x[t]
        if s[t] != a:
            if a:
                out.append(cur)
            cur = (0. if a else x[t]) if s[t] else None
    return np.array(out + ([cur] if cur is not None else []))


def realised(w, ret, days, band=BAND, cost=C1, fund=None):
    w = np.asarray(w, float); h = u = fee = 0.; out = []
    for t in range(len(w)):
        u += h * ret[t]; fee += max(h, 0) * FUND * days[t] if fund is None else h * fund[t]; h *= 1 + ret[t]
        if moves(h, w[t], band):
            c = abs(w[t] - h) * cost
            if h and (w[t] * h <= 0 or abs(w[t]) < abs(h)):
                s = 1. if w[t] * h <= 0 else 1 - abs(w[t] / h); k = abs(h) * s * cost; out.append((u - fee) * s - k); u, fee, c = u * (1 - s), fee * (1 - s), c - k
            fee += c; h = w[t]
    return np.array(out + ([u - fee] if h else []))


def compound(x, risk):
    e = np.cumprod(1 + risk * np.asarray(x)); return float(e[-1] ** (252 / len(x)) - 1), float((1 - e / np.maximum.accumulate(np.maximum(e, 1))).max())


def small(w, ret, days, equity, risk, band=BAND, cost=C1, floor=MIN_ORDER):
    w = risk * np.asarray(w, float); h, x, H, skip, tried = 0., np.zeros(len(w)), np.zeros(len(w)), 0, 0
    for t in range(len(w)):
        x[t] = h * ret[t] - max(h, 0) * FUND * days[t]; h *= 1 + ret[t]; k = w[t]
        if moves(h, k, band):
            add = abs(k) if k * h <= 0 else max(abs(k) - abs(h), 0)
            if add:
                tried += 1
                if add * equity < floor:
                    skip += 1; k = 0. if k * h < 0 else h
            x[t] -= abs(k - h) * cost; h = k
        H[t] = h
    return x, H, skip / max(tried, 1)


def autocorr(c, years=AC_YEARS):
    r = np.log(c).diff(); return r.rolling(int(252 * years)).corr(r.shift(1))


def stopped(a, b, sd, ac, ratio=RATIO):
    return (a * ~(np.asarray(ac, float) >= AC_MAX) + ratio * b) * scale(sd)


def late(w):
    return np.r_[0, np.asarray(w, float)[:-1]]


def mdd(x):
    e = np.cumsum(x); return float((np.maximum.accumulate(np.maximum(e, 0)) - e).max())


def rate(x, H=None):
    y = len(x) / 252; m = max(mdd(x), 1e-12); r = dict(sharpe=float(x.mean() / x.std() * 252 ** .5), ann=float(x.sum() / y), mdd=m, mar=float(x.sum() / y / m), t=float(x.mean() / x.std() * len(x) ** .5))
    if H is not None:
        v = episodes(x, H); r.update(pf=L.pf(v), n=len(v), worst=float(v.min()), win=float((v > 0).mean()), expo=float(np.abs(H).mean()), turn=float(np.abs(np.diff(H)).sum() / y))
    return r


def txt(r):
    return f"S={r['sharpe']:+.2f} 年化={r['ann']:+.1%} 回撤={r['mdd']:.1%} MAR={r['mar']:+.2f}" + (f" 空手到空手 PF={r['pf']:.2f}(n{r['n']}) 勝率={r['win']:.0%} 最差一段={r['worst']:+.1%} 平均曝險={r['expo']:.0%} 週轉={r['turn']:.0f}倍/年" if "pf" in r else "")


def align_vix(idx, vix, lag=False):
    return vix.reindex(idx - pd.Timedelta(days=1), method="ffill", limit=7).set_axis(idx) if lag else vix.reindex(idx).ffill()


def triple(f, x):
    f["px"] = G.synth3(x.close, G.rd("^IRX").close.reindex(x.index, method="ffill").fillna(0) / 100); f["lo"], f["hi"] = (f.px.shift(1) * (1 + 3 * (q / x.close.shift(1) - 1)) for q in (x.low, x.high)); return f


def build(under, lev, a, b, see=None):
    x = G.cut(G.rd(under), "1900", b); f = indicators(x.high, x.low, x.close, align_vix(x.index, G.rd("^VIX").close), see)
    f = triple(f, x) if lev is None else f.join(G.rd(lev)[["close", "low", "high"]].set_axis(["px", "lo", "hi"], axis=1), how="inner")
    return G.cut(f, a, b)


def market(f):
    r = f.px.pct_change().fillna(0).to_numpy(); return r, np.r_[0, np.diff(f.index.to_numpy()).astype("timedelta64[D]").astype(int)]


def frames():
    return [build("^SOX", None, *G.SEALED), build("SOXX", "SOXL", *G.SEEN)]


def core(f, ratio=RATIO, risk=1.):
    a, b = averages(f); return risk * (a + ratio * b) * scale(f.sd), a * scale(f.sd), ratio * b * scale(f.sd)


def intraday_mdd(f, x, H):
    p = f.px.shift(1).to_numpy(); h = np.r_[0, H[:-1]]; bad = np.where(h > 0, h * (f.lo.to_numpy() / p - 1), h * (f.hi.to_numpy() / p - 1)); e = np.cumsum(x); pk = np.maximum.accumulate(np.maximum(np.r_[0, e[:-1]], 0))
    return float(np.nanmax(np.maximum(pk - e, pk - (np.r_[0, e[:-1]] + np.minimum(np.nan_to_num(bad), 0)))))


def swing(f):
    p = f.px.shift(1); return ((f.lo / p - 1).fillna(0).to_numpy(), (f.hi / p - 1).fillna(0).to_numpy())


def save(n, d, index=False):
    p = os.path.join(OUT, n)
    if isinstance(d, pd.DataFrame):
        return d.to_csv(p, index=index, lineterminator="\n", float_format="%.8g")
    with open(p, "w", encoding="utf-8", newline="\n") as q:
        json.dump(d, q, ensure_ascii=False, indent=1, default=float)


def per_rule(f):
    k, px = scale(f.sd), f.px.to_numpy(float); out = []
    for lg, wt in (([z for key in M.FAMILY for z in M.legs(f, key)], 1 / len(M.FAMILY)), ([(1, M.OSC[o][0](f) & (f.vix > v), M.EXIT[x][0](f) if M.EXIT[x][0] else None, M.EXIT[x][2]) for v, o, x in PANIC], RATIO / len(PANIC))):
        t = []
        for s, e, x, mh in lg:
            I, J = M.fast(f, e, x, mh, s); t.append(wt * k[I] * (s * (px[J] / px[I] - 1) - FUND * (f.index[J] - f.index[I]).days.to_numpy() * (s > 0) - 2 * C1))
        out.append(np.concatenate(t))
    return [L.pf(out[0]), L.pf(out[1]), L.pf(np.concatenate(out))]


def run():
    fr = frames(); names = ("1995–2010 合成三倍", "2010–2026 SOXL"); res = {}; X = {k: [] for k in ("核心", "A", "B")}; logs = []
    for n, f in zip(names, fr):
        f = f[f.index >= "1995-06-01"] if n[:4] == "1995" else f; r, d = market(f); res[n] = {}
        for k, w in zip(X, core(f)):
            x, H = account(w, r, d); X[k].append((x, H)); q = res[n][k] = rate(x, H); v = realised(w, r, d); q.update(pf_statement=L.pf(v), n_statement=len(v), win_statement=float((v > 0).mean()))
            if k == "核心":
                q["pf_statement_stress"] = L.pf(realised(w, r, d, cost=L.COST["stress"] / 2)); q["pf_rules"] = per_rule(f); q["pf_daily"] = L.pf(x[x != 0])
                q["mdd_intraday"] = intraday_mdd(f, x, H); s, Hs = account(w, r, d, cost=L.COST["stress"] / 2); q["stress"] = rate(s, Hs); z, Hz = account(late(w), r, d); q["late"] = rate(z, Hz); logs.append(pd.DataFrame(dict(day=f.index, target=w, held=H, pnl=x)))
            print(f"{n} {k}: 對帳單 PF={q['pf_statement']:.2f} {txt(q)}")
            if k == "核心":
                print(f"      PF 口徑:對帳單(每次減倉 / 平倉){q['pf_statement']:.2f}(n{q['n_statement']},勝率 {q['win_statement']:.0%};來回 0.30% 時 {q['pf_statement_stress']:.2f})、360 條規則逐筆 {q['pf_rules'][2]:.2f}(A {q['pf_rules'][0]:.2f} / B {q['pf_rules'][1]:.2f})、逐日 {q['pf_daily']:.2f}")
                print(f"      含盤中回撤 {q['mdd_intraday']:.1%};來回成本 0.30%:S={q['stress']['sharpe']:+.2f} MAR={q['stress']['mar']:+.2f} PF={q['stress']['pf']:.2f};晚一天執行:S={q['late']['sharpe']:+.2f} MAR={q['late']['mar']:+.2f} PF={q['late']['pf']:.2f}")
    print("A / B 日損益相關:", " / ".join(f"{np.corrcoef(a[0], b[0])[0, 1]:+.2f}" for a, b in zip(X["A"], X["B"])))
    x = np.concatenate([q[0] for q in X["核心"]]); res["合計"] = rate(x); print("合計 1995–2026 核心:", txt(res["合計"]))
    lg = pd.concat(logs); y = lg.day.dt.year; res["逐年"] = {int(k): float(v) for k, v in lg.pnl.groupby(y).sum().items()}; print("逐年(%):", " ".join(f"{k}:{v:+.0%}" for k, v in res["逐年"].items()), f"|正的年份 {sum(v > 0 for v in res['逐年'].values())}/{len(res['逐年'])}")
    res["分期"] = {f"{a}–{b}": rate(lg.pnl[(y >= a) & (y <= b)].to_numpy()) for a, b in ERAS}; print("分期:", "  ".join(f"{k}: S{v['sharpe']:+.2f} MAR{v['mar']:+.2f}" for k, v in res["分期"].items()))
    res["複利"] = {f"{k}倍": {n: compound(v, k) for n, v in (("1995–2026", x), ("2010–2026", X["核心"][1][0]))} for k in (1, 2, 3, 4)}; print("風險倍數 → 複利年化 / 最大回撤(1995–2026 | 2010–2026):", "  ".join(f"{k}: {v['1995–2026'][0]:+.0%}/{v['1995–2026'][1]:.0%} | {v['2010–2026'][0]:+.0%}/{v['2010–2026'][1]:.0%}" for k, v in res["複利"].items()))
    save("g10_daily.csv", lg); save("g10_results.json", res)


def approx(w, r, d):
    x = np.zeros_like(w); x[1:] = w[:-1] * r[1:] - np.maximum(w[:-1], 0) * FUND * d[1:]; return x - C1 * np.abs(np.diff(w, prepend=0))


def pval(real, fake):
    return float((1 + (np.asarray(fake) >= real).sum()) / (1 + len(fake)))


def null(reps=2000, seed=1):
    fr = frames(); rng = np.random.default_rng(seed); P = []
    for f in (fr[0][fr[0].index >= "1995-06-01"], fr[1]):
        P.append((core(f)[0],) + market(f))
    s = lambda v: v.mean() / v.std() * 252 ** .5; real = [s(approx(*p)) for p in P] + [s(np.concatenate([approx(*p) for p in P]))]; v = []
    for _ in range(reps):
        q = [approx(np.roll(w, rng.integers(60, len(w) - 60)), r, d) for w, r, d in P]; v.append([s(q[0]), s(q[1]), s(np.concatenate(q))])
    v = np.array(v); res = {n: dict(sharpe=float(a), p=pval(a, z), null_median=float(np.median(z)), null_max=float(z.max())) for n, a, z in zip(("1995–2010", "2010–2026", "合計"), real, v.T)}
    for n, q in res.items():
        print(f"旋轉對照 {n}: 實際 S={q['sharpe']:+.2f},{reps} 個假世界中位 {q['null_median']:+.2f}、最高 {q['null_max']:+.2f} → p={q['p']:.4f}")
    save("g10_null.json", res)


GROUPS = (("美股組", G.US, False), ("海外組", G.INTL, True))


def group(names, vix_lag=False):
    out = {k: {} for k in ("核心", "A", "B")}; pf = {}
    for t in names:
        f = build(t, None, "1990-01-02", G.SEEN[1])
        if vix_lag:
            f["vix"] = align_vix(G.cut(G.rd(t), "1900", G.SEEN[1]).index, G.rd("^VIX").close, lag=True).reindex(f.index)
        r, d = market(f)
        for k, w in zip(out, core(f)):
            x, H = account(w, r, d); out[k][t] = pd.Series(x, index=f.index)
            if k == "核心":
                o = f.index < G.SEEN[0]; pf[t] = [L.pf(episodes(x[q], H[q])) for q in (o, ~o)]
    return {k: pd.DataFrame(v) for k, v in out.items()}, pf


def verdict(u, p, st):
    s = u["sharpe_all"]; ok = [u["before"]["t"] > 1.65 and u["after"]["t"] > 1.65, u["both_positive"] >= 9, s["核心"] > max(s["A"], s["B"]), p < .01, len(st) == 2 and min(st) >= 1.5]; ok = [bool(x) for x in ok]
    return "成立" if all(ok) else "成立但通用性有限" if ok[3] and ok[4] and sum(ok[:3]) >= 2 else "不成立", ok


def external():
    res = {}
    for g, names, lag in GROUPS:
        D, pf = group(names, lag); old = D["核心"].index < G.SEEN[0]; S = lambda v: float(v.mean() / v.std() * 252 ** .5)
        q = pd.DataFrame({"S 前": D["核心"][old].apply(S), "S 後": D["核心"][~old].apply(S), "PF 前": {k: v[0] for k, v in pf.items()}, "PF 後": {k: v[1] for k, v in pf.items()}, "S 全": D["核心"].apply(S), "S 只A": D["A"].apply(S), "S 只B": D["B"].apply(S)})
        print(f"\n== {g}(各自合成三倍,1990 ~ 2010-03 / 2010-03 ~ 2026)\n" + q.round(2).to_string()); av = {k: v.mean(axis=1).fillna(0) for k, v in D.items()}
        r = {n: rate(av["核心"][m].to_numpy()) for n, m in (("前", old), ("後", ~old))}; al = {k: S(v) for k, v in av.items()}; both = int(((q["S 前"] > 0) & (q["S 後"] > 0)).sum())
        print(f"  等權平均:前 {txt(r['前'])} t={r['前']['t']:+.1f} | 後 {txt(r['後'])} t={r['後']['t']:+.1f};全期 S 核心 {al['核心']:.2f}、只 A {al['A']:.2f}、只 B {al['B']:.2f};兩段都 > 0:{both}/{len(q)} 檔")
        res[g] = dict(table=q.to_dict("index"), before=r["前"], after=r["後"], sharpe_all=al, both_positive=both)
    with open(os.path.join(OUT, "g10_null.json"), encoding="utf-8") as h:
        p = json.load(h)["合計"]["p"]
    with open(os.path.join(OUT, "g10_results.json"), encoding="utf-8") as h:
        st = [v["核心"]["stress"]["pf"] for k, v in json.load(h).items() if k[:2] in ("19", "20") and isinstance(v, dict) and "核心" in v]
    word, ok = verdict(res["美股組"], p, st); res["verdict"] = dict(word=word, tests=ok); print(f"\n== 登記判定:「{word}」(1~5 = {ok};旋轉 p={p:.4f};壓力成本 PF={[round(x, 2) for x in st]})"); save("g10_external.json", res)


def mar_boot(x, years, cut=1., reps=2000, block=60, seed=2):
    rng = np.random.default_rng(seed); z = x - x.mean() * (1 - cut); n = int(years * 252); s = rng.integers(0, len(z) - block, (reps, n // block + 1)); i = (s[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    e = np.cumsum(z[i], 1); m = (np.maximum.accumulate(np.maximum(e, 0), 1) - e).max(1); a = e[:, -1] / years; return {k: [float(q) for q in np.percentile(v, [10, 50, 90])] for k, v in (("mar", a / m), ("ann", a), ("mdd", m))}


BENCH = (("核心", lambda f, a, b: (a + RATIO * b) * scale(f.sd)), ("一直抱 SOXL", lambda f, a, b: scale(f.sd)), ("VIX > 20/25/30 就抱(平均)", lambda f, a, b: scale(f.sd) * np.mean([(f.vix > v) for v in VIX_TH], 0)), ("SMA200 上就抱", lambda f, a, b: scale(f.sd) * (f.c > f.sma200)))


def robust():
    fr = frames(); fr[0] = fr[0][fr[0].index >= "1995-06-01"]; res = {}; ab = [averages(f) for f in fr]; mk = [market(f) for f in fr]

    def two(n, fn, **kw):
        q = [rate(*account(fn(f, a, b), r, d, **kw)) for f, (a, b), (r, d) in zip(fr, ab, mk)]; res[n] = q; print(f"  {n:26s} " + " | ".join(f"S{v['sharpe']:+.2f} MAR{v['mar']:+.2f} PF{v['pf']:.2f}" for v in q))
    print("-- 敏感度(1995–2010 | 2010–2026)"); base = lambda f, a, b: (a + RATIO * b) * scale(f.sd); two("規格", base)
    for r in (.5, .8, 2.):
        two(f"B 的倍數 {r}", lambda f, a, b: (a + r * b) * scale(f.sd))
    two("固定名目(不看波動)", lambda f, a, b: (a + RATIO * b) * .35 * (f.sd > 0)); two("波動目標 3%", lambda f, a, b: (a + RATIO * b) * np.nan_to_num(np.minimum(1, .03 / f.sd)))
    two("門檻 0%", base, band=0.); two("門檻 50%", base, band=.5); two("單邊成本 0.25%", base, cost=.0025); two("部位取 0.25 的倍數", lambda f, a, b: np.round((a + RATIO * b) * 4) / 4 * scale(f.sd))
    print("-- 對照組(同樣的波動縮放與調整門檻;對帳單 PF)"); res["對照組"] = {}
    for n, fn in BENCH:
        q = [dict(rate(account(np.asarray(fn(f, a, b), float), r, d)[0]), pf=L.pf(realised(fn(f, a, b), r, d))) for f, (a, b), (r, d) in zip(fr, ab, mk)]; res["對照組"][n] = q; print(f"   {n:26s} " + " | ".join(f"S{v['sharpe']:+.2f} MAR{v['mar']:+.2f} 對帳單 PF{v['pf']:.2f}" for v in q))
    print("-- 集中度:拿掉最好的 10 天"); res["去掉最好 10 天"] = []
    for f, (a, b), (r, d) in zip(fr, ab, mk):
        x = account(base(f, a, b), r, d)[0]; i = np.argsort(-x)[:10]; q = rate(np.where(np.isin(np.arange(len(x)), i), 0, x)); q["share"] = float(x[i].sum() / x.sum()); res["去掉最好 10 天"].append(q); print(f"   最好 10 天占總損益 {q['share']:.0%};拿掉後 S{q['sharpe']:+.2f} MAR{q['mar']:+.2f}")
    print("-- 15:59 執行誤差:訊號看到的 SOXX 收盤誤差 0.22%、成交價誤差 0.20%"); sim = []
    x0 = [G.cut(G.rd(t), "1900", b) for t, b in (("^SOX", G.SEALED[1]), ("SOXX", G.SEEN[1]))]; rng = np.random.default_rng(3)
    for _ in range(20):
        q = []
        for (t, lev, a, b), x, f in zip((("^SOX", None, "1995-06-01", G.SEALED[1]), ("SOXX", "SOXL") + G.SEEN), x0, fr):
            g = build(t, lev, a, b, see=x.close * (1 + rng.normal(0, .0022, len(x)))); z = f.assign(px=f.px * (1 + rng.normal(0, .0020, len(f)))); r, d = market(z); q.append(rate(*account(core(g)[0], r, d)))
        sim.append([(v["sharpe"], v["mar"], v["pf"]) for v in q])
    sim = np.array(sim); res["執行誤差"] = {n: dict(sharpe=float(np.median(sim[:, k, 0])), mar=float(np.median(sim[:, k, 1])), pf=float(np.median(sim[:, k, 2])), pf_min=float(sim[:, k, 2].min())) for k, n in enumerate(("1995–2010", "2010–2026"))}; print("  ", res["執行誤差"])
    print("-- 換資料來源:訊號與價格都用 SMH 日線合成三倍 2001–2010"); f = build("SMH", None, "2001-04-02", G.SEALED[1]); r, d = market(f); q = rate(*account(core(f)[0], r, d)); g = fr[0][fr[0].index >= "2001-04-02"]; q2 = rate(*account(core(g)[0], *market(g))); res["SMH"] = [q, q2]; print(f"   SMH {txt(q)}\n   同期 ^SOX {txt(q2)}")
    ch = pd.DataFrame({c: G.rd(c).close for c in CHIPS}); ch = ch[(ch.index >= "1980-01-01") & (ch.index <= "1994-05-03")]; e = (1 + ch.pct_change(fill_method=None).clip(-.5, 1).mean(axis=1).fillna(0)).cumprod()
    f = indicators(e, e, e, e * 0 + 10.); f["px"] = G.synth3(e, G.rd("^IRX").close.reindex(e.index, method="ffill") / 100); r, d = market(f); q = rate(*account(core(f)[1], r, d)); res["1980–1994 只有 A(收盤價,無 IBS)"] = q; print(f"-- 1980–1994 半導體 9 檔等權,只有 A(沒有高低價,IBS 類不觸發):{txt(q)}")
    print("-- 停用條款(近 3 / 5 年自相關 ≥ 0.10 停 A):1995–2010 | 2010–2026")
    for y in (3, 5):
        ac = [autocorr(G.rd(t).close, y).reindex(f.index) for t, f in zip(("^SOX", "SOXX"), fr)]; q = [rate(*account(stopped(a, b, f.sd, c), r, d)) for f, (a, b), (r, d), c in zip(fr, ab, mk, ac)]; res[f"停用條款 {y} 年"] = q; print(f"   近 {y} 年:" + " | ".join(f"S{v['sharpe']:+.2f} MAR{v['mar']:+.2f} 回撤{v['mdd']:.1%}(停用 {(c >= AC_MAX).sum()} 天)" for v, c in zip(q, ac)))
    z = autocorr(e); print(f"   1980–1994 等權個股近 3 年自相關:最低 {z.min():.2f}、最高 {z.max():.2f} → 有資料的日子 {np.mean(z.dropna() >= AC_MAX):.0%} 停用")
    print("-- 小帳戶(最小下單 5 USDT;2010–2026):權益 / 風險倍數 → S、MAR、放棄的開倉比例"); f, (a, b), (r, d) = fr[1], ab[1], mk[1]; res["小帳戶"] = {}
    for eq in (26, 50, 100, 300, 1000):
        q = {k: small(base(f, a, b), r, d, eq, k) for k in (1, 2, 3)}; res["小帳戶"][eq] = {k: dict(rate(v[0], v[1]), skipped=v[2]) for k, v in q.items()}; print(f"   {eq:5d} USDT: " + " | ".join(f"{k}倍 S{v['sharpe']:+.2f} MAR{v['mar']:+.2f} 放棄 {v['skipped']:.0%}" for k, v in res["小帳戶"][eq].items()))
    x = [account(base(f, a, b), r, d)[0] for f, (a, b), (r, d) in zip(fr, ab, mk)]; allx = np.concatenate(x); print("-- 重抽樣:未來 N 年的 MAR、年化、回撤(10 / 50 / 90%);打折 = 平均報酬只剩幾成"); res["重抽樣"] = {}
    for c in (1., .7, .5):
        for y in (1, 3, 5, 10):
            q = mar_boot(allx, y, c); res["重抽樣"][f"{c:.0%}/{y}年"] = q; print(f"   打 {c:.0%} {y:2d} 年: MAR {q['mar'][0]:+.2f} / {q['mar'][1]:+.2f} / {q['mar'][2]:+.2f}  年化中位 {q['ann'][1]:+.1%}  回撤中位 {q['mdd'][1]:.1%}(90% 分位 {q['mdd'][2]:.1%})")
    save("g10_robust.json", res)


def basket(a, b):
    D = {c: G.rd(c) for c in CHIPS}; i = D["INTC"].index; i = i[(i >= a) & (i <= b)]; g = lambda k: pd.DataFrame({c: (v[k] / v.close.shift(1) - 1).reindex(i) for c, v in D.items()}).clip(-.6, 1).mean(axis=1)
    c = (1 + g("close").fillna(0)).cumprod(); p = c.shift(1); return pd.DataFrame(dict(high=np.maximum(p * (1 + g("high")), c).fillna(c), low=np.minimum(p * (1 + g("low")), c).fillna(c), close=c))


def vxo():
    q = os.path.join(G.DIR, "fred_VXOCLS.csv")
    if not os.path.exists(q):
        raise SystemExit("缺 " + q + ":從 https://fred.stlouisfed.org/graph/fredgraph.csv?id=VXOCLS 下載,欄名改成 day,close、刪掉空值")
    return pd.read_csv(q, parse_dates=["day"]).set_index("day").close


def react(old, new, years=AC_YEARS, thr=AC_MAX):
    z = pd.Series(np.r_[old, new]); n = int(252 * years); c = z.rolling(n).corr(z.shift(1)).to_numpy()[len(old):]; i = np.flatnonzero(c >= thr); return int(i[0]) + 1 if len(i) else None


def case87(x, V):
    x = x[x.index <= "1995-05-31"]; f = G.cut(triple(indicators(x.high, x.low, x.close, align_vix(x.index, V)), x), "1986-01-02", "1989-12-29"); w = core(f)[0]; r, d = market(f); s = pd.Series(account(w, r, d)[0], index=f.index)
    q = dict(rate(s.to_numpy()), day=float(s["1987-10-19"]), weeks=float(s["1987-10-12":"1987-10-23"].sum()), limit={}); m = np.asarray((f.index >= "1987-09-01") & (f.index <= "1987-10-23"))
    for k, halt in (("停下來", True), ("當天恢復", False)):
        for sl in (.01, .05, .10):
            z, hit = guarded(w[m], r[m], d[m], *(v[m] for v in swing(f)), slip=sl, halt=halt); z = pd.Series(z, index=f.index[m])["1987-10-12":]; q["limit"][f"{k}/{sl:.0%}"] = [[str(f.index[m][i].date()) for i in hit], float(z.min()), float(z.sum())]
    return q


def worst_swing(f, H):
    h = np.r_[0, H[:-1]]; lo, hi = swing(f); v = np.where(h > 0, h * lo, h * hi); i = int(np.argmin(v)); return f.index[i].date(), float(v[i])


def crash():
    res = {"1987": {}, "1990–1995": {}, "單日虧損上限": {}}; ch = basket("1980-01-01", "1995-05-31"); V, vix = vxo(), G.rd("^VIX").close
    print("-- 1987-10(恐慌指數 = VXO;1 倍風險):10-19 當天 / 10-12 ~ 10-23 兩週;單日虧損上限 10%(成交再差部位的 1 ~ 10%)")
    for n, x in (("9 檔半導體等權", ch), ("^GSPC", G.rd("^GSPC")), ("^NDX", G.rd("^NDX"))):
        q = res["1987"][n] = case87(x, V); print(f"   {n}: 1986–1989 {txt(q)}|10-19 {q['day']:+.1%}、兩週 {q['weeks']:+.1%}")
        for k in ("停下來", "當天恢復"):
            v = [q["limit"][f"{k}/{s}"] for s in ("1%", "10%")]; print(f"      有上限,觸發後{k}:最差日 {v[0][1]:+.1%} ~ {v[1][1]:+.1%}、兩週 {v[0][2]:+.1%} ~ {v[1][2]:+.1%}(觸發 {'、'.join(v[0][0])})")
    print("-- 1990-01 ~ 1995-05(登記的外部檢驗把這段和之後混在一起看)")
    for n, x in [("9 檔半導體等權", ch)] + [(t, G.rd(t)) for t in ("^NDX", "^GSPC", "^RUT")]:
        x = x[x.index <= "1995-05-31"]; f = G.cut(triple(indicators(x.high, x.low, x.close, align_vix(x.index, vix)), x), "1990-01-02", "1995-05-31"); r, d = market(f); q = {k: rate(account(w, r, d)[0]) for k, w in zip(("核心", "A", "B"), core(f))}; res["1990–1995"][n] = q; print(f"   {n}: " + "、".join(f"{k} S{v['sharpe']:+.2f} 回撤 {v['mdd']:.0%}" for k, v in q.items()))
    print("-- 停用條款的實際紀錄與反應速度"); hit = {}
    for t, (a, b) in (("^SOX", ("1995-06-01", G.SEALED[1])), ("SOXX", G.SEEN)):
        c = G.cut(autocorr(G.rd(t).close).to_frame("c"), a, b).c; hit[t] = [str(k.date()) for k in c.index[c >= AC_MAX]]; print(f"   {t} {a} ~ {b}:觸發 {len(hit[t])} 天 {hit[t]};算得出來的第一天 {c.first_valid_index().date()}")
    f = triple(indicators(ch.high, ch.low, ch.close, ch.close * 0 + 10), ch); x = account(core(f)[1], *market(f))[0]; new = np.log(ch.close).diff().fillna(0).to_numpy(); old = np.log(G.cut(G.rd("SOXX"), "1900", G.SEEN[1]).close).diff().dropna().to_numpy()[-int(252 * AC_YEARS):]; res["反應"] = {}
    for y in range(1981, 1991):
        i = int(np.searchsorted(f.index, pd.Timestamp(y, 1, 1))); n = react(old, new[i:]); res["反應"][y] = [n, float(x[i:i + n].sum()) if n else None]
    print("   明天起變成 N 年的半導體 → 幾個交易日後才停用 A / 期間 A 的損益(1 倍):", "  ".join(f"{y}: {n}/{v:+.0%}" if n else f"{y}: 沒觸發" for y, (n, v) in res["反應"].items())); res["停用條款觸發日"] = hit
    print("-- 單日虧損上限放回 1995–2026(觸發後當天收盤照目標重新建立,成交再差 1%)"); fr = frames(); fr[0] = fr[0][fr[0].index >= "1995-06-01"]; W = [core(f)[0] for f in fr]
    for f, w in zip(fr, W):
        k, v = worst_swing(f, account(w, *market(f))[1]); res["單日虧損上限"].setdefault("盤中賠最多", []).append([str(k), v]); print(f"   {f.index[0].year}–{f.index[-1].year} 盤中賠最多的一天:{k} {v:+.1%}")
    for lim in (9., .12, .10, .08, .07, .06, .04):
        q = [guarded(w, *market(f), *swing(f), limit=lim, halt=False) for f, w in zip(fr, W)]; v = [dict(rate(z), hits=len(h), worst_day=float(z.min())) for z, h in q]; res["單日虧損上限"]["無" if lim > 1 else f"{lim:.0%}"] = v; print(f"   {'無上限' if lim > 1 else f'上限 {lim:.0%}':8s} " + " | ".join(f"S{k['sharpe']:+.2f} MAR{k['mar']:+.2f} 最差日 {k['worst_day']:+.1%} 觸發 {k['hits']} 次" for k in v))
    save("g10_crash.json", res)


def perp_frame(k, x, y, vix, ft, fr):
    cs = np.r_[0, np.cumsum(fr)]; d = G.perp_days(k, {pd.Timestamp(q) for q in G.L2.half_days(pd.to_datetime(k.open_time.iloc[[0, -1]], unit="ms"))}); d = d[d.index.isin(y.index)]
    see = x.close.copy(); see[d.index] = M.est_soxx(x.close.shift(1).reindex(d.index), y.shift(1).reindex(d.index), d.p); f = indicators(x.high, x.low, x.close, align_vix(x.index, vix), see); f = f[f.index >= G.SEEN[0]]
    w, a, b = core(f); d["target"], d["a"], d["b"] = (pd.Series(q, index=f.index).reindex(d.index) for q in (w, a, b)); j = np.searchsorted(ft, d.t, "right"); d["fund"], d["ret"] = np.r_[0, cs[j[1:]] - cs[j[:-1]]], d.before.pct_change().fillna(0)
    return d


def perp_table():
    ft, fr = np.loadtxt(os.path.join(G.DIR, "funding_SOXLUSDT.csv"), delimiter=",", skiprows=1, unpack=True)
    return perp_frame(pd.read_pickle(os.path.join(G.DIR, "perp_SOXLUSDT_1m.pkl")), G.rd("SOXX"), G.rd("SOXL").close, G.rd("^VIX").close, ft, fr)


def perp():
    d = perp_table(); r = d.ret.to_numpy(); z = np.zeros(len(d)); res = {}
    for n, w in (("核心", d.target), ("只 A", d.a), ("只 B", d.b), ("同樣縮放的長抱", pd.Series(scale(build("SOXX", "SOXL", "2010-03-11", G.SEEN[1]).sd.reindex(d.index)), index=d.index))):
        x, H = account(w, r, z, fund=d.fund.to_numpy()); v = realised(w, r, z, fund=d.fund.to_numpy()); q = res[n] = dict(total=float(x.sum()), pf_statement=L.pf(v), n_statement=len(v), **rate(x, H)); print(f"永續 {d.index[0].date()} ~ {d.index[-1].date()} {n}: 合計 {x.sum():+.1%} S={q['sharpe']:+.2f} 回撤={q['mdd']:.1%} 對帳單 PF={q['pf_statement']:.2f}(n{len(v)}) 平均曝險={q['expo']:.0%}")
        if n == "核心":
            m = pd.Series(x, index=d.index).groupby(d.index.strftime("%Y-%m")).sum(); res["逐月"] = {k: float(v) for k, v in m.items()}; s = np.sort(x)[::-1]; res["去掉最好幾天"] = {i: float(x.sum() - s[:i].sum()) for i in (1, 3, 5)}; print("   逐月:", " ".join(f"{k}:{v:+.1%}" for k, v in m.items()), "|去掉最好 1 / 3 / 5 天:", " / ".join(f"{v:+.1%}" for v in res["去掉最好幾天"].values())); save("g10_perp_daily.csv", d.assign(held=H, pnl=x), index=True)
    save("g10_perp.json", res)


def advice(x, vix, now):
    f = indicators(x.high, x.low, x.close, align_vix(x.index, vix)); a, b = averages(f); c = autocorr(x.close); s = stopped(a, b, f.sd, c); k = f.index[-1]
    if not np.isfinite(c.iloc[-1]):
        raise SystemExit("歷史不足 3 年,算不出停用條款")
    return dict(day=k.date(), live=k.date() == now.date() and now.hour < M.close_hour(now.date()), c=float(f.c.iloc[-1]), vix=float(f.vix.iloc[-1]), a=float(a[-1]), b=float(b[-1]), sd=float(f.sd.iloc[-1]), ac=float(c.iloc[-1]), stop=bool(c.iloc[-1] >= AC_MAX), target=float(s[-1]), prev=float(s[-2]), prev_day=f.index[-2].date())


def stop_price(px, w, limit=LIMIT):
    return None if not w or (w > 0 and limit / w >= 1) else px * (1 - limit / w)


def signal_text(q, now, held=None):
    v = advice(q["SOXX"], q["^VIX"].close, now); px = float(q["SOXL"].close.iloc[-1]); go = held is None or moves(held, v["target"], BAND); w = v["target"] if go else held; s = stop_price(px, w); out = []
    if v["live"]:
        out.append(f"上一個收盤 {v['prev_day']} 的目標部位:{v['prev']:+.1%} 權益")
    out.append(f"{'現在(盤中,以現價當收盤)' if v['live'] else '收盤'} {v['day']} SOXX {v['c']:.2f} VIX {v['vix']:.1f}:A 平均部位 {v['a']:+.2f}、B {v['b']:+.2f}、SOXL 日波動 {v['sd']:.1%} → 目標部位 {v['target']:+.1%} 權益(風險倍數 1)")
    out.append(f"停用條款:SOXX 近 {AC_YEARS} 年日報酬自相關 {v['ac']:+.2f} → A {'停用,目標部位只剩 B' if v['stop'] else '照常'}(門檻 {AC_MAX})")
    if held is not None:
        out.append(f"目前部位 {held:+.1%} → " + (f"調整到 {w:+.1%}" if go else f"差距不到 {BAND:.0%},不用動"))
    out.append(f"單日虧損上限 {LIMIT:.0%}(部位 {w:+.1%}):" + (f"SOXL {'跌' if w > 0 else '漲'}到 {s:.2f}(收盤價 {px:.2f})就全部平倉、停下來等你決定" if s else "部位太小,單日不可能賠到上限,不用掛"))
    if held is None:
        out.append(f"  實際部位和目標不同時(門檻內不調整),停損價 = 收盤價 × (1 − {LIMIT:.0%} ÷ 實際部位);可加 --held 直接算。每天收盤後要照新的收盤價重掛。")
    d, h = M.next_close(now); out.append(f"執行時點:{d} 紐約 {h - 1}:59(遇休市順延)。和目前部位差距不到 {BAND:.0%} 就不動;目標歸零或轉向立即動。只供觀察,不會下單。")
    return out, dict(v, move=go, after=w, stop_price=s)


SOURCES = (("SOXX", "SOXX"), ("^VIX", "%5EVIX"), ("SOXL", "SOXL"))


def held_arg(argv):
    if "--held" not in argv:
        return None
    try:
        v = float(argv[argv.index("--held") + 1])
    except (IndexError, ValueError):
        raise SystemExit("--held 後面要接數字,例如 0.12(多 12%)或 -0.05(空 5%)")
    if not abs(v) <= 3:
        raise SystemExit(f"--held {v:g} = 權益的 {v:.0%},應該是打錯了(12% 要寫 0.12)")
    return v


def signal():
    import time

    import soxl_fetch
    q = {}
    held = held_arg(sys.argv)
    for t, u in SOURCES:
        x = soxl_fetch.yahoo(u, "1d", period1=int(time.time()) - 2200 * 86400, period2=int(time.time())); x.index = pd.to_datetime(L.ny(x.ts, "s").dt.date.astype(str)).to_numpy(); q[t] = x[~x.index.duplicated(keep="last")]
    print("\n".join(signal_text(q, pd.Timestamp.now(tz=L.NY), held)[0]))


def selftest(stop=False):
    ok = []; near = lambda u, v, tol=1e-12: np.allclose(np.asarray(u, float), np.asarray(v, float), rtol=0, atol=tol)

    def chk(n, c):
        ok.append(bool(c)); print(("PASS " if c else "FAIL ") + n)
        if stop and not c:
            raise AssertionError(n)

    def patched(d, fn):
        keep = G.rd
        try:
            G.rd = lambda k: d[k]; return fn()
        finally:
            G.rd = keep
    chk("規格常數(登記 §3)", near([C1, FUND, TGT, CAP, RATIO, BAND, LIMIT, AC_MAX, AC_YEARS, MIN_ORDER], [.0007, .00039, .02, 1, 1.23, .25, .10, .10, 3, 5]) and VIX_TH == (20, 25, 30) and len(M.FAMILY) == 144 and len(PANIC) == 216 and len(set(PANIC)) == 216 and [(g[0], g[2]) for g in GROUPS] == [("美股組", False), ("海外組", True)] and (len(G.US), len(G.INTL)) == (13, 14))
    y = np.array([.02, -.01, -.02, .05, -.01]); r = rate(y); sh = .006 / np.sqrt(np.mean((y - .006) ** 2)); chk("Sharpe(252 日)、t、年化、回撤、MAR 手算", near([r["sharpe"], r["t"], r["ann"], r["mdd"], r["mar"]], [sh * 252 ** .5, sh * 5 ** .5, .03 * 252 / 5, .03, 50.4], 1e-9) and abs(mdd(np.array([-.05, .02])) - .05) < 1e-12)
    chk("複利手算", near(compound(np.array([.1, -.2, .1]), 2)[1], .4) and near(compound(np.full(252, .001), 1)[0], 1.001 ** 252 - 1))
    chk("p 值 = (1 + 假世界 ≥ 實際的個數) ÷ (1 + 個數)", near([pval(.5, [.1, .5, .7, .2]), pval(9, [1, 2, 3])], [3 / 5, 1 / 4]))
    u = lambda t0=2, t1=2, n=9, s=(.5, .4, .3): dict(before=dict(t=t0), after=dict(t=t1), both_positive=n, sharpe_all=dict(zip(("核心", "A", "B"), s))); g = [1.5, 1.6]
    chk("登記判定:每一項的門檻", [verdict(*q)[0] for q in ((u(), .005, g), (u(t0=1.6), .005, g), (u(t1=1.6), .005, g), (u(n=8), .005, g), (u(s=(.5, .6, .3)), .005, g), (u(s=(.5, .3, .6)), .005, g), (u(t0=1.6, n=8), .005, g), (u(), .011, g), (u(), .005, [1.49, 3]), (u(), .005, [2]))] == ["成立"] + ["成立但通用性有限"] * 5 + ["不成立"] * 4 and verdict(u(n=8), .005, g)[1] == [True, False, True, True, True])
    W4, R4, D4 = np.array([.5, .5, -.2, -.2, 0.]), np.array([0, .1, .02, -.05, .04]), np.array([0, 1, 3, 1, 1]); x, H = account(W4, R4, D4, band=.25, cost=.001); f1 = .00039
    chk("帳務手算:進場費、漂移不調整、多單資金費 × 日曆日、轉向、空單不付資金費、出場費", near(x, [-.5 * .001, .5 * .1 - .5 * f1, .55 * .02 - .55 * f1 * 3 - (.2 + .55 * 1.02) * .001, .2 * .05, -.19 * .04 - .19 * 1.04 * .001]) and near(H, [.5, .55, -.2, -.19, 0]))
    chk("一筆 = 空手到空手(轉向日的費用歸舊的一筆);沒出場的也算", near(episodes(x, H), [x[0] + x[1] + x[2], x[3] + x[4]]) and len(episodes(np.zeros(4), np.zeros(4))) == 0 and near(episodes(np.array([.1, .2]), np.array([1., 1])), [.3]))
    v = realised(W4, R4, D4, band=.25, cost=.001); chk("對帳單口徑:轉向 = 舊的一筆已實現、新的一筆重算;合計等於帳務損益", len(v) == 2 and near(v.sum(), x.sum()) and near(v[0], .05 + .011 - .5 * f1 - .55 * f1 * 3 - .5 * .001 - .55 * 1.02 * .001))
    chk("對帳單口徑:0.4 漲 50% 後減到 0.1 → 先實現 5/6;剩下的再漲 10% 後平倉", near(realised(np.array([.4, .1, 0.]), np.array([0, .5, .1]), np.zeros(3), band=.25, cost=0), [.2 * 5 / 6, .2 / 6 + .01]))
    v = realised(np.array([.4, .1, .1]), np.array([0, .5, .1]), np.zeros(3), band=.25, cost=.001); chk("對帳單口徑:期末沒平倉的也算一筆,手續費按比例攤", near(v, [(.2 - .0004) * 5 / 6 - .0005, (.2 - .0004) / 6 + .01]))
    chk("實際資金費:多付空收", near(account(np.array([.4, .4, -.4, 0]), np.zeros(4), np.array([0, 1, 1, 1]), cost=0, fund=np.array([0, .001, .002, .003]))[0], [0, -.0004, -.0008, .0012]))
    chk("調整門檻 = 差距 ÷ 目前與目標較大者 > 25%:0.5→0.65 不動、0.5→0.72 動、0.65→0.5 不動、歸零與轉向一定動", near(account(np.array([.5, .65, .72, .56, .01, 0, .01, -.01]), np.zeros(8), np.zeros(8), band=.25, cost=0)[1], [.5, .5, .72, .72, .01, 0, .01, -.01]) and moves(.65, .5, .25) is False and moves(.001, 0, 9) and moves(.01, -.01, 9))
    x3, H3, sk = small(np.array([.1, .1, .3, .2, 0, -.1]), np.zeros(6), np.zeros(6), 26, 1, cost=0); chk("小帳戶:2.6 USDT 開不了、7.8 USDT 可以、減倉與平倉不受限", near(H3, [0, 0, .3, .2, 0, 0]) and sk == .75)
    q = pd.DataFrame(dict(px=[100, 100, 90.], lo=[99, 80, 85.], hi=[101, 105, 95.])); chk("含盤中回撤:多單看最低、空單看最高,用昨天的部位", near([intraday_mdd(q, np.array([0, 0, -.05]), np.array([.5, .2, 0])), intraday_mdd(q, np.array([0, 0, .05]), np.array([-.5, -.2, 0]))], [.10, .025]) and near(swing(q), [[0, -.2, -.15], [0, .05, -.05]]))
    rng = np.random.default_rng(6); n = 400; wv, r, d = np.where(rng.random(n) < .5, 0, rng.normal(0, .4, n)), rng.normal(0, .04, n), np.ones(n); lo, hi = np.minimum(r, 0) - .01, np.maximum(r, 0) + .01
    chk("單日虧損上限:上限極大時和一般帳務逐日相同", near(guarded(wv, r, d, lo, hi, limit=9)[0], account(wv, r, d)[0]) and guarded(wv, r, d, lo, hi, limit=9)[1] == [])
    a5 = (np.array([.5, .5, .4, .4]), np.array([0, -.1, .05, .02]), np.array([0, 1, 1, 1])); LO, HI = np.array([0, -.3, 0, 0]), np.array([0, .01, .06, .03]); s1, h1 = guarded(*a5, LO, HI, limit=.1, slip=.02, halt=False, cost=.001); s2, h2 = guarded(*a5, LO, HI, limit=.1, slip=.02, cost=.001); s3, h3 = guarded(-a5[0], a5[1], a5[2], LO, HI + np.array([0, 0, .2, 0]), limit=.1, slip=.02, cost=.001)
    chk("單日虧損上限手算:多單看最低、空單看最高、成交更差、停下來 / 重新建立", h1 == [1] and near(s1[:3], [-.0005, -.1 - .5 * .021 - .5 * f1 - .0005, .5 * .05 - .5 * f1 - abs(.4 - .525) * .001 * (abs(.4 - .525) > .25 * .525)]) and h2 == [1] and near(s2, [-.0005, -.1 - .5 * .021 - .5 * f1, 0, 0]) and h3 == [2] and near(s3, [-.0005, .05, -.1 - .45 * .021, 0]))
    s4, h4 = guarded(np.array([.5, .5, .5]), np.array([0, .2, -.1]), np.zeros(3), np.array([0, 0, -.18]), np.array([0, .2, 0]), limit=.1, slip=0, cost=0); chk("單日虧損上限看實際部位(漲到 0.6),不是目標 0.5", h4 == [2] and near(s4, [0, .1, -.1]))
    q = pd.DataFrame(dict(px=[100, 100, 90.], lo=[99, 80, 85.], hi=[101, 105, 95.]), index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])); chk("盤中賠最多的一天:昨天的實際部位 × 今天最不利的漲跌", worst_swing(q, np.array([.5, .1, 0]))[0] == q.index[1].date() and near([worst_swing(q, np.array([.5, .1, 0]))[1], worst_swing(q, np.array([-.5, -.9, 0]))[1]], [-.1, -.025]))
    chk("停用條款:自相關 ≥ 0.10 的日子只剩 B;算不出來時照常;晚一天執行 = 用昨天的目標", near(stopped(np.array([.4, .4, .4]), np.array([.1, .1, .1]), np.array([.02, .04, .02]), [.0999, .10, np.nan]), [.523, .0615, .523]) and near(late([1, 2, 3]), [0, 1, 2]))
    chk("停損價:多單在下、空單在上、部位太小不用掛", near([stop_price(100, .5), stop_price(100, -.4)], [80, 125]) and stop_price(100, .08) is None and stop_price(100, .10) is None and stop_price(100, 0) is None and near(stop_price(100, -.05), 300))
    i = pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"]); vx = pd.Series([10., 11, 12], index=i[[0, 1, 3]]); chk("VIX 對齊:美股用同一天(缺的沿用前值);海外只用當地日期之前的", near(align_vix(i, vx), [10, 11, 11, 12]) and near(align_vix(i[1:], vx, lag=True), [10, 11, 11]))
    chk("日曆日:週末 3 天、連假 4 天", market(pd.DataFrame(dict(px=[1., 1, 1.1, 1]), index=pd.to_datetime(["2024-01-11", "2024-01-12", "2024-01-16", "2024-01-17"])))[1].tolist() == [0, 1, 4, 1])
    I = pd.bdate_range("1989-01-02", G.SEEN[1]); mk = lambda s: (lambda c: pd.DataFrame(dict(open=c, high=c * 1.01, low=c * .985, close=c)))(pd.Series(100 * np.exp(np.cumsum(rng.normal(0, s, len(I)))), index=I)); D = {k: mk(s) for k, s in (("^SOX", .02), ("SOXX", .021), ("SOXL", .06), ("X1", .012))}; D["^VIX"], D["^IRX"] = pd.DataFrame(dict(close=20 + 12 * np.sin(np.arange(len(I)) / 9.)), index=I), pd.DataFrame(dict(close=5.), index=I)
    p, q = patched(D, frames); chk("兩段資料:^SOX 合成三倍到 2010-03-10;之後訊號 SOXX、價格 SOXL;VIX 同一天", str(p.index[-1].date()) == "2010-03-10" and str(q.index[0].date()) == "2010-03-11" and str(p.index[0].date()) == "1994-05-04" and near(q.px, D["SOXL"].close.reindex(q.index)) and near(q.c, D["SOXX"].close.reindex(q.index)) and near(p.c, D["^SOX"].close.reindex(p.index)) and near(p.px.pct_change()[1:], 3 * p.c.pct_change()[1:] - (2 * .05 + .0095) / 252, 1e-9) and all(near(z.vix, D["^VIX"].close.reindex(z.index)) for z in (p, q)))
    c = D["^SOX"].close; i = c.index.get_loc(p.index[0]); chk("合成三倍的盤中高低 = 昨收 × (1 + 3 × 標的盤中漲跌);指標暖身用起點之前的資料", near(p.lo[1:] / p.px.shift(1)[1:] - 1, 3 * (D["^SOX"].low / c.shift(1) - 1).reindex(p.index)[1:], 1e-9) and near(p.hi[1:] / p.px.shift(1)[1:] - 1, 3 * (D["^SOX"].high / c.shift(1) - 1).reindex(p.index)[1:], 1e-9) and near(p.sma200.iloc[0], c.iloc[i - 199:i + 1].mean(), 1e-9) and near(q.lo, D["SOXL"].low.reindex(q.index)) and near(q.hi, D["SOXL"].high.reindex(q.index)))
    O, pf = patched(D, lambda: group(["X1"], True)); z = patched(D, lambda: build("X1", None, "1990-01-02", G.SEEN[1])); z["vix"] = [D["^VIX"].close.iloc[D["^VIX"].index.get_loc(k) - 1] for k in z.index]; X, h = account(core(z)[0], *market(z)); e = np.asarray(z.index < G.SEEN[0]); chk("外部市場:海外用前一個 VIX;PF 分前後兩段", near(O["核心"]["X1"], X) and near(pf["X1"], [L.pf(episodes(X[e], H_[e])) for e, H_ in ((e, h), (~e, h))]))
    one = D["X1"].iloc[:300]; z = patched({c: one for c in CHIPS}, lambda: basket("1989-01-02", "2000-01-01")); chk("9 檔等權:每檔都一樣時 = 那一檔", near(z.close / z.close.iloc[0], one.close / one.close.iloc[0], 1e-9) and near(z.low.iloc[5:] / z.close.iloc[5:], .985, 1e-9) and near(z.high.iloc[5:] / z.close.iloc[5:], 1.01, 1e-9))
    q = {c: mk(.01 + .003 * i) for i, c in enumerate(CHIPS)}; z = patched(q, lambda: basket("1989-01-02", "1990-01-01")); m_ = lambda k: np.mean([(q[c][k] / q[c].close.shift(1) - 1).iloc[1:200].to_numpy() for c in CHIPS], 0); chk("9 檔等權 = 各檔漲跌的平均(收盤、盤中高低)", near(z.close.pct_change().iloc[1:200], m_("close"), 1e-9) and near((z.high / z.close.shift(1) - 1).iloc[1:200], m_("high"), 1e-9) and near((z.low / z.close.shift(1) - 1).iloc[1:200], m_("low"), 1e-9))
    w = G.world(rng, 1500); f = indicators(w.h, w.l, w.c, w.vix); ref = M.more(G.feats(w.o, w.h, w.l, w.c, w.vix)); cols = ["ibs", "rsi2", "sma5", "sma50", "sma200", "z3", "z5", "run", "hh10", "ll10", "hh20", "ll20", "r1"]
    chk("指標:和 soxl_lab4 的寫法逐欄相同(暖身 200 日後)", np.allclose(f[cols].iloc[200:], ref[cols].iloc[200:], rtol=1e-8) and np.allclose(f.sd.iloc[200:], 3 * ref.rv20.iloc[200:] / 252 ** .5))
    see = w.c * (1 + rng.normal(0, .01, len(w))); g = indicators(w.h, w.l, w.c, w.vix, see); good = True
    for i in (250, 613, 999, 1499):
        c = w.c.iloc[:i + 1].copy(); c.iloc[-1] = see.iloc[i]; h, l = w.h.iloc[:i + 1].copy(), w.l.iloc[:i + 1].copy(); h.iloc[-1], l.iloc[-1] = max(h.iloc[-1], see.iloc[i]), min(l.iloc[-1], see.iloc[i]); z = M.more(G.feats(c, h, l, c, w.vix.iloc[:i + 1])).iloc[-1]; good &= np.allclose(g[cols].iloc[i].astype(float), z[cols].astype(float), rtol=1e-7)
    chk("指標:今天換成看到的價格 = 用『昨天以前真收盤 + 今天看到的』重算", good)
    a, b = averages(f); s = f.iloc[:700]; pa, pb = np.zeros((700, 144)), np.zeros((700, 216))

    def naive(e, x, mh, m):
        e, x = e.fillna(False).to_numpy(bool)[:m], x.fillna(False).to_numpy(bool)[:m] if x is not None else np.zeros(m, bool); p, out = -1, []
        for t in range(m):
            if p >= 0 and (x[t] or t - p >= mh):
                out.append((p, t)); p = -1
            if p < 0 and e[t]:
                p = t
        return out + ([(p, m)] if p >= 0 else [])
    panic = lambda f, k: (M.OSC[k[1]][0](f) & (f.vix > k[0]), M.EXIT[k[2]][0](f) if M.EXIT[k[2]][0] else None, M.EXIT[k[2]][2])
    for i, key in enumerate(M.FAMILY):
        for sd, e, x, mh in M.legs(s, key):
            for t0, t1 in naive(e, x, mh, 700):
                pa[t0:t1, i] += sd
    for i, k in enumerate(PANIC):
        for t0, t1 in naive(*panic(s, k), 700):
            pb[t0:t1, i] += 1
    chk(f"平均部位 = 逐條規則逐日重算({len(M.FAMILY)} + {len(PANIC)} 條)", near(a[:700], pa.mean(1)) and near(b[:700], pb.mean(1)) and (b > 0).any() and (a < 0).any() and (a > 0).any())
    cuts = [int(q) for q in np.flatnonzero((np.abs(a) > .1) | (b > .1))[[5, 40, 90, 150]]]; z = [averages(f.iloc[:q + 1]) for q in cuts]
    chk("最後一天的部位是真的(不是強制歸零):資料截到任一天,當天的 a / b = 用全部資料算的同一天", all(near([u_[0][-1], u_[1][-1]], [a[q], b[q]]) for u_, q in zip(z, cuts)) and any(abs(u_[0][-1]) > .1 for u_ in z))
    chk("B 只在 VIX > 20 進場:VIX 一直剛好 20 時 b = 0、20.1 時有部位;A 不受影響", averages(f.assign(vix=20.))[1].max() == 0 and averages(f.assign(vix=20.1))[1].max() > .1 and np.array_equal(averages(f.assign(vix=19.9))[0], a))
    t = w[["h", "l", "c", "vix"]].copy(); t.iloc[1000:] *= 1.3; u = core(indicators(t.h, t.l, t.c, t.vix)); v = core(f); chk("竄改未來不改變過去的目標部位", all(np.array_equal(p[:1000], q[:1000]) for p, q in zip(u, v)))
    chk("目標部位 = (a + 1.23 b) × min(1, 2% ÷ 日波動),沒有波動資料時為 0", np.allclose(v[0], (a + 1.23 * b) * np.nan_to_num(np.minimum(1, .02 / f.sd))) and scale([.01, .04, np.nan]).tolist() == [1, .5, 0] and np.allclose(v[1] + v[2], v[0]) and np.allclose(v[1], a * scale(f.sd)) and near(core(f, risk=2)[0], 2 * v[0]))
    f["px"] = w.px; k, out = scale(f.sd), []; px, dy = f.px.to_numpy(), f.index
    for lg, wt in (([z for key in M.FAMILY[::29] for z in M.legs(f, key)], 1 / 5), ([(1,) + panic(f, k_) for k_ in PANIC[::43]], 1.23 / 6)):
        out.append([wt * k[i] * (s_ * (px[min(j, 1499)] / px[i] - 1) - .00039 * (dy[min(j, 1499)] - dy[i]).days * (s_ > 0) - .0014) for s_, e, x, mh in lg for i, j in naive(e, x, mh, 1500) if i < 1499])
    keep = M.FAMILY, PANIC[:]
    try:
        M.FAMILY, PANIC[:] = M.FAMILY[::29], PANIC[::43]; q = per_rule(f)
    finally:
        M.FAMILY, PANIC[:] = keep
    chk("規則逐筆 PF:每筆扣來回成本與多單資金費、依當時縮放加權", near(q, [L.pf(out[0]), L.pf(out[1]), L.pf(out[0] + out[1])], 1e-9) and len(out[0]) > 50 and len(out[1]) > 20)
    cc = np.exp(np.cumsum(rng.normal(0, .01, 900))); rr = np.diff(np.log(cc)); chk("自相關手算(近 3 年 = 756 日)", abs(autocorr(pd.Series(cc)).iloc[-1] - np.corrcoef(rr[-756:], rr[-757:-1])[0, 1]) < 1e-9)
    e, e2 = rng.normal(0, .02, 1300), rng.normal(0, .02, 1300)
    for t in range(1, 1300):
        e[t] += .3 * e[t - 1]; e2[t] -= .15 * e2[t - 1]
    J = pd.bdate_range("2019-01-01", periods=1300); good, both = [], {}
    for r_, st in ((e, True), (e2, False)):
        c = pd.Series(100 * np.exp(np.cumsum(r_)), index=J); z = pd.DataFrame(dict(high=c * (1 + .01 * rng.random(1300)), low=c * (1 - .01 * rng.random(1300)), close=c)); vx = pd.Series(18 + 14 * np.sin(np.arange(1300) / 7.), index=J); w3 = core(indicators(z.high, z.low, z.close, vx)); both[st] = z, w3; i = [t for t in range(900, 1299) if abs(w3[1][t]) > .02 and w3[2][t] > .02 and abs(w3[1][t - 1]) > .02 and J[t].strftime("%m-%d") not in ("07-03", "12-24")][3]; now = pd.Timestamp(J[i]).tz_localize(L.NY)
        v = [advice(z.iloc[:i + 1], vx, now + pd.Timedelta(hours=k)) for k in (15, 16)] + [advice(z.iloc[:i + 1], vx, now + pd.Timedelta(hours=34))]; good += [[q["live"] for q in v] == [True, False, False], all(q["stop"] == st for q in v), near([v[0]["target"], v[0]["prev"]], [w3[2 if st else 0][i], w3[2 if st else 0][i - 1]]), v[0]["prev_day"] == J[i - 1].date(), near([v[0][k] for k in ("a", "b", "vix", "c", "sd")], [q[i] for q in averages(indicators(z.high, z.low, z.close, vx))] + [vx.iloc[i], c.iloc[i], indicators(z.high, z.low, z.close, vx).sd.iloc[i]], 1e-9)]
    chk("今日建議:盤中 / 收盤判斷、自相關 ≥ 0.10 時目標只剩 B、前一日的目標、顯示的 A / B / VIX / 波動", all(good))
    try:
        advice(z.iloc[:600], vx, now); q = False
    except SystemExit:
        q = True
    chk("今日建議:歷史不足 3 年時停下來,不當成「照常」", q); yl = pd.DataFrame(dict(close=50 + np.arange(1300) / 10.), index=J); good = []; at = lambda t, held=None, z=z, hour=17: signal_text({"SOXX": z.iloc[:t + 1], "^VIX": vx.to_frame("close"), "SOXL": yl.iloc[:t + 1]}, pd.Timestamp(J[t]).tz_localize(L.NY) + pd.Timedelta(hours=hour), held); pick = lambda ok_: next(t for t in range(900, 1290) if ok_(w3[0][t]) and abs(w3[0][t] - w3[0][t - 1]) > .02)
    for t, word in ((pick(lambda k: k > .13), "跌到"), (pick(lambda k: k < -.05), "漲到")):
        w0, px = w3[0][t], 50 + t / 10; o1, v1 = at(t); o2, v2 = at(t, 1.2 * w0); o3, v3 = at(t, .5 * w0); tx = lambda o: next(k for k in o if k.startswith("單日虧損上限")); good += [near(v1["stop_price"], px * (1 - .1 / w0), 1e-9), f"SOXL {word} {px * (1 - .1 / w0):.2f}" in tx(o1), not v2["move"] and near(v2["stop_price"], px * (1 - .1 / (1.2 * w0)), 1e-9), any("不用動" in k for k in o2), v3["move"] and near(v3["after"], w0) and any(f"調整到 {w0:+.1%}" in k for k in o3)]
    chk("--signal 的文字:停損價用 SOXL 收盤與實際部位(沒動 = 目前部位,有動 = 目標)、跌 / 漲方向、要不要調整", all(good))
    t = pick(lambda k: .02 < k < .09); o1 = at(t)[0]; t2 = next(t for t in range(900, 1290) if abs(both[True][1][1][t]) > .02 and abs(both[True][1][2][t] - both[True][1][2][t - 1]) > .01 and J[t].strftime("%m-%d") not in ("07-03", "12-24")); o2, o3 = at(t2, z=both[True][0])[0], at(t2, z=both[True][0], hour=10)[0]; line = lambda o, k: next(q for q in o if q.startswith(k))
    chk("--signal 的文字:小部位不用掛停損、停用 / 照常、公式提示、盤中多印上一個收盤的目標", "不用掛" in line(o1, "單日虧損上限") and "照常" in line(o1, "停用條款") and "停用,目標部位只剩 B" in line(o2, "停用條款") and any("÷ 實際部位" in q for q in o1) and not o2[0].startswith("上一個收盤") and o3[0].startswith("上一個收盤") and f"目標部位:{both[True][1][2][t2 - 1]:+.1%} 權益" in o3[0])

    def stops(fn, *a_):
        try:
            fn(*a_); return False
        except SystemExit:
            return True
    chk("--held:讀得到、沒給就是 None、把 12% 打成 12 或漏打數字會停下來;抓的是 SOXX / VIX / SOXL", held_arg(["x", "--signal", "--held", "-0.05"]) == -.05 and held_arg(["x", "--signal"]) is None and all(stops(held_arg, ["x", "--held"] + q) for q in (["12"], ["-7"], ["nan"], ["abc"], [])) and SOURCES == (("SOXX", "SOXX"), ("^VIX", "%5EVIX"), ("SOXL", "SOXL")))
    q = {k: np.asarray(fn(f, a, b), float) for k, fn in BENCH}; chk("對照組都用同樣的波動縮放", near(q["核心"], core(f)[0]) and near(q["一直抱 SOXL"], scale(f.sd)) and near(q["VIX > 20/25/30 就抱(平均)"], scale(f.sd) * ((f.vix > 20).astype(int) + (f.vix > 25) + (f.vix > 30)).to_numpy() / 3) and near(q["SMA200 上就抱"], np.where(f.c > f.sma200, scale(f.sd), 0)))
    chk("停用條款的反應天數", (lambda n: n is not None and 10 < n < 760 and near(pd.Series(np.r_[rr[-756:], e]).rolling(756).corr(pd.Series(np.r_[rr[-756:], e]).shift(1)).iloc[756:756 + n].ge(.1).to_numpy(), [0] * (n - 1) + [1]))(react(rr[-756:], e)) and react(rr[-756:], e2) is None)
    J = pd.bdate_range("2019-01-01", periods=600); z = G.world(rng, 600).set_index(J); x = pd.DataFrame(dict(high=z.h, low=z.l, close=z.c)); y = z.px * 7; w0 = core(indicators(x.high, x.low, x.close, z.vix))[0]; i = max(t for t in range(400, 590) if min(abs(w0[t - 1]), abs(w0[t - 2])) > .03); last, mv = J[i:i + 4], (-.15, .12, -.18, .10); bar = []
    for q, m_ in zip(last, mv):
        for m in range(570, 961):
            c = float(y.shift(1)[q]) * (1 + m_ * (m - 569) / 391); bar.append((int((q + pd.Timedelta(minutes=m)).tz_localize(L.NY).value // 10 ** 6), c * 1.0001, c * .9999, c))
    k = pd.DataFrame(bar, columns=["open_time", "high", "low", "close"]); ft = np.arange(k.open_time.iloc[0] - 86400000, k.open_time.iloc[-1] + 86400000, 28800000) // 28800000 * 28800000; ft = np.sort(np.r_[ft, int((last[2] + pd.Timedelta(hours=16)).tz_localize(L.NY).value // 10 ** 6)]); fr = 1e-5 * (1 + np.arange(len(ft))); d = perp_frame(k, x, y, z.vix, ft, fr); px = lambda q, m_, m: float(y.shift(1)[q]) * (1 + m_ * (m - 569) / 391); good = []
    for q, m_ in zip(last, mv):
        i = J.get_loc(q); s = x.iloc[:i + 1].copy(); s.iloc[-1, 2] = float(x.close.iloc[i - 1]) * (1 + (px(q, m_, 958) / float(y.iloc[i - 1]) - 1) / 3); s.iloc[-1, 0], s.iloc[-1, 1] = max(s.iloc[-1, 0], s.iloc[-1, 2]), min(s.iloc[-1, 1], s.iloc[-1, 2])
        se = x.close.iloc[:i + 1].copy(); [se.__setitem__(q2, float(x.close.shift(1)[q2]) * (1 + (px(q2, m2, 958) / float(y.shift(1)[q2]) - 1) / 3)) for q2, m2 in zip(last, mv) if q2 <= q]; good.append(near(d.target[q], core(indicators(x.high.iloc[:i + 1], x.low.iloc[:i + 1], x.close.iloc[:i + 1], z.vix.iloc[:i + 1], se))[0][-1]))
    f0 = [px(q, m_, 959) for q, m_ in zip(last, mv)]; tt = [int((q + pd.Timedelta(hours=16)).tz_localize(L.NY).value // 10 ** 6) for q in last]
    chk("永續:訊號只用 15:59:00 已知價推估、成交 = 15:59 那根收盤、資金費 = 兩次成交之間各期相加(正 = 多單付)", len(d) == 4 and all(good) and d.target.abs().max() > .02 and near(d.ret, [0] + [f0[i] / f0[i - 1] - 1 for i in (1, 2, 3)], 1e-9) and near(d.fund, [0] + [fr[(ft > tt[i - 1]) & (ft <= tt[i])].sum() for i in (1, 2, 3)]) and d.fund.iloc[1:].min() > 0)
    wv, r, d = np.zeros(50), np.zeros(50), np.ones(50); wv[10:12], r[12] = .5, .1; z = approx(wv, r, d); chk("旋轉對照的近似損益:部位隔天才賺、進出各付一次費", near([z[12], z[10], z[11], z[13:].sum()], [.05 - .5 * FUND - .5 * C1, -.5 * C1, -.5 * FUND, 0]))
    x = rng.normal(.0005, .01, 5000); q, q5 = mar_boot(x, 5, reps=300), mar_boot(x, 5, .5, reps=300); chk("重抽樣:平均報酬打 5 折 → 年化中位約減半", abs(q["ann"][1] - x.mean() * 252) < .03 and abs((q["ann"][1] - q5["ann"][1]) - x.mean() * 126) < 1e-9 and q["mar"][0] < q["mar"][1] < q["mar"][2])
    q = mar_boot(np.tile(np.r_[np.full(60, .01), np.full(60, -.01)], 40), 1, reps=300); chk("重抽樣:60 日一段,保留連續漲跌(拆成一天一天抽,回撤會小很多)", q["mdd"][1] > .45)
    q = pd.bdate_range("1979-06-01", "1995-06-30"); J = pd.DatetimeIndex(np.concatenate([q] + [pd.bdate_range(f"{t}-01-02", periods=45) for t in range(1996, 2027)])); D = {}; hit = pd.Series(1., index=J); hit["1987-10-13":"1987-10-16"] = .97; hit["1987-10-19"] = .8
    for i, k in enumerate(CHIPS + ("^GSPC", "^NDX", "^RUT", "^SOX", "SOXX", "SOXL")):
        e = rng.normal(0, .012 + .001 * i, len(J)); e[1:] += .3 * e[:-1] * (k in CHIPS)
        c = pd.Series(100 * np.exp(np.cumsum(e)), index=J) * hit.cumprod(); D[k] = pd.DataFrame(dict(high=c * 1.01, low=c * .985, close=c))
    D["^VIX"], D["^IRX"], VX = pd.DataFrame(dict(close=20 + 12 * np.sin(np.arange(len(J)) / 9.)), index=J)[J >= "1990-01-02"], pd.DataFrame(dict(close=5.), index=J), pd.Series(24 + 14 * np.sin(np.arange(len(J)) / 5.), index=J); VX["1987-10-12":"1987-10-23"] = 40.

    def report(fn, *a):
        got, keep = {}, dict(save=save, vxo=vxo)
        try:
            globals().update(save=lambda n, d, index=False: got.__setitem__(n, d), vxo=lambda: VX)
            with contextlib.redirect_stdout(io.StringIO()):
                patched(D, lambda: fn(*a))
        finally:
            globals().update(keep)
        return got
    f2 = patched(D, lambda: [build("^SOX", None, "1995-06-01", G.SEALED[1]), build("SOXX", "SOXL", *G.SEEN)]); w2, m2 = [core(q)[0] for q in f2], [market(q) for q in f2]; S = lambda w, m, c=.0007: rate(account(w, *m, cost=c)[0])["sharpe"]; got = report(run); q = [got["g10_results.json"][k]["核心"] for k in ("1995–2010 合成三倍", "2010–2026 SOXL")]
    chk("--run:第一段從 1995-06 起算、壓力成本 0.30%、晚一天、對帳單 PF", all(near([k["sharpe"], k["stress"]["sharpe"], k["late"]["sharpe"], k["pf_statement"]], [S(w, m), S(w, m, .0015), S(np.r_[0, w[:-1]], m), L.pf(realised(w, *m))], 1e-9) for k, w, m in zip(q, w2, m2)) and got["g10_daily.csv"].day.iloc[0] == f2[0].index[0] >= pd.Timestamp("1995-06-01") and len(got["g10_daily.csv"]) == len(f2[0]) + len(f2[1]))
    got = report(null, 15)["g10_null.json"]; r2 = np.random.default_rng(1); s = lambda v: v.mean() / v.std() * 252 ** .5; v = []
    for _ in range(15):
        q = [approx(np.roll(w, r2.integers(60, len(w) - 60)), *m) for w, m in zip(w2, m2)]; v.append([s(q[0]), s(q[1]), s(np.concatenate(q))])
    chk("--null:兩段都各自平移、合計 = 兩段接起來", near([[k["null_median"], k["null_max"]] for k in got.values()], np.c_[np.median(v, 0), np.max(v, 0)], 1e-9))
    got = report(crash)["g10_crash.json"]; ch = patched(D, lambda: basket("1980-01-01", "1995-05-31")); f = patched(D, lambda: triple(indicators(ch.high, ch.low, ch.close, VX.reindex(ch.index)), ch)); f = f[(f.index >= "1986-01-02") & (f.index <= "1989-12-29")]; x = pd.Series(account(core(f)[0], *market(f))[0], index=f.index); q = got["1987"]["9 檔半導體等權"]; z = [len(guarded(w, *m, *swing(k), limit=.04, halt=False)[1]) for w, m, k in zip(w2, m2, f2)]
    chk("--crash:1987 用 VXO、當天與兩週、放回歷史時觸發後會恢復", near([q["day"], q["weeks"]], [x["1987-10-19"], x["1987-10-12":"1987-10-23"].sum()], 1e-9) and abs(core(f)[2]).max() > .02 and [k["hits"] for k in got["單日虧損上限"]["4%"]] == z and max(z) > 1 and all(q["limit"][f"{h}/{k}"][0][:1] == ["1987-10-19"] and near(q["limit"][f"{h}/{k}"][1], guarded(*(v[(f.index >= "1987-09-01") & (f.index <= "1987-10-23")] for v in (core(f)[0],) + market(f) + swing(f)), slip=s, halt=h == "停下來")[0].min(), 1e-9) for h in ("停下來", "當天恢復") for k, s in (("1%", .01), ("10%", .1))) and len(q["limit"]["停下來/1%"][0]) == 1)
    M_ = (f.index >= "1987-09-01") & (f.index <= "1987-10-23"); y = [pd.Series(guarded(*(v[M_] for v in (core(f)[0],) + market(f) + swing(f)), slip=.01, halt=h)[0], index=f.index[M_])["1987-10-12":].sum() for h in (True, False)]; f = patched(D, lambda: triple(indicators(ch.high, ch.low, ch.close, ch.close * 0 + 10), ch)); xa = account(core(f)[1], *market(f))[0]; r_ = np.log(ch.close).diff().fillna(0).to_numpy(); old = np.log(D["SOXX"].close[D["SOXX"].index <= G.SEEN[1]]).diff().dropna().to_numpy()[-756:]; z = []
    for t in (1983, 1988):
        i = int(np.searchsorted(f.index, pd.Timestamp(t, 1, 1))); n = react(old, r_[i:]); z.append(n is not None and got["反應"][t][0] == n and near(got["反應"][t][1], xa[i:i + n].sum(), 1e-9) and abs(xa[i:i + n].sum()) > .001)
    chk("--crash:有上限的兩週合計從 10-12 起算、標普與那斯達克沒有放反、停用條款反應期間的損益", near([q["limit"]["停下來/1%"][2], q["limit"]["當天恢復/1%"][2]], y, 1e-9) and all(near(got["1987"][k]["day"], patched(D, lambda: case87(D[k], VX))["day"], 1e-12) for k in ("^GSPC", "^NDX")) and abs(got["1987"]["^GSPC"]["day"] - got["1987"]["^NDX"]["day"]) > 1e-6 and all(z))
    S0, S1 = [], []
    for _ in range(10):
        z = G.world(rng, 1500); q = indicators(z.h, z.l, z.c, z.vix); S0.append(rate(account(core(q)[0], z.px.pct_change().fillna(0).to_numpy(), np.zeros(1500), cost=0)[0])["sharpe"]); z = G.world(rng, 1500, rev=.01); q = indicators(z.h, z.l, z.c, z.vix); S1.append(rate(account(core(q)[0], z.px.pct_change().fillna(0).to_numpy(), np.zeros(1500))[0])["sharpe"])
    tt = np.mean(S0) / (np.std(S0) / 10 ** .5); chk(f"無優勢世界 S 平均 {np.mean(S0):+.2f}(t={tt:+.1f});植入收低反彈後 {np.mean(S1):+.2f}", abs(tt) < 3.5 and np.mean(S1) > 1)
    print(f"soxl_lab5: {sum(ok)}/{len(ok)} 通過")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = next((f for n, f in (("--selftest", selftest), ("--run", run), ("--null", null), ("--external", external), ("--robust", robust), ("--crash", crash), ("--perp", perp), ("--signal", signal)) if n in sys.argv), None)
    sys.exit(cmd() if cmd else print(__doc__))
