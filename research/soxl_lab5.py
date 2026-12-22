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
AC_YEARS, AC_MAX, MIN_ORDER = 3, .10, 5.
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
    n = len(f); f = pd.concat([f, f.iloc[[-1]].set_axis([f.index[-1] + pd.Timedelta(days=1)])]); da, db = np.zeros(n + 2), np.zeros(n + 2)
    for key in M.FAMILY:
        for s, e, x, mh in M.legs(f, key):
            I, J = M.fast(f, e, x, mh, s); np.add.at(da, I, s); np.add.at(da, J, -s)
    for v, o, x in PANIC:
        I, J = M.fast(f, M.OSC[o][0](f) & (f.vix > v), M.EXIT[x][0](f) if M.EXIT[x][0] else None, M.EXIT[x][2], 1); np.add.at(db, I, 1); np.add.at(db, J, -1)
    return np.cumsum(da)[:n] / len(M.FAMILY), np.cumsum(db)[:n] / len(PANIC)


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


def mdd(x):
    e = np.cumsum(x); return float((np.maximum.accumulate(np.maximum(e, 0)) - e).max())


def rate(x, H=None):
    y = len(x) / 252; m = max(mdd(x), 1e-12); r = dict(sharpe=float(x.mean() / x.std() * 252 ** .5), ann=float(x.sum() / y), mdd=m, mar=float(x.sum() / y / m), t=float(x.mean() / x.std() * len(x) ** .5))
    if H is not None:
        v = episodes(x, H); r.update(pf=L.pf(v), n=len(v), worst=float(v.min()), win=float((v > 0).mean()), expo=float(np.abs(H).mean()), turn=float(np.abs(np.diff(H)).sum() / y))
    return r


def txt(r):
    return f"S={r['sharpe']:+.2f} 年化={r['ann']:+.1%} 回撤={r['mdd']:.1%} MAR={r['mar']:+.2f}" + (f" PF={r['pf']:.2f}(n{r['n']}) 勝率={r['win']:.0%} 最差一段={r['worst']:+.1%} 平均曝險={r['expo']:.0%} 週轉={r['turn']:.0f}倍/年" if "pf" in r else "")


def build(under, lev, a, b, see=None):
    x = G.cut(G.rd(under), "1900", b); v = G.rd("^VIX").close.reindex(x.index).ffill(); f = indicators(x.high, x.low, x.close, v, see)
    if lev is None:
        f["px"] = G.synth3(x.close, G.rd("^IRX").close.reindex(x.index, method="ffill").fillna(0) / 100); f["lo"], f["hi"] = (f.px.shift(1) * (1 + 3 * (q / x.close.shift(1) - 1)) for q in (x.low, x.high))
    else:
        f = f.join(G.rd(lev)[["close", "low", "high"]].set_axis(["px", "lo", "hi"], axis=1), how="inner")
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


def save(n, d):
    with open(os.path.join(OUT, n), "w", encoding="utf-8", newline="\n") as q:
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
                q["mdd_intraday"] = intraday_mdd(f, x, H); s, Hs = account(w, r, d, cost=L.COST["stress"] / 2); q["stress"] = rate(s, Hs); z, Hz = account(np.r_[0, w[:-1]], r, d); q["late"] = rate(z, Hz); logs.append(pd.DataFrame(dict(day=f.index, target=w, held=H, pnl=x)))
            print(f"{n} {k}: {txt(q)}")
            if k == "核心":
                print(f"      PF 口徑:對帳單(每次減倉 / 平倉){q['pf_statement']:.2f}(n{q['n_statement']},勝率 {q['win_statement']:.0%};來回 0.30% 時 {q['pf_statement_stress']:.2f})、360 條規則逐筆 {q['pf_rules'][2]:.2f}(A {q['pf_rules'][0]:.2f} / B {q['pf_rules'][1]:.2f})、逐日 {q['pf_daily']:.2f}")
                print(f"      含盤中回撤 {q['mdd_intraday']:.1%};來回成本 0.30%:S={q['stress']['sharpe']:+.2f} MAR={q['stress']['mar']:+.2f} PF={q['stress']['pf']:.2f};晚一天執行:S={q['late']['sharpe']:+.2f} MAR={q['late']['mar']:+.2f} PF={q['late']['pf']:.2f}")
    print("A / B 日損益相關:", " / ".join(f"{np.corrcoef(a[0], b[0])[0, 1]:+.2f}" for a, b in zip(X["A"], X["B"])))
    x = np.concatenate([q[0] for q in X["核心"]]); res["合計"] = rate(x); print("合計 1995–2026 核心:", txt(res["合計"]))
    lg = pd.concat(logs); y = lg.day.dt.year; res["逐年"] = {int(k): float(v) for k, v in lg.pnl.groupby(y).sum().items()}; print("逐年(%):", " ".join(f"{k}:{v:+.0%}" for k, v in res["逐年"].items()), f"|正的年份 {sum(v > 0 for v in res['逐年'].values())}/{len(res['逐年'])}")
    res["分期"] = {f"{a}–{b}": rate(lg.pnl[(y >= a) & (y <= b)].to_numpy()) for a, b in ERAS}; print("分期:", "  ".join(f"{k}: S{v['sharpe']:+.2f} MAR{v['mar']:+.2f}" for k, v in res["分期"].items()))
    res["複利"] = {f"{k}倍": {n: compound(v, k) for n, v in (("1995–2026", x), ("2010–2026", X["核心"][1][0]))} for k in (1, 2, 3, 4)}; print("風險倍數 → 複利年化 / 最大回撤(1995–2026 | 2010–2026):", "  ".join(f"{k}: {v['1995–2026'][0]:+.0%}/{v['1995–2026'][1]:.0%} | {v['2010–2026'][0]:+.0%}/{v['2010–2026'][1]:.0%}" for k, v in res["複利"].items()))
    lg.to_csv(os.path.join(OUT, "g10_daily.csv"), index=False, lineterminator="\n", float_format="%.8g"); save("g10_results.json", res)


def approx(w, r, d):
    x = np.zeros_like(w); x[1:] = w[:-1] * r[1:] - np.maximum(w[:-1], 0) * FUND * d[1:]; return x - C1 * np.abs(np.diff(w, prepend=0))


def null(reps=2000, seed=1):
    fr = frames(); rng = np.random.default_rng(seed); P = []
    for f in (fr[0][fr[0].index >= "1995-06-01"], fr[1]):
        P.append((core(f)[0],) + market(f))
    s = lambda v: v.mean() / v.std() * 252 ** .5; real = [s(approx(*p)) for p in P] + [s(np.concatenate([approx(*p) for p in P]))]; v = []
    for _ in range(reps):
        q = [approx(np.roll(w, rng.integers(60, len(w) - 60)), r, d) for w, r, d in P]; v.append([s(q[0]), s(q[1]), s(np.concatenate(q))])
    v = np.array(v); res = {n: dict(sharpe=float(a), p=float((1 + (z >= a).sum()) / (1 + reps)), null_median=float(np.median(z)), null_max=float(z.max())) for n, a, z in zip(("1995–2010", "2010–2026", "合計"), real, v.T)}
    for n, q in res.items():
        print(f"旋轉對照 {n}: 實際 S={q['sharpe']:+.2f},{reps} 個假世界中位 {q['null_median']:+.2f}、最高 {q['null_max']:+.2f} → p={q['p']:.4f}")
    save("g10_null.json", res)


def group(names, vix_lag=False):
    out = {k: {} for k in ("核心", "A", "B")}; pf = {}
    for t in names:
        f = build(t, None, "1990-01-02", G.SEEN[1])
        if vix_lag:
            x = G.cut(G.rd(t), "1900", G.SEEN[1]); v = G.rd("^VIX").close.reindex(x.index - pd.Timedelta(days=1), method="ffill", limit=7).set_axis(x.index); f["vix"] = v.reindex(f.index)
        r, d = market(f)
        for k, w in zip(out, core(f)):
            x, H = account(w, r, d); out[k][t] = pd.Series(x, index=f.index)
            if k == "核心":
                o = f.index < G.SEEN[0]; pf[t] = [L.pf(episodes(x[q], H[q])) for q in (o, ~o)]
    return {k: pd.DataFrame(v) for k, v in out.items()}, pf


def external():
    res = {}
    for g, names in (("美股組", G.US), ("海外組", G.INTL)):
        D, pf = group(names, g == "海外組"); old = D["核心"].index < G.SEEN[0]; S = lambda v: float(v.mean() / v.std() * 252 ** .5)
        q = pd.DataFrame({"S 前": D["核心"][old].apply(S), "S 後": D["核心"][~old].apply(S), "PF 前": {k: v[0] for k, v in pf.items()}, "PF 後": {k: v[1] for k, v in pf.items()}, "S 全": D["核心"].apply(S), "S 只A": D["A"].apply(S), "S 只B": D["B"].apply(S)})
        print(f"\n== {g}(各自合成三倍,1990 ~ 2010-03 / 2010-03 ~ 2026)\n" + q.round(2).to_string()); av = {k: v.mean(axis=1).fillna(0) for k, v in D.items()}
        r = {n: rate(av["核心"][m].to_numpy()) for n, m in (("前", old), ("後", ~old))}; al = {k: S(v) for k, v in av.items()}; both = int(((q["S 前"] > 0) & (q["S 後"] > 0)).sum())
        print(f"  等權平均:前 {txt(r['前'])} t={r['前']['t']:+.1f} | 後 {txt(r['後'])} t={r['後']['t']:+.1f};全期 S 核心 {al['核心']:.2f}、只 A {al['A']:.2f}、只 B {al['B']:.2f};兩段都 > 0:{both}/{len(q)} 檔")
        res[g] = dict(table=q.to_dict("index"), before=r["前"], after=r["後"], sharpe_all=al, both_positive=both)
    u = res["美股組"]; ok = [u["before"]["t"] > 1.65 and u["after"]["t"] > 1.65, u["both_positive"] >= 9, u["sharpe_all"]["核心"] > max(u["sharpe_all"]["A"], u["sharpe_all"]["B"])]
    with open(os.path.join(OUT, "g10_null.json"), encoding="utf-8") as h:
        p = json.load(h)["合計"]["p"]
    with open(os.path.join(OUT, "g10_results.json"), encoding="utf-8") as h:
        st = [v["核心"]["stress"]["pf"] for k, v in json.load(h).items() if k[:2] in ("19", "20") and isinstance(v, dict) and "核心" in v]
    ok += [p < .01, len(st) == 2 and min(st) >= 1.5]; word = "成立" if all(ok) else "成立但通用性有限" if ok[3] and ok[4] and sum(ok[:3]) >= 2 else "不成立"
    res["verdict"] = dict(word=word, tests=[bool(x) for x in ok]); print(f"\n== 登記判定:「{word}」(1~5 = {[bool(x) for x in ok]};旋轉 p={p:.4f};壓力成本 PF={[round(x, 2) for x in st]})"); save("g10_external.json", res)


def mar_boot(x, years, cut=1., reps=2000, block=60, seed=2):
    rng = np.random.default_rng(seed); z = x - x.mean() * (1 - cut); n = int(years * 252); s = rng.integers(0, len(z) - block, (reps, n // block + 1)); i = (s[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    e = np.cumsum(z[i], 1); m = (np.maximum.accumulate(np.maximum(e, 0), 1) - e).max(1); a = e[:, -1] / years; return {k: [float(q) for q in np.percentile(v, [10, 50, 90])] for k, v in (("mar", a / m), ("ann", a), ("mdd", m))}


def robust():
    fr = frames(); fr[0] = fr[0][fr[0].index >= "1995-06-01"]; res = {}; ab = [averages(f) for f in fr]; mk = [market(f) for f in fr]

    def two(n, fn, **kw):
        q = [rate(*account(fn(f, a, b), r, d, **kw)) for f, (a, b), (r, d) in zip(fr, ab, mk)]; res[n] = q; print(f"  {n:26s} " + " | ".join(f"S{v['sharpe']:+.2f} MAR{v['mar']:+.2f} PF{v['pf']:.2f}" for v in q))
    print("-- 敏感度(1995–2010 | 2010–2026)"); base = lambda f, a, b: (a + RATIO * b) * scale(f.sd); two("規格", base)
    for r in (.5, .8, 2.):
        two(f"B 的倍數 {r}", lambda f, a, b: (a + r * b) * scale(f.sd))
    two("固定名目(不看波動)", lambda f, a, b: (a + RATIO * b) * .35 * (f.sd > 0)); two("波動目標 3%", lambda f, a, b: (a + RATIO * b) * np.nan_to_num(np.minimum(1, .03 / f.sd)))
    two("門檻 0%", base, band=0.); two("門檻 50%", base, band=.5); two("單邊成本 0.25%", base, cost=.0025); two("部位取 0.25 的倍數", lambda f, a, b: np.round((a + RATIO * b) * 4) / 4 * scale(f.sd))
    print("-- 15:59 執行誤差:訊號看到的 SOXX 收盤誤差 0.22%、成交價誤差 0.20%"); sim = []
    x0 = [G.cut(G.rd(t), "1900", b) for t, b in (("^SOX", G.SEALED[1]), ("SOXX", G.SEEN[1]))]; rng = np.random.default_rng(3)
    for _ in range(20):
        q = []
        for (t, lev, a, b), x, f in zip((("^SOX", None, "1995-06-01", G.SEALED[1]), ("SOXX", "SOXL") + G.SEEN), x0, fr):
            g = build(t, lev, a, b, see=x.close * (1 + rng.normal(0, .0022, len(x)))); z = f.assign(px=f.px * (1 + rng.normal(0, .0020, len(f)))); r, d = market(z); q.append(rate(*account(core(g)[0], r, d)))
        sim.append([(v["sharpe"], v["mar"], v["pf"]) for v in q])
    sim = np.array(sim); res["執行誤差"] = {n: dict(sharpe=float(np.median(sim[:, k, 0])), mar=float(np.median(sim[:, k, 1])), pf=float(np.median(sim[:, k, 2])), pf_min=float(sim[:, k, 2].min())) for k, n in enumerate(("1995–2010", "2010–2026"))}; print("  ", res["執行誤差"])
    print("-- 換資料來源:訊號與價格都用 SMH 日線合成三倍 2001–2010"); f = build("SMH", None, "2001-04-02", G.SEALED[1]); r, d = market(f); q = rate(*account(core(f)[0], r, d)); g = fr[0][fr[0].index >= "2001-04-02"]; q2 = rate(*account(core(g)[0], *market(g))); res["SMH"] = [q, q2]; print(f"   SMH {txt(q)}\n   同期 ^SOX {txt(q2)}")
    ch = pd.DataFrame({c: G.rd(c).close for c in ("INTC", "AMD", "TXN", "AMAT", "ADI", "KLAC", "MU", "LRCX", "TER")}); ch = ch[(ch.index >= "1980-01-01") & (ch.index <= "1994-05-03")]; e = (1 + ch.pct_change(fill_method=None).clip(-.5, 1).mean(axis=1).fillna(0)).cumprod()
    f = indicators(e, e, e, e * 0 + 10.); f["px"] = G.synth3(e, G.rd("^IRX").close.reindex(e.index, method="ffill") / 100); r, d = market(f); q = rate(*account(core(f)[1], r, d)); res["1980–1994 只有 A(收盤價,無 IBS)"] = q; print(f"-- 1980–1994 半導體 9 檔等權,只有 A(沒有高低價,IBS 類不觸發):{txt(q)}")
    print("-- 停用條款(近 3 / 5 年自相關 ≥ 0.10 停 A):1995–2010 | 2010–2026")
    for y in (3, 5):
        ac = [autocorr(G.rd(t).close, y).reindex(f.index) for t, f in zip(("^SOX", "SOXX"), fr)]; q = [rate(*account((a * ~(c >= AC_MAX) + RATIO * b) * scale(f.sd), r, d)) for f, (a, b), (r, d), c in zip(fr, ab, mk, ac)]; res[f"停用條款 {y} 年"] = q; print(f"   近 {y} 年:" + " | ".join(f"S{v['sharpe']:+.2f} MAR{v['mar']:+.2f}(停用 {np.mean(c >= AC_MAX):.0%} 的日子)" for v, c in zip(q, ac)))
    z = autocorr(e); print(f"   1980–1994 等權個股近 3 年自相關:最低 {z.min():.2f}、最高 {z.max():.2f} → 有資料的日子 {np.mean(z.dropna() >= AC_MAX):.0%} 停用")
    print("-- 小帳戶(最小下單 5 USDT;2010–2026):權益 / 風險倍數 → S、MAR、放棄的開倉比例"); f, (a, b), (r, d) = fr[1], ab[1], mk[1]; res["小帳戶"] = {}
    for eq in (26, 50, 100, 300, 1000):
        q = {k: small(base(f, a, b), r, d, eq, k) for k in (1, 2, 3)}; res["小帳戶"][eq] = {k: dict(rate(v[0], v[1]), skipped=v[2]) for k, v in q.items()}; print(f"   {eq:5d} USDT: " + " | ".join(f"{k}倍 S{v['sharpe']:+.2f} MAR{v['mar']:+.2f} 放棄 {v['skipped']:.0%}" for k, v in res["小帳戶"][eq].items()))
    x = [account(base(f, a, b), r, d)[0] for f, (a, b), (r, d) in zip(fr, ab, mk)]; allx = np.concatenate(x); print("-- 重抽樣:未來 N 年的 MAR、年化、回撤(10 / 50 / 90%);打折 = 平均報酬只剩幾成"); res["重抽樣"] = {}
    for c in (1., .7, .5):
        for y in (1, 3, 5, 10):
            q = mar_boot(allx, y, c); res["重抽樣"][f"{c:.0%}/{y}年"] = q; print(f"   打 {c:.0%} {y:2d} 年: MAR {q['mar'][0]:+.2f} / {q['mar'][1]:+.2f} / {q['mar'][2]:+.2f}  年化中位 {q['ann'][1]:+.1%}  回撤中位 {q['mdd'][1]:.1%}(90% 分位 {q['mdd'][2]:.1%})")
    save("g10_robust.json", res)


def perp_table():
    k = pd.read_pickle(os.path.join(G.DIR, "perp_SOXLUSDT_1m.pkl")); x, y = G.rd("SOXX"), G.rd("SOXL").close; ft, fr = np.loadtxt(os.path.join(G.DIR, "funding_SOXLUSDT.csv"), delimiter=",", skiprows=1, unpack=True); cs = np.r_[0, np.cumsum(fr)]
    d = G.perp_days(k, {pd.Timestamp(q) for q in G.L2.half_days(pd.to_datetime(k.open_time.iloc[[0, -1]], unit="ms"))}); d = d[d.index.isin(y.index)]; see = x.close.copy(); see[d.index] = M.est_soxx(x.close.shift(1).reindex(d.index), y.shift(1).reindex(d.index), d.p)
    f = indicators(x.high, x.low, x.close, G.rd("^VIX").close.reindex(x.index).ffill(), see); f = f[f.index >= "2010-03-11"]; w, a, b = core(f); d["target"], d["a"], d["b"] = (pd.Series(q, index=f.index).reindex(d.index) for q in (w, a, b)); j = np.searchsorted(ft, d.t, "right"); d["fund"] = np.r_[0, cs[j[1:]] - cs[j[:-1]]]
    return d


def perp():
    d = perp_table(); r = d.before.pct_change().fillna(0).to_numpy(); z = np.zeros(len(d)); res = {}
    for n, w in (("核心", d.target), ("只 A", d.a), ("只 B", d.b), ("同樣縮放的長抱", pd.Series(scale(build("SOXX", "SOXL", "2010-03-11", G.SEEN[1]).sd.reindex(d.index)), index=d.index))):
        x, H = account(w, r, z, fund=d.fund.to_numpy()); v = realised(w, r, z, fund=d.fund.to_numpy()); q = res[n] = dict(total=float(x.sum()), pf_statement=L.pf(v), n_statement=len(v), **rate(x, H)); print(f"永續 {d.index[0].date()} ~ {d.index[-1].date()} {n}: 合計 {x.sum():+.1%} S={q['sharpe']:+.2f} 回撤={q['mdd']:.1%} 對帳單 PF={q['pf_statement']:.2f}(n{len(v)}) 平均曝險={q['expo']:.0%}")
        if n == "核心":
            m = pd.Series(x, index=d.index).groupby(d.index.strftime("%Y-%m")).sum(); res["逐月"] = {k: float(v) for k, v in m.items()}; print("   逐月:", " ".join(f"{k}:{v:+.1%}" for k, v in m.items())); d.assign(held=H, pnl=x).to_csv(os.path.join(OUT, "g10_perp_daily.csv"), lineterminator="\n", float_format="%.8g")
    save("g10_perp.json", res)


def signal():
    import time

    import soxl_fetch
    now = pd.Timestamp.now(tz=L.NY); q = {}
    for t, u in (("SOXX", "SOXX"), ("^VIX", "%5EVIX"), ("SOXL", "SOXL")):
        x = soxl_fetch.yahoo(u, "1d", period1=int(time.time()) - 2200 * 86400, period2=int(time.time())); x.index = pd.to_datetime(L.ny(x.ts, "s").dt.date.astype(str)).to_numpy(); q[t] = x[~x.index.duplicated(keep="last")]
    x = q["SOXX"]; f = indicators(x.high, x.low, x.close, q["^VIX"].close.reindex(x.index).ffill()); w, a, b = core(f); k = f.index[-1]; live = k.date() == now.date() and now.hour < M.close_hour(now.date())
    if live:
        print(f"上一個收盤 {f.index[-2].date()} 的目標部位:{w[-2]:+.1%} 權益")
    e = averages(f); print(f"{'現在(盤中,以現價當收盤)' if live else '收盤'} {k.date()} SOXX {f.c.iloc[-1]:.2f} VIX {f.vix.iloc[-1]:.1f}:A 平均部位 {e[0][-1]:+.2f}、B {e[1][-1]:+.2f}、SOXL 日波動 {f.sd.iloc[-1]:.1%} → 目標部位 {w[-1]:+.1%} 權益(風險倍數 1)")
    c = float(autocorr(x.close).iloc[-1]); assert np.isfinite(c), "歷史不足,算不出停用條款"; print(f"停用條款:SOXX 近 {AC_YEARS} 年日報酬自相關 {c:+.2f} → A {'停用(只剩 B)' if c >= AC_MAX else '照常'}(門檻 {AC_MAX})")
    d, h = M.next_close(now); print(f"執行時點:{d} 紐約 {h - 1}:59(遇休市順延)。和目前部位差距不到 {BAND:.0%} 就不動;目標歸零或轉向立即動。只供觀察,不會下單。")


def selftest():
    ok = []

    def chk(n, c):
        ok.append(bool(c)); print(("PASS " if c else "FAIL ") + n)
    rng = np.random.default_rng(6); w = G.world(rng, 1500); f = indicators(w.h, w.l, w.c, w.vix); ref = M.more(G.feats(w.o, w.h, w.l, w.c, w.vix)); cols = ["ibs", "rsi2", "sma5", "sma50", "sma200", "z3", "z5", "run", "hh10", "ll10", "hh20", "ll20", "r1"]
    chk("指標:和 soxl_lab4 的寫法逐欄相同(暖身 200 日後)", np.allclose(f[cols].iloc[200:], ref[cols].iloc[200:], rtol=1e-8) and np.allclose(f.sd.iloc[200:], 3 * ref.rv20.iloc[200:] / 252 ** .5))
    see = w.c * (1 + rng.normal(0, .01, len(w))); g = indicators(w.h, w.l, w.c, w.vix, see); good = True
    for i in (250, 613, 999, 1499):
        c = w.c.iloc[:i + 1].copy(); c.iloc[-1] = see.iloc[i]; h, l = w.h.iloc[:i + 1].copy(), w.l.iloc[:i + 1].copy(); h.iloc[-1], l.iloc[-1] = max(h.iloc[-1], see.iloc[i]), min(l.iloc[-1], see.iloc[i]); z = M.more(G.feats(c, h, l, c, w.vix.iloc[:i + 1])).iloc[-1]; good &= np.allclose(g[cols].iloc[i].astype(float), z[cols].astype(float), rtol=1e-7)
    chk("指標:今天換成看到的價格 = 用『昨天以前真收盤 + 今天看到的』重算", good)
    a, b = averages(f); s = f.iloc[:700]; pa, pb = np.zeros((700, 144)), np.zeros((700, 216))

    def naive(e, x, mh, sd, out):
        e, x = e.fillna(False).to_numpy(bool), x.fillna(False).to_numpy(bool) if x is not None else np.zeros(700, bool); p = k = 0
        for t in range(700):
            if p:
                k += 1
                if x[t] or k >= mh:
                    p = 0
            if not p and e[t]:
                p, k = sd, 0
            out[t] += p
    for i, key in enumerate(M.FAMILY):
        for sd, e, x, mh in M.legs(s, key):
            naive(e, x, mh, sd, pa[:, i])
    for i, (v, o, x) in enumerate(PANIC):
        naive(M.OSC[o][0](s) & (s.vix > v), M.EXIT[x][0](s) if M.EXIT[x][0] else None, M.EXIT[x][2], 1, pb[:, i])
    chk(f"平均部位 = 逐日狀態機重算({len(M.FAMILY)} + {len(PANIC)} 條)", len(M.FAMILY) == 144 and len(PANIC) == 216 and np.allclose(a[:700], pa.mean(1)) and np.allclose(b[:700], pb.mean(1)) and (b > 0).any() and (a < 0).any() and (a > 0).any())
    cuts = [int(q) for q in np.flatnonzero((np.abs(a) > .1) | (b > .1))[[5, 40, 90, 150]]]; z = [averages(f.iloc[:q + 1]) for q in cuts]
    chk("最後一天的部位是真的(不是強制歸零):資料截到任一天,當天的 a / b = 用全部資料算的同一天", all(abs(u[0][-1] - a[q]) < 1e-12 and abs(u[1][-1] - b[q]) < 1e-12 for u, q in zip(z, cuts)) and any(abs(u[0][-1]) > .1 for u in z))
    chk("B 只在 VIX > 20 進場:VIX 一直 20 以下時 b = 0;A 不受影響", averages(f.assign(vix=19.9))[1].max() == 0 and np.array_equal(averages(f.assign(vix=19.9))[0], a))
    t = w[["h", "l", "c", "vix"]].copy(); t.iloc[1000:] *= 1.3; u = core(indicators(t.h, t.l, t.c, t.vix)); v = core(f); chk("竄改未來不改變過去的目標部位", all(np.array_equal(p[:1000], q[:1000]) for p, q in zip(u, v)))
    chk("目標部位 = (a + 1.23 b) × min(1, 2% ÷ 日波動),沒有波動資料時為 0", np.allclose(v[0], (a + 1.23 * b) * np.nan_to_num(np.minimum(1, .02 / f.sd))) and scale([.01, .04, np.nan]).tolist() == [1, .5, 0] and np.allclose(v[1] + v[2], v[0]))
    x, H = account(np.array([.5, .5, -.2, -.2, 0.]), np.array([0, .1, .02, -.05, .04]), np.array([0, 1, 3, 1, 1]), band=.25, cost=.001); f1 = .00039
    want = [-.5 * .001, .5 * .1 - .5 * f1, .55 * .02 - .55 * f1 * 3 - (.2 + .55 * 1.02) * .001, .2 * .05, -.19 * .04 - .19 * 1.04 * .001]
    chk("帳務手算:進場費、漂移不調整、多單資金費 × 日曆日、轉向、空單不付資金費、出場費", np.allclose(x, want) and np.allclose(H, [.5, .55, -.2, -.19, 0]))
    chk("一筆 = 空手到空手(轉向日的費用歸舊的一筆)", np.allclose(episodes(x, H), [x[0] + x[1] + x[2], x[3] + x[4]]) and len(episodes(np.zeros(4), np.zeros(4))) == 0)
    v = realised(np.array([.5, .5, -.2, -.2, 0.]), np.array([0, .1, .02, -.05, .04]), np.array([0, 1, 3, 1, 1]), band=.25, cost=.001); chk("對帳單口徑:轉向 = 舊的一筆已實現、新的一筆重算;合計等於帳務損益", len(v) == 2 and abs(v.sum() - x.sum()) < 1e-12 and abs(v[0] - (.05 + .011 - .5 * f1 - .55 * f1 * 3 - .5 * .001 - .55 * 1.02 * .001)) < 1e-12)
    v = realised(np.array([.4, .1, 0.]), np.array([0, .5, .1]), np.zeros(3), band=.25, cost=0); chk("對帳單口徑:0.4 漲 50% 後減到 0.1 → 先實現 5/6;剩下的再漲 10% 後平倉", np.allclose(v, [.2 * 5 / 6, .2 / 6 + .01]))
    x3, H3, sk = small(np.array([.1, .1, .3, 0, -.1]), np.zeros(5), np.zeros(5), 26, 1, cost=0); chk("小帳戶:2.6 USDT 開不了、7.8 USDT 可以、平倉不受限", H3.tolist() == [0, 0, .3, 0, 0] and sk == .75)
    cc = np.exp(np.cumsum(rng.normal(0, .01, 900))); rr = np.diff(np.log(cc)); chk("自相關手算(近 3 年 = 756 日)", abs(autocorr(pd.Series(cc)).iloc[-1] - np.corrcoef(rr[-756:], rr[-757:-1])[0, 1]) < 1e-9)
    chk("複利手算", np.allclose(compound(np.array([.1, -.2, .1]), 2)[1], .4) and abs(compound(np.full(252, .001), 1)[0] - (1.001 ** 252 - 1)) < 1e-12)
    x2, _ = account(np.array([.4, .4, -.4, 0]), np.array([0, 0, 0, 0.]), np.array([0, 1, 1, 1]), cost=0, fund=np.array([0, .001, .002, .003])); chk("實際資金費:多付空收", np.allclose(x2, [0, -.0004, -.0008, .0012]))
    chk("調整門檻:差距 20% 不動、30% 動", np.allclose(account(np.array([.5, .6, .72]), np.zeros(3), np.zeros(3), band=.25, cost=0)[1], [.5, .5, .72]))
    y = np.array([.02, -.01, -.02, .05, -.01]); r = rate(y); chk("回撤與 MAR 手算", abs(r["mdd"] - .03) < 1e-12 and abs(r["mar"] - .03 / (5 / 252) / .03) < 1e-9 and abs(mdd(np.array([-.05, .02])) - .05) < 1e-12)
    q = pd.DataFrame(dict(px=[100, 100, 90.], lo=[99, 80, 85.], hi=[101, 105, 95.])); chk("含盤中回撤:多單看最低、空單看最高", abs(intraday_mdd(q, np.array([0, 0, -.05]), np.array([.5, .5, 0])) - .10) < 1e-12 and abs(intraday_mdd(q, np.array([0, 0, .05]), np.array([-.5, -.5, 0])) - .025) < 1e-12)
    keep, un = G.rd, pd.DataFrame(dict(open=w.o, high=w.h, low=w.l, close=w.c)); lv = pd.DataFrame(dict(close=np.arange(1500.) + 1000, low=np.arange(1500.) + 900, high=np.arange(1500.) + 1100), index=w.index).iloc[600:]
    try:
        G.rd = lambda k: {"U": un, "V": lv, "^VIX": pd.DataFrame(dict(close=w.vix)), "^IRX": pd.DataFrame(dict(close=5.), index=w.index)}[k]; d0, d1 = str(w.index[800].date()), str(w.index[1200].date()); p1, p2 = build("U", "V", d0, d1), build("U", None, d0, d1); un = un.copy(); un.iloc[1201:] *= 2; p3 = build("U", None, d0, d1)
    finally:
        G.rd = keep
    r1 = w.c.iloc[801] / w.c.iloc[800] - 1; chk("接資料:SOXL 價格與訊號同一天、截止日之後不讀、暖身取自之前、合成三倍含融資", p1.px.iloc[5] == 1805 and p1.lo.iloc[5] == 1705 and p1.index[0] == w.index[800] and p1.index[-1] == w.index[1200] and p2.equals(p3) and abs(p1.sma200.iloc[0] - w.c.iloc[601:801].mean()) < 1e-9 and abs(p2.px.iloc[1] / p2.px.iloc[0] - (1 + 3 * r1 - (2 * .05 + .0095) / 252)) < 1e-12)
    S0, S1 = [], []
    for _ in range(10):
        z = G.world(rng, 1500); q = indicators(z.h, z.l, z.c, z.vix); m = (z.px.pct_change().fillna(0).to_numpy(), np.zeros(1500)); S0.append(rate(account(core(q)[0], *m, cost=0)[0])["sharpe"]); z = G.world(rng, 1500, rev=.01); q = indicators(z.h, z.l, z.c, z.vix); S1.append(rate(account(core(q)[0], z.px.pct_change().fillna(0).to_numpy(), np.zeros(1500))[0])["sharpe"])
    tt = np.mean(S0) / (np.std(S0) / 10 ** .5); chk(f"無優勢世界 S 平均 {np.mean(S0):+.2f}(t={tt:+.1f});植入收低反彈後 {np.mean(S1):+.2f}", abs(tt) < 3.5 and np.mean(S1) > 1)
    x = rng.normal(.0005, .01, 5000); q, q5 = mar_boot(x, 5, reps=300), mar_boot(x, 5, .5, reps=300); chk("重抽樣:平均報酬打 5 折 → 年化中位約減半", abs(q["ann"][1] - x.mean() * 252) < .03 and abs((q["ann"][1] - q5["ann"][1]) - x.mean() * 126) < 1e-9 and q["mar"][0] < q["mar"][1] < q["mar"][2])
    wv, r, d = np.zeros(50), np.zeros(50), np.ones(50); wv[10:12], r[12] = .5, .1; z = approx(wv, r, d); chk("旋轉對照的近似損益:部位隔天才賺、進出各付一次費", abs(z[12] - (.05 - .5 * FUND - .5 * C1)) < 1e-12 and abs(z[10] + .5 * C1) < 1e-12 and abs(z[11] + .5 * FUND) < 1e-12 and z[13:].sum() == 0)
    print(f"soxl_lab5: {sum(ok)}/{len(ok)} 通過")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = next((f for n, f in (("--selftest", selftest), ("--run", run), ("--null", null), ("--external", external), ("--robust", robust), ("--perp", perp), ("--signal", signal)) if n in sys.argv), None)
    sys.exit(cmd() if cmd else print(__doc__))
