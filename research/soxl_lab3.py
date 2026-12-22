import json
import os
import sys

import numpy as np
import pandas as pd

import qr_data
import soxl_lab as L
import soxl_lab2 as L2

DIR = os.path.join(L.SRC, "g9")
OUT = L.OUT
FUND_DAY = 3 * L.FUND_EST
SEALED = ("1994-05-04", "2010-03-10")
SEEN = ("2010-03-11", "2026-12-21")
ERAS = [("1994–99", "1994", "1999"), ("2000–03", "2000", "2003"), ("2004–07", "2004", "2007"), ("2008–10", "2008", "2010")]
LETF = {"TQQQ": "QQQ", "TECL": "XLK", "SPXL": "SPY", "TNA": "IWM", "FAS": "XLF"}
IDX = ["^SOX", "^VIX", "^IRX", "^NDX", "^GSPC"]
US = ["^NDX", "^GSPC", "^DJI", "^RUT", "XLK", "XLF", "XLE", "XLI", "XLY", "XLV", "XLB", "XLP", "XLU"]
INTL = ["^N225", "^GDAXI", "^FTSE", "^FCHI", "^HSI", "^KS11", "^TWII", "^AXJO", "^GSPTSE", "^BVSP", "^BSESN", "^SSMI", "^AEX", "^MXX"]
CHIPS = ["NVDA", "AMD", "INTC", "MU", "AMAT", "LRCX", "KLAC", "TXN", "ADI", "TSM", "ASML", "QCOM", "MCHP", "TER"]
MAXHOLD, N_TEST = 10, 2


def feats(o, h, l, c, vix):
    f = pd.DataFrame(dict(o=o, h=h, l=l, c=c, vix=vix))
    f["ibs"] = (f.c - f.l) / (f.h - f.l).where(f.h > f.l)
    f["rsi2"] = qr_data.rsi(f.c, 2)
    f["sma5"], f["sma200"] = f.c.rolling(5).mean(), f.c.rolling(200).mean()
    f["rv20"] = np.log(f.c).diff().rolling(20).std() * 252 ** .5
    f["dd"] = f.c / f.c.rolling(252, min_periods=60).max() - 1
    f["z3"] = np.log(f.c / f.c.shift(3)) / (np.log(f.c).diff().rolling(20).std() * 3 ** .5)
    return f


def synth3(c, rate, lev=3):
    return (1 + lev * c.pct_change().fillna(0) - (((lev - 1) * rate + .0095) / 252 if lev > 1 else 0)).cumprod()


def with_px(f, px, lo=None, op=None, lev=3, hi=None):
    f = f.assign(px=px)
    f["px_lo"] = f.px.shift(1) * (1 + lev * (f.l / f.c.shift(1) - 1)) if lo is None else lo
    f["px_hi"] = f.px.shift(1) * (1 + lev * (f.h / f.c.shift(1) - 1)) if hi is None else hi
    f["px_op"] = np.nan if op is None else op
    return f


def p1(f, ibs=.2, vix=20., leave=None):
    return (f.ibs < ibs) & (f.vix > vix), (f.rsi2 > 50) if leave is None else leave


def p1b(f, dd=-.2, deep=False, **k):
    e, x = p1(f, **k)
    return e & ((f.dd <= dd) if deep else (f.dd > dd)), x


def p2(f, rv=.35):
    return (f.c > f.sma200) & (f.rv20 < rv), (f.c < f.sma200) | (f.rv20 > rv + .05)


def sim(f, enter, leave, maxhold=MAXHOLD, lag=0, stop=None, side=1):
    px, op, bad = (f[k].to_numpy(float) for k in ("px", "px_op", "px_lo" if side > 0 else "px_hi"))
    e, x = enter.fillna(False).to_numpy(bool), leave.fillna(False).to_numpy(bool)
    if lag:
        e, x = np.r_[[False] * lag, e[:-lag]], np.r_[[False] * lag, x[:-lag]]
    idx, n, rows, i = list(f.index), len(f), [], 0
    while i < n - 1:
        if not e[i]:
            i += 1
            continue
        j, out, why = i + 1, None, "signal"
        while True:
            if stop and side * (bad[j] / px[i] - 1) <= -stop:
                lim = px[i] * (1 - side * stop); out, why = (np.nanmin if side > 0 else np.nanmax)([op[j], lim]), "stop"; break
            if x[j] or j - i >= maxhold or j == n - 1:
                out, why = px[j], "signal" if x[j] else "maxhold" if j - i >= maxhold else "open"; break
            j += 1
        days = (pd.Timestamp(idx[j]) - pd.Timestamp(idx[i])).days
        rows.append((idx[i], idx[j], i, j - i, side, side * (out / px[i] - 1), FUND_DAY * days * (side > 0), why, (side * (bad[i + 1:j + 1] / px[i] - 1)).min()))
        i = j
    return pd.DataFrame(rows, columns=["day", "out", "row", "hold", "side", "gross", "fund", "why", "mae"])


def rule_r(f, k=1.25, against=False):
    up, dn = f.c > f.sma200, f.c < f.sma200
    if against:
        up, dn = dn, up
    return [(1, up & (f.z3 < -k), f.c > f.sma5), (-1, dn & (f.z3 > k), f.c < f.sma5)]


def sim_r(f, k=1.25, against=False, **kw):
    t = [sim(f, e, x, side=s, **kw) for s, e, x in rule_r(f, k, against)]
    return pd.concat([q for q in t if len(q)] or t[:1]).sort_values(["day", "side"], kind="stable").reset_index(drop=True)


def null_pick(f, tr, ok, reps=5000, seed=3):
    px = f.px.to_numpy(float); day = pd.to_datetime(pd.Index(f.index)).to_numpy().astype("datetime64[D]").astype(int)
    pool = np.where(ok.fillna(False).to_numpy(bool)[:len(f) - MAXHOLD])[0]; h = tr.hold.to_numpy(int); real = L.pf(L.net(tr, "base"))
    rng, v = np.random.default_rng(seed), []
    for _ in range(reps):
        a = rng.choice(pool, len(h), replace=len(h) > len(pool)); b = np.minimum(a + rng.permutation(h), len(px) - 1)
        v.append(L.pf(px[b] / px[a] - 1 - FUND_DAY * (day[b] - day[a]) - L.COST["base"]))
    return float((1 + np.sum(np.array(v) >= real)) / (1 + reps)), float(np.median(v))


def null_rotate(f, tr):
    q = tr.assign(slot=0, xslot=0); px = f.px.to_numpy(float)[:, None]
    return L.rot_p(q, px, px)


def rd(t):
    x = pd.read_csv(os.path.join(DIR, "yf_%s_1d.csv" % t.replace("^", "_")))
    x.index = pd.to_datetime(L.ny(x.ts, "s").dt.date.astype(str)).to_numpy()
    return x[~x.index.duplicated()]


def cut(f, a, b):
    return f[(f.index >= a) & (f.index <= b)]


def index_frame(t, a, b, lev=3, vix_lag=False):
    x = cut(rd(t), "1900", b); v, r = rd("^VIX").close, rd("^IRX").close.reindex(x.index, method="ffill")
    v = v.reindex(x.index - pd.Timedelta(days=1), method="ffill", limit=7).set_axis(x.index) if vix_lag else v.reindex(x.index).ffill()
    f = feats(x.open, x.high, x.low, x.close, v)
    return cut(with_px(f, synth3(f.c, r.fillna(0) / 100, lev), lev=lev), a, b)


def etf_frame(under, lev, a, b):
    x, y = cut(rd(under), "1900", b), rd(lev)
    f = feats(x.open, x.high, x.low, x.close, rd("^VIX").close.reindex(x.index).ffill())
    f = f.join(y[["close", "low", "open", "high"]].rename(columns=dict(close="yc", low="yl", open="yo", high="yh")), how="inner")
    return cut(with_px(f, f.yc, f.yl, f.yo, hi=f.yh), a, b)


def block(f, tr):
    s = dict(base=L.stats(tr), stress=L.stats(tr, "stress"))
    if len(tr) > 4:
        yrs = (pd.Timestamp(f.index[-1]) - pd.Timestamp(f.index[0])).days / 365.25
        x = L.net(tr, "base")
        s.update(per_year=len(tr) / yrs, snr=float(x.mean() / x.std()), avg_days=float(tr.fund.mean() / FUND_DAY), worst_mae=float(tr.mae.min()),
                 in_market=float(tr.hold.sum() / len(f)), hold_pf_drop2=L.pf(np.sort(x)[:-2]))
    return s


def line(n, s):
    b = s["base"]
    if b["n"] < 5:
        return f"  {n:34s} n={b['n']}"
    return (f"  {n:34s} n={b['n']:3d} ({s['per_year']:.1f}/年) PF={b['pf']:.2f} 壓力={s['stress']['pf']:.2f} 勝率={b['win']:.0%} 每筆={b['mean']:+.2%} 比值={s['snr']:+.2f} "
            f"去頂5%={b['pf_trim']:.2f} 回撤={b['mdd']:.0%} 最差={b['worst']:+.0%} 最大浮虧={s['worst_mae']:+.0%} 持有={s['avg_days']:.1f}日")


def yearly(tr):
    x = pd.Series(L.net(tr, "base"), index=pd.to_datetime(tr.day).dt.year)
    return {int(y): (int(len(g)), round(L.pf(g), 2)) for y, g in x.groupby(level=0)}


def run():
    res = {}
    fs, fr = index_frame("^SOX", *SEALED), etf_frame("SOXX", "SOXL", *SEEN)
    for name, rule, mh in (("P1", p1, MAXHOLD), ("P2", p2, 10 ** 9)):
        seal, seen = sim(fs, *rule(fs), maxhold=mh), sim(fr, *rule(fr), maxhold=mh)
        bs, bn = block(fs, seal), block(fr, seen)
        boot = L2.boot(seal); nul = null_pick(fs, seal, fs.vix > 20) if name == "P1" else null_rotate(fs, seal)
        hit = bs["base"]["n"] >= 30 and bs["base"]["pf"] >= 2 and bn["base"]["pf"] >= 2
        ev = boot["p_one_sided"] < .05 / N_TEST and nul[0] < .05
        word = "成立" if hit and ev else "優勢為真,但 PF 不到 2" if ev and bs["stress"]["pf"] > 1 else "不成立"
        rep = {}
        for n, a, b in ERAS:
            q = seal[(pd.to_datetime(seal.day).dt.year >= int(a)) & (pd.to_datetime(seal.day).dt.year <= int(b))]
            rep[n] = dict(base=L.stats(q), stress=L.stats(q, "stress"))
        res[name] = dict(verdict=word, reached_target=bool(hit), statistical_evidence=bool(ev), sealed=bs, seen=bn, boot=boot, null_p=nul[0], null_median_pf=nul[1],
                         eras=rep, by_year_sealed=yearly(seal), by_year_seen=yearly(seen), buy_hold_sealed=float(fs.px.iloc[-1] / fs.px.iloc[0] - 1))
        print(f"== {name}  結論:{word}  達標={hit} 證據={ev}  拔靴 p={boot['p_one_sided']:.4f} PF95%=[{boot['pf95'][0]:.2f},{boot['pf95'][1]:.2f}]  時機對照 p={nul[0]:.4f}(對照 PF 中位 {nul[1]:.2f})")
        print(line("封存 1994-05 ~ 2010-03(合成)", bs)); print(line("已看過 2010-03 ~ 2026-12(SOXL)", bn))
        print("  分期間:", "  ".join(f"{n}: {v['base'].get('pf', float('nan')):.2f}(n{v['base']['n']})" for n, v in rep.items()))
        print("  封存逐年:", " ".join(f"{y}:{v[1]}({v[0]})" for y, v in yearly(seal).items()))
        pd.concat([seal.assign(strat=name, venue="sealed"), seen.assign(strat=name, venue="soxl")]).to_csv(os.path.join(OUT, f"g9_trades_{name}.csv"), index=False, lineterminator="\n")

    print("\n-- P1 鄰近與變體(只報告):PF 封存(n) / 已看過(n)")
    never = lambda f: f.c < 0
    var = {f"IBS<{k}": lambda f, k=k: (p1(f, ibs=k), {}) for k in (.1, .15, .25, .3)}
    var.update({f"VIX>{k}": lambda f, k=k: (p1(f, vix=k), {}) for k in (15, 18, 22, 25, 30)})
    var.update({f"出場 RSI2>{k}": lambda f, k=k: (p1(f, leave=f.rsi2 > k), {}) for k in (30, 70)})
    var.update({"出場 >SMA5": lambda f: (p1(f, leave=f.c > f.sma5), {}), "出場 首個上漲日": lambda f: (p1(f, leave=f.c.diff() > 0), {}),
                "固定 1 日": lambda f: (p1(f, leave=never(f)), dict(maxhold=1)), "固定 5 日": lambda f: (p1(f, leave=never(f)), dict(maxhold=5)),
                "晚一天進出場": lambda f: (p1(f), dict(lag=1)), "只看 VIX>20(每天都進)": lambda f: ((f.vix > 20, f.rsi2 > 50), {}), "只看 IBS<0.2(不看 VIX)": lambda f: ((f.ibs < .2, f.rsi2 > 50), {})})
    var.update({f"災難停損 -{k:.0%}": lambda f, k=k: (p1(f), dict(stop=k)) for k in (.2, .25, .3)})
    nb = {}
    for n, g in var.items():
        s = []
        for f in (fs, fr):
            (a, b), kw = g(f); s.append(L.stats(sim(f, a, b, **kw)))
        nb[n] = s; print(f"  {n:24s} {s[0]['pf']:.2f}({s[0]['n']}) / {s[1]['pf']:.2f}({s[1]['n']})")
    print("-- P1 同規則換標的(只報告)"); rp = {}
    for t, a, b in (("^NDX", "1990-01-02", SEALED[1]), ("^GSPC", "1990-01-02", SEALED[1])):
        f = index_frame(t, a, b); rp[t] = block(f, sim(f, *p1(f))); print(line(f"{t} 合成三倍 1990 ~ 2010-03", rp[t]))
    for t, u in LETF.items():
        f = etf_frame(u, t, *SEEN); rp[t] = block(f, sim(f, *p1(f))); print(line(f"{t}(訊號 {u})2010 ~ 2026", rp[t]))
    res["P1"]["neighbours"], res["P1"]["replication"] = nb, rp
    with open(os.path.join(OUT, "g9_results.json"), "w", encoding="utf-8", newline="\n") as q:
        json.dump(res, q, ensure_ascii=False, indent=1, default=float)


def by_day(trs):
    q = pd.concat([pd.DataFrame(dict(day=t.day, x=L.net(t, "base"))) for t in trs if len(t)])
    return q.groupby("day").x.mean()


def one_sided(a, b=None):
    from scipy.stats import norm
    m, v = (a.mean(), a.var() / len(a)) if b is None else (a.mean() - b.mean(), a.var() / len(a) + b.var() / len(b))
    return float(norm.sf(m / v ** .5)), float(m / v ** .5)


def external():
    old, new, res = SEALED[1], SEEN[0], {}
    pre = lambda t: t[pd.to_datetime(t.day) <= old]
    post = lambda t: t[pd.to_datetime(t.day) >= new]
    P = lambda t: L.pf(L.net(t, "base")) if len(t) else float("nan")
    for grp, names, lev in (("美股組", US, 3), ("海外組", INTL, 3), ("半導體個股(一倍)", CHIPS, 1)):
        near, deep, rows = [], [], []
        for t in names:
            f = index_frame(t, "1990-01-02", SEEN[1], lev=lev, vix_lag=grp == "海外組")
            a, b, c = sim(f, *p1b(f)), sim(f, *p1b(f, deep=True)), sim(f, *p2(f), maxhold=10 ** 9)
            near.append(a); deep.append(b)
            rows.append(dict(sym=t, start=str(f.index[0].date()), near_n=len(a), near=P(a), near_old=P(pre(a)), near_new=P(post(a)), deep_n=len(b), deep=P(b), p2_n=len(c), p2_old=P(pre(c)), p2_new=P(post(c))))
        q = pd.DataFrame(rows); print(f"\n== {grp}(PF,基準成本)\n" + q.round(2).to_string(index=False))
        A, D = by_day(near), by_day(deep); s = {}
        for n, w in (("1990 ~ 2010-03", A[A.index <= old]), ("2010-03 ~ 2026", A[A.index >= new]), ("全期", A)):
            p, t = one_sided(w); s[n] = dict(days=len(w), mean=float(w.mean()), pf_by_day=L.pf(w), p=p, t=t)
            print(f"  20% 以內 {n}: 進場日 {len(w)}  平均 {w.mean():+.2%}  日層級 PF {L.pf(w):.2f}  t={t:+.1f} 單尾 p={p:.4f}")
        p, t = one_sided(A, D); wins = int((q.near > q.deep).sum())
        print(f"  對照「跌超過 20%」: 進場日 {len(D)} 平均 {D.mean():+.2%} PF {L.pf(D):.2f};差異 t={t:+.1f} p={p:.4f};PF 較高 {wins}/{len(q)} 檔;P2 PF 中位數 {q.p2_old.median():.2f}(2010-03 前)/ {q.p2_new.median():.2f}(後)")
        res[grp] = dict(rows=rows, near=s, diff_p=p, diff_t=t, deep_mean=float(D.mean()), near_higher=wins, p2_median=[float(q.p2_old.median()), float(q.p2_new.median())])
    u = res["美股組"]; a, b, c = u["near"]["1990 ~ 2010-03"]["p"] < .05, u["diff_p"] < .05, u["near_higher"] >= 9
    res["verdict"] = dict(P1b=bool(a and b and c), a=bool(a), b=bool(b), c=bool(c), P2=bool(min(u["p2_median"]) >= 2))
    print(f"\n== 判定:P1b 外部佐證 {'成立' if a and b and c else '不成立'}(a={a} b={b} c={c});P2 外部佐證 {'成立' if res['verdict']['P2'] else '不成立'}")
    with open(os.path.join(OUT, "g9b_external.json"), "w", encoding="utf-8", newline="\n") as h:
        json.dump(res, h, ensure_ascii=False, indent=1, default=float)


def run_r():
    old, new, res = SEALED[1], SEEN[0], {}
    fs, fr = index_frame("^SOX", *SEALED), etf_frame("SOXX", "SOXL", *SEEN)
    P = lambda t, c="base": L.pf(L.net(t, c)) if len(t) else float("nan")
    print("== R 在 SOX / SOXL(挑選用,不算證據)")
    for n, f in (("1994-05 ~ 2010-03(合成)", fs), ("2010-03 ~ 2026-12(SOXL)", fr)):
        t = sim_r(f); res[n] = block(f, t); print(line(n, res[n])); q = {s: t[t.side == s] for s in (1, -1)}
        print(f"      多 {P(q[1]):.2f}(n{len(q[1])}) 空 {P(q[-1]):.2f}(n{len(q[-1])})  逐年:", " ".join(f"{y}:{v[1]}({v[0]})" for y, v in yearly(t).items()))
    print("-- 變體:PF 1994–2010(n) / 2010–2026(n)")
    for n, kw in ([(f"門檻 {k}", dict(k=k)) for k in (.75, 1., 1.5)] + [("逆勢(對照)", dict(against=True)), ("晚一天", dict(lag=1))] + [(f"停損 -{s:.0%}", dict(stop=s)) for s in (.15, .2, .25, .3)]):
        a, b = sim_r(fs, **kw), sim_r(fr, **kw); res[n] = [L.stats(a), L.stats(b)]; print(f"  {n:12s} {P(a):.2f}({len(a)}) / {P(b):.2f}({len(b)})  壓力 {P(a, 'stress'):.2f} / {P(b, 'stress'):.2f}  最差 {L.net(a, 'base').min():+.0%} / {L.net(b, 'base').min():+.0%}")
    ext = {}
    for grp, names, lev in (("美股組", US, 3), ("海外組", INTL, 3), ("半導體個股(一倍)", CHIPS, 1)):
        W, G, rows = [], [], []
        for t in names:
            f = index_frame(t, "1990-01-02", SEEN[1], lev=lev, vix_lag=grp == "海外組"); a, b = sim_r(f), sim_r(f, against=True); W.append(a); G.append(b); d = pd.to_datetime(a.day)
            rows.append(dict(sym=t, n=len(a), pf=P(a), old=P(a[d <= old]), new=P(a[d >= new]), long=P(a[a.side > 0]), short=P(a[a.side < 0]), against_n=len(b), against=P(b)))
        q = pd.DataFrame(rows); print(f"\n== {grp}(PF,基準成本)\n" + q.round(2).to_string(index=False)); s = {}
        A, B = by_day(W), by_day(G)
        for n, w in (("1. 1990 ~ 2010-03", A[A.index <= old]), ("2. 2010-03 ~ 2026", A[A.index >= new]), ("4a. 只做多", by_day([t[t.side > 0] for t in W])), ("4b. 只做空", by_day([t[t.side < 0] for t in W]))):
            p, t = one_sided(w); s[n] = dict(days=len(w), mean=float(w.mean()), pf_by_day=L.pf(w), p=p, t=t); print(f"  {n}: 進場日 {len(w)} 平均 {w.mean():+.2%} 日層級 PF {L.pf(w):.2f} t={t:+.1f} 單尾 p={p:.4f}")
        p, t = one_sided(A, B); print(f"  3. 順勢 {A.mean():+.2%} 對 逆勢 {B.mean():+.2%}(PF {L.pf(B):.2f}, {len(B)} 日):差異 t={t:+.1f} p={p:.4f};PF 中位數 {q.pf.median():.2f}(前 {q.old.median():.2f} / 後 {q.new.median():.2f})")
        ext[grp] = dict(rows=rows, tests=s, diff_p=p, diff_t=t, pf_median=float(q.pf.median()))
    u = ext["美股組"]; ok = [u["tests"][k]["p"] < .05 for k in ("1. 1990 ~ 2010-03", "2. 2010-03 ~ 2026")] + [u["diff_p"] < .05, all(u["tests"][k]["p"] < .05 for k in ("4a. 只做多", "4b. 只做空"))]
    word = {4: "成立", 3: "部分成立"}.get(sum(ok), "不成立"); print(f"\n== 判定:R 外部佐證「{word}」(1~4 = {ok})")
    pd.concat([sim_r(fs).assign(venue="sealed"), sim_r(fr).assign(venue="soxl")]).to_csv(os.path.join(OUT, "g9c_trades_R.csv"), index=False, lineterminator="\n")
    with open(os.path.join(OUT, "g9c_results.json"), "w", encoding="utf-8", newline="\n") as h:
        json.dump(dict(verdict=word, tests=[bool(x) for x in ok], sox=res, external=ext), h, ensure_ascii=False, indent=1, default=float)


def perp_days(k, half):
    z = L.ny(k.open_time, "ms"); q = k.assign(day=pd.to_datetime(z.dt.date.astype(str)).to_numpy(), m=(z.dt.hour * 60 + z.dt.minute).to_numpy())
    rows = []
    for day, g in q[(q.m >= 570) & (q.m <= 960)].groupby("day"):
        end = 780 if day in half else 960
        s = g[g.m <= end - 2]; b, a = g[g.m == end - 1], g[g.m == end]
        if len(s) >= end - 570 - 15 and len(b) and len(a):
            rows.append((day, s.high.max(), s.low.min(), s.close.iloc[-1], b.close.iloc[0], a.close.iloc[0], int(b.open_time.iloc[0]) + 60000))
    return pd.DataFrame(rows, columns=["day", "h", "l", "p", "before", "after", "t"]).set_index("day")


def perp():
    k = pd.read_pickle(os.path.join(DIR, "perp_SOXLUSDT_1m.pkl")); y = rd("SOXL"); v = rd("^VIX").close
    ft, fr = np.loadtxt(os.path.join(DIR, "funding_SOXLUSDT.csv"), delimiter=",", skiprows=1, unpack=True)
    d = perp_days(k, {pd.Timestamp("2026-11-27")}); d = d[d.index.isin(y.index)]
    c = pd.concat([y.close[y.index < d.index[0]], d.p])
    f = d.assign(c=d.p, ibs=(d.p - d.l) / (d.h - d.l), rsi2=qr_data.rsi(c, 2).reindex(d.index), vix=v.reindex(d.index), px_op=np.nan)
    fund = L.fund_real(ft, fr); out = {}
    for n, col in (("15:59 成交", "before"), ("16:00 成交", "after")):
        f["px"] = f[col]; f["px_lo"] = d.l
        t = sim(f, *p1(f)); t["fund"] = [fund(d.t.iloc[i] / 1000, d.t.iloc[i + h] / 1000, 1) for i, h in zip(t.row, t.hold)]
        out[n] = t; print(f"永續 {d.index[0].date()} ~ {d.index[-1].date()}({len(d)} 日)P1 {n}: n={len(t)} PF={L.pf(L.net(t, 'base')):.2f} 壓力={L.pf(L.net(t, 'stress')):.2f}")
    t = out["15:59 成交"]; print(t.assign(net=L.net(t, "base"), vix=f.vix.to_numpy()[t.row], ibs=f.ibs.to_numpy()[t.row]).drop(columns=["row", "side"]).round(4).to_string())
    t.to_csv(os.path.join(OUT, "g9_trades_perp.csv"), index=False, lineterminator="\n")


def fetch():
    import io
    import re
    import time
    import zipfile
    from concurrent.futures import ThreadPoolExecutor

    import requests

    import soxl_fetch
    os.makedirs(DIR, exist_ok=True)
    def daily(t):
        x = soxl_fetch.yahoo(t.replace("^", "%5E"), "1d", period1=-10 ** 9, period2=int(time.time()))
        x.to_csv(os.path.join(DIR, "yf_%s_1d.csv" % t.replace("^", "_")), index=False)
        return f"{t} {len(x)} {x.dt_ny.iloc[0].date()} ~ {x.dt_ny.iloc[-1].date()}"
    with ThreadPoolExecutor(4) as ex:
        print("\n".join(ex.map(daily, dict.fromkeys(IDX + ["SOXX", "SOXL", "SMH"] + [x for p in LETF.items() for x in p] + US + INTL + CHIPS))))
    api, cdn = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision", "https://data.binance.vision/"

    def names(prefix):
        return re.findall(r"<Key>([^<]*\.zip)</Key>", requests.get(api, params=dict(prefix=prefix), timeout=30).text)

    def one(key):
        z = zipfile.ZipFile(io.BytesIO(requests.get(cdn + key, timeout=60).content))
        return pd.read_csv(z.open(z.namelist()[0]))
    mon = names("data/futures/um/monthly/klines/SOXLUSDT/1m/"); got = {q[-11:-4] for q in mon}
    day = [q for q in names("data/futures/um/daily/klines/SOXLUSDT/1m/") if q[-14:-7] not in got]
    with ThreadPoolExecutor(8) as ex:
        k = pd.concat(list(ex.map(one, mon + day)), ignore_index=True)
    k = k.drop_duplicates("open_time").sort_values("open_time")[["open_time", "open", "high", "low", "close", "quote_volume"]].reset_index(drop=True)
    k.to_pickle(os.path.join(DIR, "perp_SOXLUSDT_1m.pkl")); print("perp 1m", len(k), pd.Timestamp(k.open_time.iloc[-1], unit="ms"))
    f = pd.concat([one(q) for q in names("data/futures/um/monthly/fundingRate/SOXLUSDT/")])[["calc_time", "last_funding_rate"]].set_axis(["t", "r"], axis=1)
    g = pd.read_csv(os.path.join(L.SRC, "fund_SOXLUSDT_720d.csv")).set_axis(["t", "r"], axis=1)
    f = pd.concat([f, g[g.t > f.t.max() + 3600000]]).sort_values("t"); f.to_csv(os.path.join(DIR, "funding_SOXLUSDT.csv"), index=False)
    print("funding", len(f), pd.Timestamp(int(f.t.iloc[-1]), unit="ms"))


def world(rng, n, sd=.02, rev=0.):
    path = np.cumsum(rng.normal(-sd ** 2, sd, (n, 1)) / 60 + rng.normal(0, sd / 60 ** .5, (n, 60)), 1)
    ibs = (path[:, -1] - np.minimum(path.min(1), 0)) / (np.maximum(path.max(1), 0) - np.minimum(path.min(1), 0))
    if rev:
        path[1:] += (ibs[:-1] < .2)[:, None] * rev * np.linspace(0, 1, 60)
    base = np.r_[0, np.cumsum(path[:, -1])[:-1]][:, None]; p = 100 * np.exp(base + path); o = 100 * np.exp(base[:, 0])
    idx = pd.bdate_range("1960-01-01", periods=n); s = lambda a: pd.Series(a, index=idx)
    f = feats(s(o), s(np.maximum(p.max(1), o)), s(np.minimum(p.min(1), o)), s(p[:, -1]), s(22 + 10 * np.sin(np.arange(n) / 40)))
    return with_px(f, synth3(f.c, s(np.zeros(n)) - .0095 / 2))


def selftest():
    ok = []

    def chk(n, c):
        ok.append(bool(c)); print(("PASS " if c else "FAIL ") + n)
    rng = np.random.default_rng(9); idx = pd.bdate_range("2020-01-06", periods=8)
    s = lambda *a: pd.Series(a, index=idx[:len(a)], dtype=float)
    f = feats(s(10, 10, 9, 9, 9.5), s(10.5, 10, 9.2, 9.6, 10), s(9.5, 9, 8.8, 9, 9.4), s(10, 9.1, 9, 9.5, 9.9), s(15, 25, 25, 25, 15))
    chk("IBS 手算 0.1、VIX 門檻", abs(f.ibs.iloc[1] - .1) < 1e-12 and p1(f)[0].tolist() == [False, True, False, False, False])
    y = synth3(s(100, 101, 99), s(.05, .05, .05)); fee = (2 * .05 + .0095) / 252
    chk("三倍合成手算(含融資與費用)", abs(y.iloc[2] / y.iloc[0] - (1 + .03 - fee) * (1 + 3 * (99 / 101 - 1) - fee)) < 1e-12)
    f = with_px(f, s(100, 90, 88, 95, 99), s(98, 88, 60, 87, 94), s(100, 99, 89, 88, 95)); t = sim(f, s(0, 1, 0, 0, 0) > 0, s(0, 1, 0, 1, 0) > 0)
    chk("進場當日不出場、隔日起第一個出場訊號、資金費 = 日曆日 × 3 次", len(t) == 1 and abs(t.gross[0] - (95 / 90 - 1)) < 1e-12 and t.hold[0] == 2 and abs(t.fund[0] - 2 * FUND_DAY) < 1e-12)
    t = sim(f, s(0, 1, 0, 0, 0) > 0, s(0, 0, 0, 0, 0) > 0, maxhold=2); t2 = sim(f, s(0, 1, 0, 0, 0) > 0, s(0, 0, 0, 0, 0) > 0, stop=.3)
    chk("滿持有日出場;停損以停損價成交 63", t.why[0] == "maxhold" and t.hold[0] == 2 and t2.why[0] == "stop" and abs(t2.gross[0] + .3) < 1e-12)
    t = sim(f, s(1, 0, 1, 0, 0) > 0, s(0, 0, 1, 0, 1) > 0)
    chk("出場當下又符合進場 = 新的一筆", len(t) == 2 and t.day[1] == t.out[0])
    t = sim(f, s(1, 0, 0, 0, 0) > 0, s(0, 1, 0, 0, 0) > 0, lag=1)
    chk("晚一天:隔日收盤進、隔日收盤出", abs(t.gross[0] - (88 / 90 - 1)) < 1e-12)
    w = world(rng, 1500); a, b, c = (q(w)[0] for q in (p1, p1b, lambda f: p1b(f, deep=True)))
    chk("P1b:20% 以內與以外互斥且合起來 = P1(252 日高點暖身 60 日後)", not (b & c).any() and (a == (b | c)).iloc[60:].all() and b.any() and c.any())
    chk("P1b:252 日最高收盤手算", abs(w.dd.iloc[900] - (w.c.iloc[900] / w.c.iloc[649:901].max() - 1)) < 1e-12)
    v = by_day([pd.DataFrame(dict(day=[1, 2], gross=[.03, .01], fund=0.)), pd.DataFrame(dict(day=[2], gross=[.05], fund=0.))])
    px500, gain, loss = w.c.to_numpy(), 0., 0.
    for k in range(1, 501):
        step = px500[k] - px500[k - 1]; gain, loss = (gain + max(step, 0)) / 2, (loss + max(-step, 0)) / 2
    row = w.iloc[500]; chk("指標手算:SMA5、SMA200、RSI2 遞迴、RV20", np.allclose([row.sma5, row.sma200, row.rsi2, row.rv20], [px500[496:501].mean(), px500[301:501].mean(), 100 - 100 / (1 + gain / loss), np.std(np.diff(np.log(px500[480:501])), ddof=1) * 252 ** .5], rtol=1e-9))
    chk("R:z3 手算", abs(w.z3.iloc[500] - np.log(w.c.iloc[500] / w.c.iloc[497]) / (np.log(w.c.iloc[480:501]).diff().std() * 3 ** .5)) < 1e-12)
    q = sim_r(w); g = w.c / w.sma200 - 1
    chk("R:多單都在 SMA200 之上且急跌、空單都在之下且急漲", (q.side == 1).any() and (q.side == -1).any() and (np.sign(g.iloc[q.row].to_numpy()) == q.side).all() and (w.z3.iloc[q.row].to_numpy() * q.side < -1.25).all())
    h = with_px(f, s(100, 90, 88, 95, 99), s(98, 88, 60, 87, 94), s(100, 91, 89, 130, 95), hi=s(101, 92, 91, 131, 100))
    t, t2 = (sim(h, s(0, 1, 0, 0, 0) > 0, s(0, 0, 1, 0, 0) > 0, side=-1), sim(h, s(0, 1, 0, 0, 0) > 0, s(0, 0, 0, 0, 1) > 0, side=-1, stop=.3))
    chk("空單:報酬反號、資金費 0;停損跳空以開盤價成交", abs(t.gross[0] - (1 - 88 / 90)) < 1e-12 and t.fund[0] == 0 and t2.why[0] == "stop" and abs(t2.gross[0] - (1 - 130 / 90)) < 1e-12)
    chk("外部:同日多檔先平均", len(v) == 2 and abs(v[2] - (.03 - L.COST["base"])) < 1e-12)
    for n, rule, mh in (("P1", p1, MAXHOLD), ("P1b", p1b, MAXHOLD), ("P2", p2, 10 ** 9), ("R多", lambda f: rule_r(f)[0][1:], MAXHOLD), ("R空", lambda f: rule_r(f)[1][1:], MAXHOLD)):
        full = sim(w, *rule(w), maxhold=mh); m = 1000
        raw = feats(*(w[k].iloc[:m] for k in ("o", "h", "l", "c", "vix"))); half = sim(with_px(raw, w.px.iloc[:m]), *rule(raw), maxhold=mh)
        past = full[full.row + full.hold < m - 1]
        chk(f"{n}:截斷資料不改變過去交易({len(past)} 筆)", len(past) > 3 and half.iloc[:len(past)][["day", "out", "gross"]].equals(past[["day", "out", "gross"]]))
        o, h, l, c, v = (w[k].copy() for k in ("o", "h", "l", "c", "vix"))
        for q in (h, l, c, v):
            q.iloc[1200:] *= 1.5
        g = feats(o, h, l, c, v); chk(f"{n}:竄改未來不改變過去訊號", all(a.iloc[:1200].equals(b.iloc[:1200]) for a, b in zip(rule(g), rule(w))))
    g1, ps, pb, gr = [], [], [], []
    for _ in range(60):
        w = world(rng, 1500); t = sim_r(w); gr.append(t.gross.mean()); t = sim(w, *p1(w)); g1.append(t.gross.mean()); ps.append(null_pick(w, t, w.vix > 20, reps=150)[0])
        pb.append(L2.boot(t.assign(gross=t.gross + L.COST["base"], fund=0.), reps=500)["p_one_sided"])
    tt = np.mean(g1) / (np.std(g1) / 60 ** .5)
    chk(f"P1:無優勢世界每筆毛報酬 {np.mean(g1):+.3%}(t={tt:+.1f});時機對照 p<0.05 比例 {np.mean(np.array(ps) < .05):.0%}、拔靴 {np.mean(np.array(pb) < .05):.0%}",
        abs(tt) < 3 and np.mean(np.array(ps) < .05) <= .15 and np.mean(np.array(pb) < .05) <= .15)
    tr = np.mean(gr) / (np.std(gr) / 60 ** .5); chk(f"R:無優勢世界每筆毛報酬 {np.mean(gr):+.3%}(t={tr:+.1f})", abs(tr) < 3)
    w = world(rng, 1500, rev=.01); t = sim(w, *p1(w))
    chk(f"P1:植入收低反彈時能測到(PF {L.pf(L.net(t, 'base')):.2f})", L.pf(L.net(t, "base")) > 1.5 and null_pick(w, t, w.vix > 20, reps=400)[0] < .01)
    z = pd.date_range("2026-06-01 13:30", "2026-06-01 20:05", freq="min", tz="UTC"); v = np.linspace(100, 90, len(z))
    k = pd.DataFrame(dict(open_time=z.view("int64") // 10 ** 6, open=v, high=v + .1, low=v - .1, close=v)); d = perp_days(k, set())
    chk("永續日線:訊號只用到 15:58、成交 = 15:59 / 16:00 那根收盤", len(d) == 1 and d.p.iloc[0] == v[388] and d.before.iloc[0] == v[389] and d.after.iloc[0] == v[390] and abs(d.l.iloc[0] - (v[388] - .1)) < 1e-9)
    print(f"soxl_lab3: {sum(ok)}/{len(ok)} 通過")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = next((f for n, f in (("--fetch", fetch), ("--selftest", selftest), ("--run", run), ("--perp", perp), ("--external", external), ("--r", run_r)) if n in sys.argv), None)
    sys.exit(cmd() if cmd else print(__doc__))
