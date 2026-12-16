import json
import os
import sys

import numpy as np
import pandas as pd

import qr_core
import qr_data

SRC = os.path.join("spot_cache", "soxl")
OUT = os.path.join("research_out", "soxl_lab")
NY = "America/New_York"
H8 = 8 * 3600
FUND_EST = 0.00013
COST = {"base": 2 * (0.0005 + 0.0002), "stress": 2 * (0.0005 + 0.0010)}
PERP_START = pd.Timestamp("2026-05-15").date()
E_CUTOFF_MS = 1790593200000
D_SPLIT = [("開發", "2010-01-01", "2018-12-31"), ("驗證", "2019-01-01", "2024-12-31"), ("最終", "2025-01-01", "2099-01-01")]
I_SPLIT = [("開發", "2024-02-01", "2025-03-31"), ("驗證", "2025-04-01", "2026-05-14"), ("最終", "2026-05-15", "2099-01-01")]
N_STRAT = 8


def pf(x):
    x = np.asarray(x, float)
    loss = -x[x < 0].sum()
    return float(x[x > 0].sum() / loss) if loss > 0 else (float("inf") if (x > 0).any() else float("nan"))


def net(tr, cost):
    return (tr["gross"] - tr["fund"] - COST[cost]).to_numpy(float) if len(tr) else np.array([])


def stats(tr, cost="base"):
    x = net(tr, cost)
    if not len(x):
        return dict(n=0)
    eq = np.concatenate([[0.0], np.cumsum(x)])
    k = int(np.ceil(0.05 * len(x)))
    return dict(n=len(x), pf=pf(x), win=float((x > 0).mean()), mean=float(x.mean()), total=float(x.sum()),
                mdd=float((np.maximum.accumulate(eq) - eq).max()), worst=float(x.min()),
                pf_trim=pf(np.sort(x)[:-k]) if len(x) > k else float("nan"))


def boot_lo(tr, reps=5000, seed=7):
    if len(tr) < 5:
        return (float("nan"),) * 2
    x = net(tr, "base")
    g = pd.factorize(tr["day"])[0]
    w = np.bincount(g, np.clip(x, 0, None)); l = np.bincount(g, np.clip(-x, 0, None))
    idx = np.random.default_rng(seed).integers(0, len(w), (reps, len(w)))
    v = w[idx].sum(1) / np.maximum(l[idx].sum(1), 1e-12)
    return tuple(float(q) for q in np.percentile(v, [2.5, 97.5]))


def rot_p(tr, ent, ext):
    n = len(ent)
    r, s, hold, xs = (tr[c].to_numpy(int) for c in ("row", "slot", "hold", "xslot"))
    side, carry = tr["side"].to_numpy(float), tr["fund"].to_numpy(float) + COST["base"]
    real = pf(net(tr, "base"))
    v = []
    for k in range(5, n - 5):
        a = (r + k) % n
        b = a + hold
        ok = b < n
        with np.errstate(invalid="ignore"):
            x = side[ok] * (ext[b[ok], xs[ok]] / ent[a[ok], s[ok]] - 1) - carry[ok]
        v.append(pf(x[np.isfinite(x)]))
    v = np.array(v)
    return float((1 + (v >= real).sum()) / (1 + len(v))), float(np.median(v))


def fund_est(t0, t1, side):
    return (int(t1) // H8 - int(t0) // H8) * FUND_EST if side > 0 else 0.0


def fund_real(ft, fr):
    cs = np.concatenate([[0.0], np.cumsum(fr)]); ft = np.asarray(ft) / 1000.0

    def f(t0, t1, side):
        return side * float(cs[np.searchsorted(ft, t1, "right")] - cs[np.searchsorted(ft, t0, "right")])
    return f


def trades(rows):
    return pd.DataFrame(rows, columns=["day", "row", "slot", "hold", "xslot", "side", "t0", "t1", "e", "x", "fund", "why"]).assign(
        gross=lambda d: d.side * (d.x / d.e - 1))


def sim_daily(days, t_open, o, h, l, enter, leave, atr, mult, max_hold, fund, last_px):
    rows, i, n = [], 0, len(o)
    while i < n - 1:
        if not enter[i] or not np.isfinite(atr[i]) or not np.isfinite(o[i + 1]):
            i += 1
            continue
        e, px = i + 1, o[i + 1]
        stop = px - mult * atr[i]
        j = e
        while True:
            if l[j] <= stop:
                x, xr, why = min(o[j], stop), j, "stop"; break
            if j == n - 1:
                x, xr, why = last_px, j, "open"; break
            if leave[j] or j - e + 1 >= max_hold:
                x, xr, why = o[j + 1], j + 1, "signal"; break
            j += 1
        t1 = t_open[xr] + (6.5 * 3600 if why != "signal" else 0)
        rows.append((days[e], e, 0, xr - e, 0 if why == "signal" else 1, 1, t_open[e], t1, px, x, fund(t_open[e], t1, 1), why))
        i = xr if why != "signal" else j + 1
    return trades(rows)


def daily_signals(d, sma_n=200, rsi_thr=10):
    ma = d.soxx.rolling(sma_n).mean()
    up = (d.soxx > ma).to_numpy()
    ent2 = ((d.close > d.close.rolling(200).mean()) & (qr_data.rsi(d.close, 2) < rsi_thr)).to_numpy()
    out2 = (d.close > d.close.rolling(5).mean()).to_numpy()
    return dict(D1=(up, ~up, 4.0, 10 ** 9), D2=(ent2, out2, 3.0, 10))


def overnight(days, t_open, o, px_close, t_close, fund):
    rows = [(days[i], i, 0, 1, 0, 1, t_close[i], t_open[i + 1], px_close[i], o[i + 1], fund(t_close[i], t_open[i + 1], 1), "signal")
            for i in range(len(o) - 1) if np.isfinite(px_close[i]) and np.isfinite(o[i + 1])]
    return trades(rows)


def sim_intraday(S, kind, fund, p=None):
    days, T, O, H, L, C, pc = (S[k] for k in ("days", "t", "O", "H", "L", "C", "pc"))
    n, rows = len(days), []
    if kind == "I1":
        mult = 1.0 if p is None else p
        r = O[:, 6] / pc - 1
        thr = pd.Series(np.abs(r)).rolling(14).mean().shift(1).to_numpy()
    if kind == "I3":
        mult = 1.0 if p is None else p
        sig = pd.DataFrame(np.abs(C / O[:, :1] - 1)).rolling(14).mean().shift(1).to_numpy()

    def add(d, a, b, side, x, why):
        t1 = T[d, b] + (1800 if b == 6 else 3600)
        rows.append((days[d], d, a, 0, b, side, T[d, a], t1, O[d, a], x, fund(T[d, a], t1, side), why))

    for d in range(n):
        if kind == "I1":
            if np.isfinite(thr[d]) and np.isfinite(r[d]) and r[d] != 0 and abs(r[d]) >= mult * thr[d]:
                add(d, 6, 6, int(np.sign(r[d])), C[d, 6], "eod")
        elif kind == "I2":
            hi, lo = H[d, 0], L[d, 0]
            for k in range(1, 6):
                side = 1 if C[d, k] > hi else (-1 if C[d, k] < lo else 0)
                if not side:
                    continue
                stop = {None: lo if side > 0 else hi, "mid": (hi + lo) / 2, "none": -side * np.inf}[p]
                for b in range(k + 1, 7):
                    if (L[d, b] <= stop) if side > 0 else (H[d, b] >= stop):
                        add(d, k + 1, b, side, min(O[d, b], stop) if side > 0 else max(O[d, b], stop), "stop"); break
                else:
                    add(d, k + 1, 6, side, C[d, 6], "eod")
                break
        elif np.isfinite(sig[d]).all() and np.isfinite(pc[d]):
            up = max(O[d, 0], pc[d]) * (1 + mult * sig[d]); dn = min(O[d, 0], pc[d]) * (1 - mult * sig[d])
            pos, a = 0, None
            for k in range(6):
                want = 1 if C[d, k] > up[k] else (-1 if C[d, k] < dn[k] else 0)
                if want != pos:
                    if pos:
                        add(d, a, k, pos, O[d, k + 1], "flip")
                    pos, a = want, k + 1
            if pos:
                add(d, a, 6, pos, C[d, 6], "eod")
    return trades(rows)


def load_daily():
    d = {}
    for t in ("SOXL", "SOXX"):
        x = pd.read_csv(os.path.join(SRC, f"yf_{t}_1d.csv"))
        x.index = pd.to_datetime(x.ts, unit="s", utc=True).dt.tz_convert(NY).dt.date
        d[t] = x
    out = d["SOXL"][["ts", "open", "high", "low", "close"]].join(d["SOXX"]["close"].rename("soxx"), how="inner")
    out["atr"] = qr_data.atr(out, 14)
    return out


def ny(ts, unit):
    return pd.to_datetime(ts, unit=unit, utc=True).dt.tz_convert(NY)


def pack(day, t, o, h, l, c, pc):
    return dict(days=list(day), t=np.array(t, float), O=np.array(o, float), H=np.array(h, float), L=np.array(l, float),
                C=np.array(c, float), pc=np.array(pc, float))


SLOTS = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]


def load_intraday(daily):
    x = pd.read_csv(os.path.join(SRC, "yf_SOXL_1h.csv")); z = ny(x.ts, "s")
    x["day"], x["hm"] = z.dt.date, z.dt.strftime("%H:%M")
    prev = daily.close.shift(1)
    R = [[], [], [], [], [], [], []]
    for day, g in x[x.hm.isin(SLOTS)].groupby("day"):
        if day >= PERP_START or list(g.hm) != SLOTS or day not in prev.index:
            continue
        for q, v in zip(R, (day, g.ts, g.open, g.high, g.low, g.close, prev[day])):
            q.append(v)
    etf = pack(*R)
    p = load_perp15()
    half = set(x[x.hm == "13:00"].day)
    R, last = [[], [], [], [], [], [], []], np.nan
    etf_days = sorted(set(x[x.hm.isin(SLOTS)].day))
    for day in [q for q in etf_days if q >= PERP_START]:
        g = p[(p.day == day) & (p.hm >= "09:30") & (p.hm < "16:00")]
        if day in half:
            last = g[g.hm == "12:45"].close.iloc[0]; continue
        if len(g) == 26:
            b = g.groupby((np.arange(26)) // 4)
            for q, v in zip(R, (day, b.ts.first(), b.open.first(), b.high.max(), b.low.min(), b.close.last(), last)):
                q.append(v)
        if len(g):
            last = g.close.iloc[-1]
    return etf, pack(*R)


def load_perp15():
    p = pd.read_csv(os.path.join(SRC, "kl_SOXLUSDT_15m_720d.csv")); z = ny(p.open_time, "ms")
    p["ts"], p["day"], p["hm"] = p.open_time / 1000.0, z.dt.date, z.dt.strftime("%H:%M")
    return p


def load_fund():
    f = pd.read_csv(os.path.join(SRC, "fund_SOXLUSDT_720d.csv"))
    return f.fundingTime.to_numpy(), f.fundingRate.to_numpy()


def perp_days(daily):
    p = load_perp15()
    k = p.index[(p.hm == "09:30") & p.day.isin(set(daily.index))].to_numpy()
    k = k[p.day.iloc[k].to_numpy() > PERP_START]
    ends = np.append(k[1:], len(p))
    g = pd.DataFrame(dict(ts=p.ts.iloc[k].to_numpy(), open=p.open.iloc[k].to_numpy(),
                          high=[p.high.iloc[a:b].max() for a, b in zip(k, ends)], low=[p.low.iloc[a:b].min() for a, b in zip(k, ends)]),
                     index=p.day.iloc[k].to_numpy())
    c16 = p[p.hm == "16:00"].set_index("day")
    g["px16"], g["ts16"] = c16.open.reindex(g.index), c16.ts.reindex(g.index)
    return g, float(p.close.iloc[-1])


def run_lane(spec, cost):
    df = pd.read_csv(os.path.join(SRC, "kl_SOXLUSDT_1h_720d.csv"))
    ft, fr = load_fund()
    df = qr_data.attach_funding_oi(df, ft, fr, None)
    cfg = dict(qr_data.CONFIG, max_hold_bars=spec["max_hold_bars"], dead_zone_calendar=spec.get("dead_zone_calendar"),
               slippage=COST[cost] / 2 - 0.0005, fill_model="taker")
    ls, ss = qr_core.signals_for_spec(spec, df)
    import qr_engine
    out = qr_core.backtest(df, ls, ss, qr_data.atr(df, 14).values, qr_core.exit_params(spec), cfg,
                           qr_engine.make_fund_lookup(ft, fr), with_times=True)
    pos = {int(t): i for i, t in enumerate(df.open_time)}; cpos = {int(t): i for i, t in enumerate(df.close_time)}
    rows = []
    for t in out:
        a, b = pos[t["entry_time"]], cpos[t["exit_time"]]
        g = t["side"] * (t["exit_px"] / t["entry_px"] - 1)
        rows.append((pd.Timestamp(t["entry_time"], unit="ms").date(), a, 0, b - a, 0, t["side"], t["entry_time"] / 1000, t["exit_time"] / 1000,
                     t["entry_px"], t["exit_px"], g - COST[cost] - t["net"], t["reason"]))
    return trades(rows), df


def cut(tr, a, b):
    d = pd.to_datetime(tr["day"])
    return tr[(d >= a) & (d <= b)]


def num(v):
    return None if isinstance(v, float) and not np.isfinite(v) else v


def summarize(name, parts, full, p_null, extra=None):
    seg = {k: {c: stats(t, c) for c in COST} for k, t in parts}
    fin = seg[parts[-1][0]]
    ok_pf = all(s["base"].get("n", 0) > 0 and s["base"]["pf"] > 1 for s in seg.values())
    hit = bool(ok_pf and fin["stress"]["pf"] > 1 and fin["base"]["n"] >= 20)
    lo, hi = boot_lo(full)
    ev = bool(hit and p_null[0] is not None and p_null[0] < 0.05 / N_STRAT and lo > 1)
    return dict(name=name, segments=seg, full=stats(full), full_stress=stats(full, "stress"), boot95=[lo, hi], null_p=p_null[0],
                null_median_pf=p_null[1], reached_target=hit, statistical_evidence=ev, **(extra or {}))


def run():
    os.makedirs(OUT, exist_ok=True)
    d = load_daily(); fr = fund_real(*load_fund()); res, logs = [], []
    days, to = list(d.index), d.ts.to_numpy(float)
    o, h, l, c, atr = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "atr"))
    tc = to + 6.5 * 3600
    ent, ext = o[:, None], np.column_stack([o, c])
    pdv, plast = perp_days(d)

    def on_perp(sig):
        j = d.index.get_indexer(pdv.index)
        a = [np.asarray(s)[j] for s in sig[:2]]
        return sim_daily(list(pdv.index), pdv.ts.to_numpy(), pdv.open.to_numpy(), pdv.high.to_numpy(), pdv.low.to_numpy(),
                         a[0], a[1], atr[j], sig[2], sig[3], fr, plast)

    sg = daily_signals(d)
    D = {k: sim_daily(days, to, o, h, l, *sg[k][:2], atr, sg[k][2], sg[k][3], fund_est, c[-1]) for k in ("D1", "D2")}
    D["D3"] = overnight(days, to, o, c, tc, fund_est)
    P = {k: on_perp(sg[k]) for k in ("D1", "D2")}
    P["D3"] = overnight(list(pdv.index), pdv.ts.to_numpy(), pdv.open.to_numpy(), pdv.px16.to_numpy(), pdv.ts16.to_numpy(), fr)
    nb = {"D1": {f"SMA{n}": sim_daily(days, to, o, h, l, *daily_signals(d, sma_n=n)["D1"][:2], atr, 4.0, 10 ** 9, fund_est, c[-1]) for n in (100, 150, 250)},
          "D2": {f"RSI<{n}": sim_daily(days, to, o, h, l, *daily_signals(d, rsi_thr=n)["D2"][:2], atr, 3.0, 10, fund_est, c[-1]) for n in (5, 15, 20)}, "D3": {}}
    for k, t in D.items():
        parts = [(n, cut(t, a, b)) for n, a, b in D_SPLIT]
        p0 = (None, None) if k == "D3" else rot_p(t, ent, ext)
        res.append(summarize(k, parts, t, p0, dict(perp={x: stats(P[k], x) for x in COST},
                   neighbours={m: dict(full=num(stats(v)["pf"]), final=num(stats(cut(v, *D_SPLIT[2][1:]))["pf"])) for m, v in nb[k].items()})))
        logs += [t.assign(strat=k, venue="etf"), P[k].assign(strat=k, venue="perp")]

    etf, prp = load_intraday(d)
    allS = {k: (etf[k] + prp[k] if k == "days" else np.concatenate([etf[k], prp[k]])) for k in etf}
    first = next(i for i, q in enumerate(allS["days"]) if q >= PERP_START)
    t_perp = allS["t"][first, 0]

    def fund(t0, t1, side):
        return fr(t0, t1, side) if t0 >= t_perp else fund_est(t0, t1, side)

    nbI = {"I1": [0.0, 0.5, 1.5], "I2": ["mid", "none"], "I3": [0.75, 1.25, 1.5]}
    for k in ("I1", "I2", "I3"):
        t = sim_intraday(allS, k, fund)
        t = t[pd.to_datetime(t.day) >= I_SPLIT[0][1]].reset_index(drop=True)
        parts = [(n, cut(t, a, b)) for n, a, b in I_SPLIT]
        N = {str(q): sim_intraday(allS, k, fund, q) for q in nbI[k]}
        res.append(summarize(k, parts, t, rot_p(t, allS["O"], allS["C"]), dict(
            neighbours={m: dict(full=num(stats(v)["pf"]), final=num(stats(cut(v, *I_SPLIT[2][1:]))["pf"])) for m, v in N.items()})))
        logs.append(t.assign(strat=k, venue=np.where(pd.to_datetime(t.day) >= I_SPLIT[2][1], "perp", "etf")))

    with open(os.path.join("research_out", "stock_portfolio.json"), encoding="utf-8") as f:
        lanes = {x["id"]: x for x in json.load(f)["portfolio"]}
    for k, lid in (("E1", "SUPERTREND_SOXLUSDT_1h"), ("E2", "EMA_CROSS_SOXLUSDT_1h")):
        t, df = run_lane(lanes[lid], "base")
        old, new = t[t.t0 * 1000 <= E_CUTOFF_MS], t[t.t0 * 1000 > E_CUTOFF_MS].reset_index(drop=True)
        a0 = int((df.open_time <= E_CUTOFF_MS).sum())
        q = new.assign(row=new.row - a0)
        res.append(summarize(k, [("最終", new)], new, rot_p(q, df.open.to_numpy()[a0:, None], df.close.to_numpy()[a0:, None]),
                             dict(lane=lid, before_cutoff=stats(old))))
        logs.append(t.assign(strat=k, venue="perp"))
    hold = {n: float(cut(d.assign(day=d.index), a, b).close.iloc[[0, -1]].pct_change().iloc[-1]) for n, a, b in D_SPLIT}
    pd.concat(logs).to_csv(os.path.join(OUT, "trades.csv"), index=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(dict(strategies=res, soxl_buy_hold=hold, etf_days=len(etf["days"]), perp_days=len(prp["days"])), f, ensure_ascii=False, indent=1, default=float)
    show(res, hold)


def show(res, hold):
    f = lambda v: "  -  " if v is None or not np.isfinite(v) else f"{v:5.2f}"
    for r in res:
        print(f"\n== {r['name']}  達標={r['reached_target']}  統計證據={r['statistical_evidence']}  p={f(r['null_p'])} "
              f"對照PF中位={f(r['null_median_pf'])}  全期PF 95%=[{f(r['boot95'][0])},{f(r['boot95'][1])}]")
        rows = list(r["segments"].items()) + [("全期", dict(base=r["full"], stress=r["full_stress"]))]
        rows += [("永續", r["perp"])] if "perp" in r else []
        for n, s in rows:
            b = s["base"]
            if b["n"]:
                print(f"  {n} n={b['n']:4d} PF={f(b['pf'])} 壓力PF={f(s['stress']['pf'])} 勝率={b['win']:.0%} 每筆={b['mean']:+.3%} "
                      f"總和={b['total']:+.1%} 回撤={b['mdd']:.1%} 最差={b['worst']:+.1%} 去頂5%PF={f(b['pf_trim'])}")
            else:
                print(f"  {n} n=0")
        if r.get("neighbours"):
            print("  鄰近:", "  ".join(f"{m}: 全期{f(v['full'])}/最終{f(v['final'])}" for m, v in r["neighbours"].items()))
        if "before_cutoff" in r:
            b = r["before_cutoff"]; print(f"  (09-28 前,已污染) n={b['n']} PF={f(b.get('pf'))} 總和={b.get('total', 0):+.1%}")
    print("\nSOXL 單純持有(價格):", {k: f"{v:+.0%}" for k, v in hold.items()})


def clean_wicks(df, lim=0.05):
    hm = ny(df.open_time, "ms").dt.strftime("%H:%M"); ext = ((hm < "09:30") | (hm >= "16:00")).to_numpy()
    hi, lo = df[["open", "close"]].max(axis=1), df[["open", "close"]].min(axis=1)
    b1, b2 = ext & (df.high > hi * (1 + lim)).to_numpy(), ext & (df.low < lo * (1 - lim)).to_numpy()
    return df.assign(high=np.where(b1, hi, df.high), low=np.where(b2, lo, df.low)), int(b1.sum() + b2.sum())


def lane_on_etf(spec, df):
    cfg = dict(qr_data.CONFIG, max_hold_bars=spec["max_hold_bars"], dead_zone_calendar=spec.get("dead_zone_calendar"), fill_model="taker")
    ls, ss = qr_core.signals_for_spec(spec, df)
    out = qr_core.backtest(df, ls, ss, qr_data.atr(df, 14).values, qr_core.exit_params(spec), cfg, None, with_times=True)
    pos = {int(t): i for i, t in enumerate(df.open_time)}; cpos = {int(t): i for i, t in enumerate(df.close_time)}
    return trades([(ny(pd.Series([t["entry_time"]]), "ms").dt.date[0], pos[t["entry_time"]], 0, cpos[t["exit_time"]] - pos[t["entry_time"]], 0, t["side"],
                    t["entry_time"] / 1000, t["exit_time"] / 1000, t["entry_px"], t["exit_px"],
                    fund_est(t["entry_time"] / 1000, t["exit_time"] / 1000, t["side"]), t["reason"]) for t in out])


def regime():
    x = pd.read_csv(os.path.join(SRC, "yf_SOXL_1h_ext.csv"))
    raw = pd.DataFrame(dict(open_time=x.ts * 1000, close_time=x.ts * 1000 + 3599999, **{c: x[c] for c in ("open", "high", "low", "close", "volume")}))
    raw = raw[(ny(raw.open_time, "ms").dt.date < PERP_START).to_numpy()].drop_duplicates("open_time").reset_index(drop=True)
    cl, nfix = clean_wicks(raw)
    z = ny(raw.open_time, "ms")
    print(f"K 棒 {len(raw)}  {z.iloc[0]} → {z.iloc[-1]}  每日中位 {z.dt.date.value_counts().median():.0f} 根  清理影線 {nfix}  SOXL {raw.close.iloc[0]:.1f} → {raw.close.iloc[-1]:.1f}")
    with open(os.path.join("research_out", "stock_portfolio.json"), encoding="utf-8") as f:
        lanes = {q["id"]: q for q in json.load(f)["portfolio"]}
    res = {}
    for k, lid in (("E1", "SUPERTREND_SOXLUSDT_1h"), ("E2", "EMA_CROSS_SOXLUSDT_1h")):
        t = lane_on_etf(lanes[lid], cl); p = rot_p(t, cl.open.to_numpy()[:, None], cl.close.to_numpy()[:, None])
        d = pd.to_datetime(t.day); half = d.dt.year.astype(str) + np.where(d.dt.month <= 6, "H1", "H2")
        b, s = stats(t), stats(t, "stress")
        res[k] = dict(base=b, stress=s, raw_wicks=stats(lane_on_etf(lanes[lid], raw)), long=stats(t[t.side > 0]), short=stats(t[t.side < 0]),
                      null_p=p[0], null_median_pf=p[1], boot95=boot_lo(t), halves={h: stats(g) for h, g in t.groupby(half)}, holds_across_regimes=bool(b["pf"] > 1 and s["pf"] > 1))
        q = res[k]
        print(f"{k} 跨行情成立={q['holds_across_regimes']}  n={b['n']} PF={b['pf']:.2f} 壓力={s['pf']:.2f} 每筆={b['mean']:+.2%} 總和={b['total']:+.0%} 回撤={b['mdd']:.0%} p={p[0]:.2f} 95%=[{q['boot95'][0]:.2f},{q['boot95'][1]:.2f}]"
              f"\n   多 n={q['long']['n']} PF={q['long']['pf']:.2f} | 空 n={q['short']['n']} PF={q['short']['pf']:.2f} | 不清理影線 PF={q['raw_wicks']['pf']:.2f}"
              f"\n   各半年 " + "  ".join(f"{h}:{v['pf']:.2f}(n{v['n']})" for h, v in q["halves"].items()))
    with open(os.path.join(OUT, "regime_check.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)


def selftest():
    ok = []

    def chk(n, c):
        ok.append(bool(c)); print(("PASS " if c else "FAIL ") + n)
    z = lambda a, b, s: 0.0
    o = np.array([10, 10, 11, 12, 9, 9.0]); hh = o + .5; ll = np.array([9.5, 9.5, 10.5, 11.5, 7, 8.5]); t = np.arange(6) * 86400.0
    T, F = True, False
    r = sim_daily(list("abcdef"), t, o, hh, ll, [T, F, F, F, F, F], [F, F, T, F, F, F], np.ones(6), 3, 99, z, 9)
    chk("日線:隔日開盤進、訊號隔日開盤出", len(r) == 1 and r.e[0] == 10 and r.x[0] == 12 and abs(r.gross[0] - .2) < 1e-12)
    r = sim_daily(list("abcdef"), t, o, hh, ll, [T, F, F, F, F, F], [F] * 6, np.ones(6), 2.5, 99, z, 9)
    chk("日線:停損價成交 7.5", r.x[0] == 7.5 and r.why[0] == "stop")
    r = sim_daily(list("abcdef"), t, o, hh, ll, [T, F, F, F, F, F], [F] * 6, np.ones(6), .9, 99, z, 9)
    chk("日線:跳空以開盤價成交 9", r.x[0] == 9 and r.why[0] == "stop")
    chk("PF 手算", abs(pf([.03, -.01, .01, -.01]) - 2) < 1e-12)
    chk("資金費:17:00→次日 13:30 UTC 跨 2 次", abs(fund_est(21 * 3600, (24 + 13.5) * 3600, 1) - 2 * FUND_EST) < 1e-12 and fund_est(0, 1e6, -1) == 0)
    fr = fund_real([8 * 3600e3, 16 * 3600e3], [.01, .02])
    chk("實際資金費:(t0,t1] 且空單反號", abs(fr(8 * 3600, 16 * 3600, 1) - .02) < 1e-12 and abs(fr(0, 1e5, -1) + .03) < 1e-12)

    rng = np.random.default_rng(1)

    def synth(n, w=4):
        m = 7 * w; sd = .053 / m ** .5
        px = (50 * np.exp(np.cumsum(rng.normal(-sd ** 2 / 2, sd, n * m)))).reshape(n, m)
        op = np.concatenate([[50], px.ravel()[:-1]]).reshape(n, m)
        O, C = op[:, ::w], px[:, w - 1::w]
        both = np.maximum(op, px).reshape(n, 7, w), np.minimum(op, px).reshape(n, 7, w)
        tt = np.arange(n)[:, None] * 86400.0 + 14.5 * 3600 + np.arange(7) * 3600
        dd = [pd.Timestamp("2020-01-01").date() + pd.Timedelta(days=i) for i in range(n)]
        return dict(days=dd, t=tt, O=O, H=both[0].max(2), L=both[1].min(2), C=C, pc=np.concatenate([[np.nan], C[:-1, 6]]))
    S = synth(300)
    for k in ("I1", "I2", "I3"):
        full = sim_intraday(S, k, z); m = 200
        half = sim_intraday({a: b[:m] for a, b in S.items()}, k, z)
        chk(f"{k}:截斷資料不改變過去交易(無未來函數)", len(half) > 20 and half[["row", "slot", "side", "e", "x"]].equals(full[full.row < m][["row", "slot", "side", "e", "x"]]))
        B = {a: (b.copy() if isinstance(b, np.ndarray) else b) for a, b in S.items()}
        B["C"][150, 6] *= 1.5; B["H"][150, 6] *= 1.5
        q = sim_intraday(B, k, z)
        chk(f"{k}:改當日最後收盤不改當日進場", q[q.row == 150][["slot", "side", "e"]].equals(full[full.row == 150][["slot", "side", "e"]]))
    ps = {k: [] for k in ("I1", "I2", "I3")}; gross = {k: [] for k in ps}
    for _ in range(60):
        S = synth(250, 256)
        for k in ps:
            q = sim_intraday(S, k, z); ps[k].append(rot_p(q, S["O"], S["C"])[0]); gross[k].append(q.gross.mean())
    for k in ps:
        g = np.array(gross[k])
        chk(f"{k}:隨機漫步毛報酬≈0(t={g.mean() / (g.std() / 60 ** .5):+.1f})、p<0.05 比例 {np.mean(np.array(ps[k]) < .05):.0%}",
            abs(g.mean() / (g.std() / 60 ** .5)) < 3 and np.mean(np.array(ps[k]) < .05) <= .15)
    S = synth(300); S["C"][:, 6] = S["O"][:, 6] * (1 + .01 * np.sign(S["O"][:, 6] / S["pc"] - 1))
    q = sim_intraday(S, "I1", z)
    chk("I1:植入尾盤動能時能測到", pf(net(q, "base")) > 5 and rot_p(q, S["O"], S["C"])[0] < .01)
    print(f"soxl_lab: {sum(ok)}/{len(ok)} 通過")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(selftest() if "--selftest" in sys.argv else regime() if "--regime" in sys.argv else (run() if "--run" in sys.argv else print(__doc__)))
