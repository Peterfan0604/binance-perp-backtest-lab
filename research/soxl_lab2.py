import json
import os
import sys

import numpy as np
import pandas as pd

import soxl_lab as L

SRC, OUT = L.SRC, L.OUT
RAW = os.path.join(SRC, "raw_hd")
NDX = os.path.join(SRC, "ndx_1m.pkl")
REPL = ("TQQQ", "TECL", "SPXL", "TNA", "FAS")
N_TRIED = 10
SEG_B1 = [("主檢驗", "2010-04-01", "2023-12-31"), ("近期", "2024-01-01", "2026-05-14")]
SEG_ND = [("主檢驗", "2010-11-01", "2023-12-31"), ("近期", "2024-01-01", "2099-01-01")]


def bands(d, k=1.0, look=14):
    s = (d.close / d.open - 1).abs().rolling(look).mean().shift(1) * k
    pc = d.close.shift(1)
    return np.maximum(d.open, pc) * (1 + s), np.minimum(d.open, pc) * (1 - s)


def b1_daily(d, k=1.0, look=14):
    U, D = bands(d, k, look)
    hu, hd = d.high >= U, d.low <= D
    both, lo, sh = hu & hd, hu & ~hd, hd & ~hu
    gross = pd.Series(np.nan, index=d.index)
    gross[lo] = d.close / U - 1
    gross[sh] = 1 - d.close / D
    gross[both] = np.minimum(D / U - 1, 1 - U / D)
    side = pd.Series(np.where(lo, 1, np.where(sh, -1, 0)), index=d.index)
    t = pd.DataFrame(dict(day=d.index, side=side, gross=gross, both=both)).dropna(subset=["gross"])
    return t.assign(fund=np.where(t.side >= 0, L.FUND_EST, 0.0)).reset_index(drop=True)


def b1_path(bars, u, dn, fund):
    side = 0
    for b in bars.itertuples():
        if not side:
            a, z = b.high >= u, b.low <= dn
            if not (a or z):
                continue
            if a and z:
                return dict(side=0, gross=min(dn / u - 1, 1 - u / dn), both=True, fund=abs(fund(b.ts, b.ts + 900, 1)))
            side = 1 if a else -1
            e, t0 = (max(b.open, u) if a else min(b.open, dn)), b.ts
            continue
        if (b.low <= dn) if side > 0 else (b.high >= u):
            x = min(b.open, dn) if side > 0 else max(b.open, u)
            return dict(side=side, gross=side * (x / e - 1), both=True, fund=fund(t0, b.ts + 900, side))
    return dict(side=side, gross=side * (b.close / e - 1), both=False, fund=fund(t0, b.ts + 900, side)) if side else None


def b1_perp(d, k=1.0, look=14):
    p = L.load_perp15(); fr = L.fund_real(*L.load_fund())
    s = (d.close / d.open - 1).abs().rolling(look).mean().shift(1) * k
    x = pd.read_csv(os.path.join(SRC, "yf_SOXL_1h.csv")); z = L.ny(x.ts, "s")
    dd, hm = z.dt.date, z.dt.strftime("%H:%M")
    half = set(dd[hm == "13:00"]); days = sorted(q for q in set(dd) if q >= L.PERP_START)
    hist = (d.close / d.open - 1).abs()
    rows, last = [], np.nan
    for day in days:
        g = p[(p.day == day) & (p.hm >= "09:30") & (p.hm < ("13:00" if day in half else "16:00"))]
        sg = s.get(day, hist[[q < day for q in d.index]].tail(look).mean() * k)
        if len(g) == (14 if day in half else 26) and np.isfinite(last) and np.isfinite(sg):
            o = g.open.iloc[0]
            r = b1_path(g, max(o, last) * (1 + sg), min(o, last) * (1 - sg), fr)
            if r:
                rows.append(dict(day=day, **r))
        if len(g):
            last = g.close.iloc[-1]
    return pd.DataFrame(rows)


def half_days(idx):
    out = set()
    for y in sorted({q.year for q in idx}):
        nov = [q for q in pd.date_range(f"{y}-11-01", f"{y}-11-30") if q.weekday() == 3]
        out.add((nov[3] + pd.Timedelta(days=1)).date()); out.add(pd.Timestamp(y, 12, 24).date())
        if pd.Timestamp(y, 7, 3).weekday() < 4:
            out.add(pd.Timestamp(y, 7, 3).date())
    return out


def fix_clock(m1):
    u = pd.to_datetime(m1.open_time, unit="ms", utc=True)
    us = u.dt.tz_convert("America/New_York").dt.tz_localize(None) - u.dt.tz_localize(None)
    eu = u.dt.tz_convert("Europe/Berlin").dt.tz_localize(None) - u.dt.tz_localize(None)
    gap = ((us == pd.Timedelta(hours=-4)) & (eu == pd.Timedelta(hours=1))).to_numpy() & (u.dt.year <= 2018).to_numpy()
    out = m1.assign(open_time=m1.open_time - np.where(gap, 3600000, 0))
    return out.sort_values("open_time").drop_duplicates("open_time", keep="last").reset_index(drop=True), int(gap.sum())


def load_ndx():
    return fix_clock(pd.read_pickle(NDX))[0]


def ndx_sessions(m1, etf_days):
    z = L.ny(m1.open_time, "ms"); mins = z.dt.hour * 60 + z.dt.minute
    q = m1.assign(day=z.dt.date, m=mins)[(mins >= 570) & (mins < 960)]
    q = q.assign(slot=(q.m - 570) // 60)
    hd, ed = half_days(etf_days), set(etf_days)
    R, last, skipped = [[], [], [], [], [], [], []], np.nan, 0
    for day, g in q.groupby("day"):
        if day not in ed:
            continue
        cnt = g.slot.value_counts()
        full = len(cnt) == 7 and cnt.min() >= 15 and g.m.iloc[0] <= 572 and g.m.iloc[-1] >= 955
        if full and day not in hd:
            b = g.groupby("slot")
            for a, v in zip(R, (day, b.open_time.first() / 1000.0, b.open.first(), b.high.max(), b.low.min(), b.close.last(), last)):
                a.append(v)
        else:
            skipped += 1
        last = g.close.iloc[-1]
    S = L.pack(*R)
    S["t"] = np.round(S["t"] / 60) * 60
    return S, skipped


def ndx_i3(S, d, mult=1.0):
    t = L.sim_intraday(S, "I3", L.fund_est, None if mult == 1.0 else mult)
    nd = pd.Series(S["C"][:, 6], index=S["days"]).pct_change(fill_method=None).rolling(60).std().shift(1)
    sx = d.close.pct_change().rolling(60).std().shift(1).reindex(nd.index)
    lev = (sx / nd).reindex(t.day).to_numpy()
    return t.assign(raw=t.gross, lev=lev, gross=t.gross * lev).dropna(subset=["gross"]).reset_index(drop=True)


def boot(tr, cost="base", reps=20000, seed=11):
    x = L.net(tr, cost); g = pd.factorize(tr["day"])[0]; m = g.max() + 1
    w, l = np.bincount(g, np.clip(x, 0, None), m), np.bincount(g, np.clip(-x, 0, None), m)
    rng, pfv, neg = np.random.default_rng(seed), [], 0
    for _ in range(reps // 500):
        i = rng.integers(0, m, (500, m)); a, b = w[i].sum(1), l[i].sum(1)
        pfv.append(a / np.maximum(b, 1e-12)); neg += int((a <= b).sum())
    pfv = np.concatenate(pfv)
    return dict(p_one_sided=(1 + neg) / (1 + len(pfv)), pf95=[float(q) for q in np.percentile(pfv, [2.5, 97.5])])


def breakeven(tr):
    return float((tr.gross - tr.fund).mean()) if len(tr) else float("nan")


def seg(tr, a, b):
    return L.cut(tr, a, b).reset_index(drop=True)


def pack_seg(tr):
    known = not (tr.side == 0).any()
    top3 = tr.drop(tr.gross.nlargest(3).index)
    return dict(base=L.stats(tr), stress=L.stats(tr, "stress"), breakeven_rt=breakeven(tr), stops_side_unknown=int((tr.side == 0).sum()),
                long=L.stats(tr[tr.side > 0]) if known else None, short=L.stats(tr[tr.side < 0]) if known else None,
                pf_by_rt_cost={f"{c:.2%}": L.pf(tr.gross - tr.fund - c) for c in (.0014, .0020, .0025, .0030)}, pf_drop_top3=L.stats(top3).get("pf"))


def line(n, s):
    b = s["base"]
    if not b["n"]:
        return f"  {n}: n=0"
    f = lambda q: "不拆" if q is None else f"{q['pf']:.2f}(n{q['n']})" if q["n"] else "-"
    return (f"  {n}: n={b['n']:4d} PF={b['pf']:.2f} 壓力PF={s['stress']['pf']:.2f} 勝率={b['win']:.0%} 每筆={b['mean']:+.3%} 總和={b['total']:+.0%} "
            f"回撤={b['mdd']:.0%} 最差={b['worst']:+.1%} 去頂5%={b['pf_trim']:.2f} 兩平成本={s['breakeven_rt']:.2%} 多={f(s['long'])} 空={f(s['short'])} 去頂3筆={s['pf_drop_top3']:.2f}"
            f"\n      來回成本→PF " + " ".join(f"{a}:{v:.2f}" for a, v in s["pf_by_rt_cost"].items()))


def run():
    d = L.load_daily(); res = {}
    t = b1_daily(d); t = t[pd.to_datetime(t.day) >= "2010-04-01"].reset_index(drop=True); pp = b1_perp(d)
    S = {n: pack_seg(seg(t, a, b)) for n, a, b in SEG_B1}; S["永續"] = pack_seg(pp)
    main = seg(t, *SEG_B1[0][1:]); bt = boot(main)
    hit = all(q["base"]["pf"] > 1 for q in S.values()) and S["主檢驗"]["stress"]["pf"] > 1
    ev = hit and bt["p_one_sided"] < .05 / N_TRIED and bt["pf95"][0] > 1
    inseg = pd.concat([seg(t, a, b) for _, a, b in SEG_B1] + [pp], ignore_index=True)
    yr = lambda q: {int(y): (len(g), round(L.pf(L.net(g, "base")), 2)) for y, g in q.groupby(pd.to_datetime(q.day).dt.year)}
    nb = {}
    for k, lk in ((.75, 14), (1.25, 14), (1.5, 14), (1.0, 7), (1.0, 21), (1.0, 28)):
        q = b1_daily(d, k, lk); pq = b1_perp(d, k, lk)
        nb[f"帶寬{k}/回看{lk}"] = {**{n: L.stats(seg(q, a, b))["pf"] for n, a, b in SEG_B1}, "永續": L.stats(pq)["pf"]}
    rp = {}
    for tk in REPL:
        x = pd.read_csv(os.path.join(SRC, f"yf_{tk}_1d.csv")); x.index = L.ny(x.ts, "s").dt.date
        q = b1_daily(x); rp[tk] = {n: {c: L.stats(seg(q, a, b), c)["pf"] for c in L.COST} for n, a, b in SEG_B1}
    res["B1"] = dict(reached_target=bool(hit), statistical_evidence=bool(ev), main_boot=bt, segments=S, by_year=yr(inseg), neighbours=nb, replication=rp)
    print(f"== B1 觸帶突破  達標={hit} 統計證據={ev}  主檢驗 p={bt['p_one_sided']:.4f} PF95%=[{bt['pf95'][0]:.2f},{bt['pf95'][1]:.2f}]")
    for n, s in S.items():
        print(line(n, s))
    print("  逐年:", " ".join(f"{y}:{v[1]}" for y, v in yr(inseg).items()))
    for n, v in nb.items():
        print(f"  鄰近 {n}: " + " ".join(f"{a}={b:.2f}" for a, b in v.items()))
    for n, v in rp.items():
        print(f"  重現 {n}: " + " ".join(f"{a}={b['base']:.2f}/壓力{b['stress']:.2f}" for a, b in v.items()))

    Sx, sk = ndx_sessions(load_ndx(), list(d.index)); q = ndx_i3(Sx, d)
    G = {n: pack_seg(seg(q, a, b)) for n, a, b in SEG_ND}; m2 = seg(q, *SEG_ND[0][1:]); b2 = boot(m2)
    ok = G["主檢驗"]["stress"]["pf"] > 1
    res["I3_NDX"] = dict(idea_holds_elsewhere=bool(ok), main_boot=b2, segments=G, by_year=yr(q), days=len(Sx["days"]), skipped=sk, median_lev=float(np.median(q.lev)))
    print(f"\n== I3 於那斯達克 100(SOXL 等值) 想法成立={ok}  p={b2['p_one_sided']:.4f} PF95%=[{b2['pf95'][0]:.2f},{b2['pf95'][1]:.2f}]  "
          f"{Sx['days'][0]}→{Sx['days'][-1]} {len(Sx['days'])} 日(略過 {sk})倍率中位 {np.median(q.lev):.1f}")
    for n, s in G.items():
        print(line(n, s))
    print("  逐年:", " ".join(f"{y}:{v[1]}" for y, v in yr(q).items()))
    pd.concat([t.assign(strat="B1", venue="etf"), pp.assign(strat="B1", venue="perp"), q.assign(strat="I3_NDX", venue="ndx")]).to_csv(
        os.path.join(OUT, "g8_trades.csv"), index=False, lineterminator="\n")
    with open(os.path.join(OUT, "g8_results.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)


def fetch():
    import time
    from datetime import datetime, timezone

    import requests

    import soxl_fetch
    import spot_intraday as si
    os.makedirs(RAW, exist_ok=True)
    for tk in REPL:
        x = soxl_fetch.yahoo(tk, "1d", period1=0, period2=int(time.time())); x.to_csv(os.path.join(SRC, f"yf_{tk}_1d.csv"), index=False)
        print(f"yf {tk} 1d: {len(x)} {x.dt_ny.iloc[0]} → {x.dt_ny.iloc[-1]}")
    s = requests.Session(); s.headers.update({"User-Agent": "Mozilla/5.0"})
    m1, used, miss = si.load_hd_m1("NSXUSD", 2010, datetime.now(timezone.utc), session=s, raw_dir=RAW)
    m1 = m1.sort_values("open_time").drop_duplicates("open_time", keep="last").reset_index(drop=True)
    m1.to_pickle(NDX)
    print(f"NSXUSD 1m: {len(m1)} {pd.Timestamp(m1.open_time.iloc[0], unit='ms')} → {pd.Timestamp(m1.open_time.iloc[-1], unit='ms')}  缺 {miss}")


def tzcheck():
    raw = pd.read_pickle(NDX)
    for name, m in (("修正前", raw), ("修正後", fix_clock(raw)[0])):
        z = L.ny(m.open_time, "ms"); r = (m.close / m.open - 1).abs(); mins = z.dt.hour * 60 + z.dt.minute
        u = pd.to_datetime(m.open_time, unit="ms", utc=True)
        gap = (z.dt.tz_localize(None) - u.dt.tz_localize(None) == pd.Timedelta(hours=-4)) & (
            u.dt.tz_convert("Europe/Berlin").dt.tz_localize(None) - u.dt.tz_localize(None) == pd.Timedelta(hours=1))

        def jump(k, h):
            x = h * 60
            return r[k & mins.between(570 + x, 574 + x)].mean() / r[k & mins.between(565 + x, 569 + x)].mean()
        for lab, base in (("錯開週", gap), ("其餘", ~gap)):
            v = {int(y): [jump(base & (z.dt.year == y), h) for h in (-1, 0, 1)] for y in range(2011, 2027) if (base & (z.dt.year == y)).sum() > 2000}
            bad = [y for y, q in v.items() if int(np.argmax(q)) != 1]
            print(f"{name} {lab}: {len(v) - len(bad)}/{len(v)} 年的開盤跳動落在 9:30;不符 {bad}")


def selftest():
    ok = []

    def chk(n, c):
        ok.append(bool(c)); print(("PASS " if c else "FAIL ") + n)
    rng = np.random.default_rng(5)

    def world(n, steps=26 * 60, vol=.05):
        sd = vol / steps ** .5
        px = 50 * np.exp(np.cumsum(rng.normal(-sd ** 2 / 2, sd, n * steps))).reshape(n, steps)
        op = np.concatenate([[50], px.ravel()[:-1]]).reshape(n, steps)
        idx = [pd.Timestamp("2001-01-01").date() + pd.Timedelta(days=i) for i in range(n)]
        d = pd.DataFrame(dict(open=op[:, 0], high=np.maximum(px, op).max(1), low=np.minimum(px, op).min(1), close=px[:, -1]), index=idx)
        return d, op, px
    z = lambda a, b, s: 0.0
    d, op, px = world(400); U, D = bands(d); t = b1_daily(d).set_index("day")
    same, dif, cnt = 0, [], 0
    for i, day in enumerate(d.index):
        if not np.isfinite(U.iloc[i]):
            continue
        q = pd.DataFrame(dict(ts=np.arange(op.shape[1]) * 15., open=op[i], high=np.maximum(op[i], px[i]), low=np.minimum(op[i], px[i]), close=px[i]))
        r = b1_path(q, U.iloc[i], D.iloc[i], z); cnt += 1
        if (r is None) == (day not in t.index):
            same += 1
            if r:
                dif.append(abs(r["gross"] - t.gross[day]))
    chk(f"B1:日線算法 = 逐步走盤中路徑({same}/{cnt} 天同結果,毛報酬平均差 {np.mean(dif):.4%})", same == cnt and np.mean(dif) < .002)
    h = b1_daily(d.iloc[:250]); f = b1_daily(d)
    chk("B1:截斷資料不改變過去交易", h.equals(f[f.day <= d.index[249]].reset_index(drop=True)) and len(h) > 50)
    e = d.copy(); e.iloc[300, e.columns.get_loc("close")] *= 1.2; e.iloc[300, e.columns.get_loc("high")] *= 1.3
    a1, a2 = bands(e), bands(d)
    chk("B1:改當日高低收不改當日上下緣", a1[0].iloc[300] == a2[0].iloc[300] and a1[1].iloc[300] == a2[1].iloc[300])
    one = pd.DataFrame(dict(open=[100.] * 16, high=[101.] * 15 + [110.], low=[99.5] * 16, close=[101.] * 15 + [108.]))
    q = b1_daily(one)
    chk("B1:手算(U=max(100,101)×1.01=102.01,收 108)", abs(q.gross.iloc[-1] - (108 / 102.01 - 1)) < 1e-12 and q.side.iloc[-1] == 1)
    one.loc[15, "low"] = 90.; q = b1_daily(one)
    chk("B1:兩邊都碰 = 在對面邊停損", abs(q.gross.iloc[-1] - min(99 / 102.01 - 1, 1 - 102.01 / 99)) < 1e-12)
    m = [b1_daily(world(300)[0]).gross.mean() for _ in range(40)]
    tt = np.mean(m) / (np.std(m) / 40 ** .5)
    chk(f"B1:無漂移世界每筆毛報酬 {np.mean(m):+.3%}(t={tt:+.1f})", abs(np.mean(m)) < .0014)
    b = pd.DataFrame(dict(ts=[0, 900, 1800], open=[100, 103, 100.], high=[101, 104, 101.], low=[99, 102, 96.], close=[101, 103, 97.]))
    r = b1_path(b, 102., 98., z)
    chk("逐根版:跳空以開盤價成交 103、停損 98", r["side"] == 1 and abs(r["gross"] - (98 / 103 - 1)) < 1e-12)
    chk("半日市日期", {pd.Timestamp("2023-11-24").date(), pd.Timestamp("2023-07-03").date(), pd.Timestamp("2024-12-24").date()} <= half_days([pd.Timestamp("2023-01-03"), pd.Timestamp("2024-01-03")]))
    ps = []
    for _ in range(60):
        x = rng.normal(L.COST["base"], .03, 300); ps.append(boot(pd.DataFrame(dict(day=range(300), gross=x, fund=0.0)), reps=1000)["p_one_sided"])
    chk(f"拔靴 p:無優勢時 p<0.05 比例 {np.mean(np.array(ps) < .05):.0%}", np.mean(np.array(ps) < .05) <= .15)
    print(f"soxl_lab2: {sum(ok)}/{len(ok)} 通過")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = next((f for n, f in (("--fetch", fetch), ("--selftest", selftest), ("--tzcheck", tzcheck), ("--run", run)) if n in sys.argv), None)
    sys.exit(cmd() if cmd else print(__doc__))
