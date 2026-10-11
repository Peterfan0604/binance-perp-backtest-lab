# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BT = HERE.parents[1]
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

EPS = 0.0002
MAKER, TAKER, SLIP = 0.0002, 0.0005, 0.0002
S_MAKER, S_SLIP = 0.0004, 0.0004
GAP_MS = 5 * 60_000
LAM = 1.0
PHASES = (0.0, 0.25, 0.5, 0.75)
HALF = 201706
RECENT = 202201
TRIM = 0.01


class GridK:

    def __init__(self, K, A, delta, log_pos=False):
        self.K, self.A, self.delta = K, A, delta
        self.ep = []
        self.log_pos = log_pos
        self.plog = []
        self.start(0, False)

    def L(self, n):
        return self.A * math.exp(n * self.delta)

    def start(self, center, restart):
        self.center = center
        self.u = LAM / ((self.K - 1) * self.L(center))
        self.pos = 0.0
        self.cash = 0.0
        self.adv = 0.0
        self.fnot = 0.0
        self.cnot = 0.0
        self.nfill = 0
        self.skip = None
        self.restart = restart

    def _close(self, bar, kind):
        self.ep.append((bar, self.cash, self.adv, self.fnot, self.cnot, self.nfill, kind, self.restart))

    def cross(self, b, d, n, gap, is_open, ob):
        if self.skip is not None:
            if self.skip == (b, d) and is_open:
                self.center = n
                self.u = LAM / ((self.K - 1) * self.L(n))
                return
            self.skip = None
        k = n - self.center
        if -self.K < k < self.K:
            if gap:
                px = ob
            else:
                px = self.L(n)
                self.adv += EPS * px * self.u
            self.cash += d * self.u * px
            self.pos -= d * self.u
            self.fnot += self.u * px
            self.nfill += 1
            if self.log_pos:
                self.plog.append((b, self.pos))
        else:
            if is_open:
                px = ob
            else:
                px = self.L(n) * (1.0 + d * EPS)
            self.cash += self.pos * px
            self.cnot += abs(self.pos) * px
            self.pos = 0.0
            if self.log_pos:
                self.plog.append((b, 0.0))
            self._close(b, 0)
            self.start(n, False)
            if is_open:
                self.skip = (b, d)

    def force_close(self, bar, px):
        if self.pos != 0.0:
            self.cash += self.pos * px
            self.cnot += abs(self.pos) * px
            self.pos = 0.0
            if self.log_pos:
                self.plog.append((bar, 0.0))
        self._close(bar, 1)

    def settle(self, bar, px):
        if self.pos != 0.0:
            self.cash += self.pos * px
            self.pos = 0.0
            if self.log_pos:
                self.plog.append((bar, 0.0))
        self._close(bar, 2)


def run_engine(t, o, h, l, c, delta, phi, Ks, wins, order="A", log_pos=False):
    T, O, H, Lw, C = t.tolist(), o.tolist(), h.tolist(), l.tolist(), c.tolist()
    n = len(O)
    A = O[0] * math.exp(-phi * delta)
    up1, dn1 = 1.0 + EPS, 1.0 - EPS

    def U(m):
        return A * math.exp(m * delta) * up1

    def D(m):
        return A * math.exp(m * delta) * dn1

    def path(j, legs):
        out = []
        for dd, p in legs:
            if dd > 0:
                while p >= U(j + 1):
                    j += 1
                    out.append((1, j))
            else:
                while p <= D(j - 1):
                    j -= 1
                    out.append((-1, j))
        return out, j

    j = math.ceil(phi - 0.5)
    M = [GridK(K, A, delta, log_pos) for K in Ks]
    for m in M:
        m.start(j, False)
    stats = dict(amb=0, amb_diff=0, steps=0)

    def process(s, e, trade):
        nonlocal j
        Uj, Dj = U(j + 1), D(j - 1)
        for b in range(s, e):
            hb = H[b]
            lb = Lw[b]
            if hb < Uj and lb > Dj:
                continue
            ob, cb = O[b], C[b]
            if b > 0 and (ob >= Uj or ob <= Dj):
                gap = (T[b] - T[b - 1]) > GAP_MS
                seq, j = path(j, [(1 if ob >= Uj else -1, ob)])
                stats["steps"] += len(seq)
                if trade:
                    for d, lev in seq:
                        for m in M:
                            m.cross(b, d, lev, gap, True, ob)
            hf = [(1, hb), (-1, lb), (1, cb)]
            lf = [(-1, lb), (1, hb), (-1, cb)]
            if hb == ob or lb == cb:
                legs = hf
            elif lb == ob or hb == cb:
                legs = lf
            else:
                near_high = (hb - ob) <= (ob - lb)
                legs = hf if near_high else lf
                sh, jh = path(j, hf)
                sl, jl = path(j, lf)
                if len(sh) != len(sl) or jh != jl:
                    stats["amb"] += 1
                if order == "B" and len(sh) != len(sl):
                    legs = hf if len(sh) < len(sl) else lf
            seq, j = path(j, legs)
            stats["steps"] += len(seq)
            if trade:
                for d, lev in seq:
                    for m in M:
                        m.cross(b, d, lev, False, False, ob)
            Uj, Dj = U(j + 1), D(j - 1)

    b0 = 0
    active_at_end = True
    for bs, be in list(wins):
        process(b0, bs, True)
        for m in M:
            m.force_close(bs - 1, C[bs - 1])
        process(bs, be, False)
        if be < n:
            for m in M:
                m.start(j, True)
            active_at_end = True
        else:
            active_at_end = False
        b0 = be
    if b0 < n:
        process(b0, n, True)
    if active_at_end:
        for m in M:
            m.settle(n - 1, C[n - 1])
    return M, stats


def month_of(ms):
    d = pd.to_datetime(np.asarray(ms, dtype="int64"), unit="ms", utc=True)
    return (d.year * 100 + d.month).to_numpy().astype(np.int64)


MONDAY0 = int(pd.Timestamp("1970-01-05", tz="UTC").value // 10**6)


def week_of(ms):
    return ((np.asarray(ms, dtype="int64") - MONDAY0) // (7 * 86_400_000)).astype(np.int64)


def episodes_frame(m, t):
    E = pd.DataFrame(m.ep, columns=["end_bar", "cash", "adv", "fnot", "cnot", "nfill", "kind", "restart"])
    E["t_end"] = t[E.end_bar.to_numpy()]
    E["G"] = E.cash + E.adv
    E["N"] = E.cash - MAKER * E.fnot - (TAKER + SLIP) * E.cnot
    E["N_stress"] = E.cash - S_MAKER * E.fnot - (TAKER + S_SLIP) * E.cnot
    E["empty_restart"] = E.restart & (E.nfill == 0) & (E.cash == 0.0)
    return E


def period_table(E, keys, key_fn, trim=0.0, fund=None):
    X = E[~E.empty_restart].copy()
    if trim > 0:
        k = int(math.floor(len(X) * trim))
        if k > 0:
            X = X.drop(X.G.nlargest(k).index)
    X["key"] = key_fn(X.t_end.to_numpy())
    g = X.groupby("key")
    out = pd.DataFrame(index=pd.Index(keys, name="key"))
    for col in ("G", "N", "N_stress", "adv", "fnot", "cnot", "cash"):
        out[col] = g[col].sum().reindex(keys).fillna(0.0)
    out["n_ep"] = g.size().reindex(keys).fillna(0.0)
    out["n_fill"] = g.nfill.sum().reindex(keys).fillna(0.0)
    E2 = E.copy()
    E2["key"] = key_fn(E2.t_end.to_numpy())
    out["n_ep_all"] = E2.groupby("key").size().reindex(keys).fillna(0.0)
    out["fund"] = 0.0
    if fund is not None and len(fund):
        fk = key_fn(fund.t.to_numpy())
        out["fund"] = pd.Series(fund.pnl.to_numpy()).groupby(fk).sum().reindex(keys).fillna(0.0).to_numpy()
    return out


def bars_from_windows(t, wins_ms):
    out = []
    for s_ms, e_ms in wins_ms:
        bs = int(np.searchsorted(t, s_ms, side="left"))
        be = int(np.searchsorted(t, e_ms, side="left"))
        if be > bs:
            out.append((bs, be))
    return out


def hd_family(Ks=(8, 16), delta=0.02, order="A", bars=None, wins=None, phases=PHASES, verbose=True):
    import grid_lab as GL
    t0 = time.time()
    if bars is None:
        bars = GL.load_hd_wti()
    t, o, h, l, c = bars["t"], bars["o"], bars["h"], bars["l"], bars["c"]
    if wins is None:
        wms, _ = GL.roll_windows_wti(bars)
        wins = bars_from_windows(t, wms)
    keys = sorted(set(month_of(t).tolist()))
    acc = {K: dict(main=None, trim=None) for K in Ks}
    diag = {}
    for ph in phases:
        M, st = run_engine(t, o, h, l, c, delta, ph, Ks, wins, order=order)
        diag[ph] = st
        for m in M:
            E = episodes_frame(m, t)
            for nm, tr in (("main", 0.0), ("trim", TRIM)):
                P = period_table(E, keys, month_of, trim=tr) / len(phases)
                acc[m.K][nm] = P if acc[m.K][nm] is None else acc[m.K][nm] + P
            diag[(ph, m.K)] = dict(n_ep=len(E), n_ep_nonempty=int((~E.empty_restart).sum()),
                                   kinds=E.kind.value_counts().to_dict())
        if verbose:
            print("  相位 %.2f 完成(%.0f 秒)steps=%d amb=%d" % (ph, time.time() - t0, st["steps"], st["amb"]), flush=True)
    return acc, keys, diag, wins


def summarize_month(P, keys):
    k = np.asarray(keys)
    G, N = P.G.to_numpy(), P.N.to_numpy()
    h1, h2, rc = k < HALF, k >= HALF, k >= RECENT
    return dict(mean_G=float(G.mean()), ann_gross=12 * float(G.mean()), ann_net=12 * float(N.mean()),
                ann_net_stress=12 * float(P.N_stress.mean()), ep_per_month=float(P.n_ep.mean()),
                ep_per_month_all=float(P.n_ep_all.mean()), fills_per_month=float(P.n_fill.mean()),
                cost_per_year=12 * float((P.adv + MAKER * P.fnot + (TAKER + SLIP) * P.cnot).mean()),
                h1=float(G[h1].mean()), h2=float(G[h2].mean()), recent=float(G[rc].mean()),
                recent_ann_net=12 * float(N[rc].mean()), worst_month_net=float(N.min()),
                mdd_net=float((np.maximum.accumulate(np.concatenate([[0], np.cumsum(N)])) -
                               np.concatenate([[0], np.cumsum(N)])).max()),
                n_months=len(G), se_iid=float(G.std(ddof=1) / math.sqrt(len(G))))


def nymex_holidays(year):
    from dateutil.easter import easter

    def nth(y, mo, wd, k):
        d = pd.Timestamp(y, mo, 1)
        d += pd.Timedelta(days=(wd - d.weekday()) % 7)
        return d + pd.Timedelta(weeks=k - 1)

    def last(y, mo, wd):
        d = pd.Timestamp(y, mo, 1) + pd.offsets.MonthEnd(0)
        return d - pd.Timedelta(days=(d.weekday() - wd) % 7)

    def observed(d):
        return d - pd.Timedelta(days=1) if d.weekday() == 5 else (d + pd.Timedelta(days=1) if d.weekday() == 6 else d)

    y = year
    hs = [observed(pd.Timestamp(y, 1, 1)), nth(y, 1, 0, 3), nth(y, 2, 0, 3),
          pd.Timestamp(easter(y)) - pd.Timedelta(days=2), last(y, 5, 0), observed(pd.Timestamp(y, 7, 4)),
          nth(y, 9, 0, 1), nth(y, 11, 3, 4), observed(pd.Timestamp(y, 12, 25))]
    if y >= 2022:
        hs.append(observed(pd.Timestamp(y, 6, 19)))
    return set(d.normalize() for d in hs)


def is_bd(d):
    return d.weekday() < 5 and d.normalize() not in nymex_holidays(d.year)


def prev_bd(d, k=1):
    x = d
    for _ in range(k):
        x = x - pd.Timedelta(days=1)
        while not is_bd(x):
            x = x - pd.Timedelta(days=1)
    return x


def cl_last_trade(contract_month):
    cm = pd.Timestamp(contract_month)
    pm = cm - pd.DateOffset(months=1)
    d25 = pd.Timestamp(pm.year, pm.month, 25)
    return prev_bd(d25, 3 if is_bd(d25) else 4).normalize()


def perp_windows_ms(t_first, t_last):
    ny = "America/New_York"
    first = pd.Timestamp(t_first, unit="ms", tz="UTC").tz_convert(ny)
    last = pd.Timestamp(t_last, unit="ms", tz="UTC").tz_convert(ny)
    out = []
    for p in pd.period_range(first.tz_localize(None).to_period("M"), last.tz_localize(None).to_period("M") + 2, freq="M"):
        E = cl_last_trade(p.to_timestamp())
        s = pd.Timestamp(prev_bd(E).strftime("%Y-%m-%d") + " 14:30").tz_localize(ny)
        e = pd.Timestamp(E.strftime("%Y-%m-%d") + " 14:30").tz_localize(ny)
        s_ms, e_ms = int(s.tz_convert("UTC").value // 10**6), int(e.tz_convert("UTC").value // 10**6)
        if t_first < s_ms <= t_last:
            out.append((s_ms, e_ms, E.strftime("%Y-%m-%d")))
    return sorted(set(out))


def load_perp_own(sym):
    k = pd.read_csv(BT / "spot_cache" / "grid" / ("%s_1m.csv" % sym)).sort_values("open_time", kind="stable")
    k = k.drop_duplicates("open_time")
    t = k.open_time.to_numpy(np.int64)
    o, h, l, c = (k[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    h = np.maximum(h, np.maximum(o, c))
    l = np.minimum(l, np.minimum(o, c))
    fm = pd.read_csv(BT / "spot_cache" / "grid" / ("%s_funding_monthly.csv" % sym))
    fo = pd.read_csv(BT / "spot_cache" / "grid" / ("%s_funding_oct.csv" % sym))
    F = pd.concat([pd.DataFrame(dict(t=fm.calc_time.astype("int64"), rate=fm.last_funding_rate.astype(float),
                                     mark=np.nan)),
                   pd.DataFrame(dict(t=fo.fundingTime.astype("int64"), rate=fo.fundingRate.astype(float),
                                     mark=pd.to_numeric(fo.markPrice, errors="coerce")))], ignore_index=True)
    F["tm"] = (F.t // 60_000) * 60_000
    F = F.sort_values("tm").drop_duplicates("tm", keep="last")
    F = F[(F.tm > t[0]) & (F.tm <= t[-1] + 60_000)].reset_index(drop=True)
    return dict(t=t, o=o, h=h, l=l, c=c), F


def funding_own(m, bars, F):
    t, c = bars["t"], bars["c"]
    pl = m.plog
    pb = np.array([x[0] for x in pl], dtype=np.int64) if pl else np.zeros(0, np.int64)
    pp = np.array([x[1] for x in pl]) if pl else np.zeros(0)
    rows = []
    for tm, rate, mark in zip(F.tm.to_numpy(), F.rate.to_numpy(), F.mark.to_numpy()):
        bf = int(np.searchsorted(t, tm, side="left")) - 1
        i = int(np.searchsorted(pb, bf, side="right")) - 1
        pos = pp[i] if i >= 0 else 0.0
        px = mark if np.isfinite(mark) else c[max(bf, 0)]
        rows.append((tm, -pos * px * rate, pos))
    return pd.DataFrame(rows, columns=["t", "pnl", "pos"])


def perp_family(sym, Ks=(8, 16), delta=0.02, phases=PHASES):
    bars, F = load_perp_own(sym)
    t = bars["t"]
    wms = perp_windows_ms(int(t[0]), int(t[-1]))
    wins = bars_from_windows(t, [(a, b) for a, b, _ in wms])
    keys = sorted(set(week_of(t).tolist()))
    acc = {K: None for K in Ks}
    fund_check = {}
    for ph in phases:
        M, st = run_engine(t, bars["o"], bars["h"], bars["l"], bars["c"], delta, ph, Ks, wins, log_pos=True)
        for m in M:
            E = episodes_frame(m, t)
            fu = funding_own(m, bars, F)
            P = period_table(E, keys, week_of, fund=fu) / len(phases)
            acc[m.K] = P if acc[m.K] is None else acc[m.K] + P
            fund_check[(ph, m.K)] = dict(mean_pos_at_funding=float(fu.pos.mean()), fund_sum=float(fu.pnl.sum()),
                                         mean_rate=float(F.rate.mean()))
    res = {}
    for K in Ks:
        P = acc[K]
        G, N = P.G.to_numpy(), (P.N + P.fund).to_numpy()
        res[K] = dict(mean_G=float(G.mean()), ann_gross=52.18 * float(G.mean()), ann_net=52.18 * float(N.mean()),
                      ann_fund=52.18 * float(P.fund.mean()), ep_per_week=float(P.n_ep.mean()),
                      ep_per_week_all=float(P.n_ep_all.mean()), n_weeks=len(G))
    return res, wms, fund_check


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="0,0.25,0.5,0.75")
    ap.add_argument("--orderB", action="store_true")
    ap.add_argument("--perp", action="store_true")
    ap.add_argument("--out", default=str(HERE / "v2_indep_result.json"))
    a = ap.parse_args()
    phases = tuple(float(x) for x in a.phases.split(","))
    out = dict(phases=phases)
    t0 = time.time()
    acc, keys, diag, wins = hd_family(phases=phases)
    out["n_windows"] = len(wins)
    out["n_months"] = len(keys)
    out["hd_main"] = {K: summarize_month(acc[K]["main"], keys) for K in acc}
    out["hd_trim_mean_G"] = {K: float(acc[K]["trim"].G.mean()) for K in acc}
    out["diag"] = {str(k): v for k, v in diag.items()}
    print("HistData 主版完成 %.0f 秒" % (time.time() - t0), flush=True)
    if a.orderB:
        accB, _, diagB, _ = hd_family(phases=phases, order="B")
        out["hd_orderB"] = {K: summarize_month(accB[K]["main"], keys) for K in accB}
        print("順序 B 完成 %.0f 秒" % (time.time() - t0), flush=True)
    if a.perp:
        out["perp"] = {}
        for sym in ("CLUSDT", "BZUSDT"):
            r, wms, fc = perp_family(sym, phases=phases)
            out["perp"][sym] = dict(res=r, windows=[(a_, b_, e_) for a_, b_, e_ in wms],
                                    fund_check={str(k): v for k, v in fc.items()})
        print("永續完成 %.0f 秒" % (time.time() - t0), flush=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out["hd_main"], indent=1))
