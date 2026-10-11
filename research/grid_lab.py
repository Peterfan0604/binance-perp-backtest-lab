# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
RAW_HD = HERE / "spot_cache" / "raw_histdata"
GRID_DIR = HERE / "spot_cache" / "grid"
EIA_FILE = HERE / "spot_cache" / "fundamental" / "eia_wti_futures.csv"
OUT_DIR = HERE / "research_out" / "grid_lab"
PREREG = HERE / "docs" / "G6提案_原油網格_預先登記_2026-10-11.md"
NULL_FILE = OUT_DIR / "null_maxz.json"

SEED = 20261011
DELTAS = (0.0025, 0.005, 0.01, 0.02)
KS = (4, 8, 16)
PHASES = (0.0, 0.25, 0.5, 0.75)
EPS = 0.0002
GAP_MS = 5 * 60_000
MAKER, TAKER, SLIP = 0.0002, 0.0005, 0.0002
STRESS_MAKER, STRESS_SLIP = 0.0004, 0.0004
LAM = 1.0
BOOT_REPS = 2000
BOOT_BLOCK_M = 3
BOOT_BLOCK_W = 2
Z_BONF = 2.638
TRIM_TOP = 0.01
HD_FIRST_YEAR, HD_LAST_YEAR = 2010, 2023
HALF_SPLIT = 201706
HD_RECENT = 202201
PERPS = ("CLUSDT", "BZUSDT")
CHUNK = 1_000_000
CELLS = [(d, k) for d in DELTAS for k in KS]
NULL_BLOCK = 60
FAMILY_MIN_NET_SHARE = 0.01


def cell_name(d, k):
    return "d%.2f%%_K%d" % (d * 100, k)


def sha256_file(p) -> str | None:
    try:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()
    except Exception:
        return None


def month_key(t_ms):
    d = np.asarray(t_ms, dtype="int64").astype("datetime64[ms]")
    y = d.astype("datetime64[Y]").astype(int) + 1970
    m = d.astype("datetime64[M]").astype(int) % 12 + 1
    return (y * 100 + m).astype(np.int64)


WEEK0 = 345_600_000


def week_key(t_ms):
    return ((np.asarray(t_ms, dtype="int64") - WEEK0) // 604_800_000).astype(np.int64)


def sanitize_bars(t, o, h, l, c):
    t = np.asarray(t, dtype=np.int64)
    o = np.asarray(o, dtype=float)
    h = np.asarray(h, dtype=float)
    l = np.asarray(l, dtype=float)
    c = np.asarray(c, dtype=float)
    hh = np.maximum(h, np.maximum(o, c))
    ll = np.minimum(l, np.minimum(o, c))
    fixed = int(((hh != h) | (ll != l)).sum())
    if (ll <= 0).any():
        raise ValueError("價格 ≤ 0,對數格線不能用")
    order = np.argsort(t, kind="stable")
    return dict(t=t[order], o=o[order], h=hh[order], l=ll[order], c=c[order]), fixed


def load_hd_wti(first=HD_FIRST_YEAR, last=HD_LAST_YEAR):
    import spot_intraday as SI
    frames = []
    for y in range(first, last + 1):
        p = RAW_HD / ("WTIUSD_%d.zip" % y)
        if p.exists():
            frames.append(SI.read_hd_zip(str(p)))
    if not frames:
        raise FileNotFoundError("沒有 HistData WTI 原始檔:先跑 python spot_intraday.py --fetch --names HD_WTIUSD")
    m = pd.concat(frames, ignore_index=True).drop_duplicates("open_time").sort_values("open_time")
    bars, fixed = sanitize_bars(m.open_time.values, m.open.values, m.high.values, m.low.values, m.close.values)
    bars["fixed"] = fixed
    return bars


def load_perp(sym):
    k = pd.read_csv(GRID_DIR / ("%s_1m.csv" % sym))
    bars, fixed = sanitize_bars(k.open_time.values, k.open.values, k.high.values, k.low.values, k.close.values)
    bars["fixed"] = fixed
    fr = []
    fm = GRID_DIR / ("%s_funding_monthly.csv" % sym)
    if fm.exists():
        f = pd.read_csv(fm)
        if len(f):
            fr.append(pd.DataFrame(dict(t=f.calc_time.astype("int64"), rate=f.last_funding_rate.astype(float),
                                        mark=np.nan)))
    fo = GRID_DIR / ("%s_funding_oct.csv" % sym)
    if fo.exists():
        f = pd.read_csv(fo)
        if len(f):
            fr.append(pd.DataFrame(dict(t=f.fundingTime.astype("int64"), rate=f.fundingRate.astype(float),
                                        mark=pd.to_numeric(f.markPrice, errors="coerce"))))
    F = pd.concat(fr, ignore_index=True) if fr else pd.DataFrame(columns=["t", "rate", "mark"])
    F["t"] = (F.t // 60_000) * 60_000
    F = F.sort_values("t").drop_duplicates("t", keep="last")
    F = F[(F.t > bars["t"][0]) & (F.t <= bars["t"][-1] + 60_000)]
    bars["fund_t"] = F.t.to_numpy(np.int64)
    bars["fund_rate"] = F.rate.to_numpy(float)
    bars["fund_mark"] = F.mark.to_numpy(float)
    return bars


def _nymex_holidays(start="2009-01-01", end="2027-12-31"):
    from pandas.tseries.holiday import (AbstractHolidayCalendar, Holiday, USMartinLutherKingJr, USPresidentsDay,
                                        GoodFriday, USMemorialDay, USLaborDay, USThanksgivingDay, nearest_workday)

    class _Cal(AbstractHolidayCalendar):
        rules = [Holiday("NewYear", month=1, day=1, observance=nearest_workday), USMartinLutherKingJr,
                 USPresidentsDay, GoodFriday, USMemorialDay,
                 Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
                 Holiday("July4", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
                 Holiday("Christmas", month=12, day=25, observance=nearest_workday)]
    return _Cal().holidays(start, end)


def cl_expiry(contract_month, hol=None):
    hol = _nymex_holidays() if hol is None else hol
    bd = pd.offsets.CustomBusinessDay(holidays=hol)
    m = pd.Timestamp(contract_month) - pd.DateOffset(months=1)
    d25 = pd.Timestamp(m.year, m.month, 25)
    is_bd = d25.weekday() < 5 and d25 not in set(hol)
    return (d25 - (3 if is_bd else 4) * bd).normalize()


def roll_windows_wti(bars, eia_path=EIA_FILE):
    t = bars["t"]
    c = bars["c"]
    et = pd.to_datetime(t, unit="ms", utc=True).tz_convert("America/New_York").tz_localize(None)
    hm = et.hour * 60 + et.minute
    sel = (hm >= 14 * 60 + 15) & (hm <= 14 * 60 + 29)
    s = pd.DataFrame(dict(day=et[sel].normalize(), close=c[sel], t=t[sel])).groupby("day").last()
    eia = pd.read_csv(eia_path, parse_dates=["date"]).set_index("date")[["F1", "F2"]]
    j = eia.join(s, how="inner").dropna()
    days = list(j.index)
    hol = _nymex_holidays()
    first_day, last_day = et[0].normalize(), et[-1].normalize()
    months = pd.period_range(first_day.to_period("M") + 1, last_day.to_period("M") + 2, freq="M")
    rows, wins = [], []
    for p in months:
        E = cl_expiry(p.to_timestamp(), hol)
        if E < first_day or E > last_day:
            continue
        w = j[(j.index > E - pd.Timedelta(days=20)) & (j.index <= E + pd.Timedelta(days=5))]
        if len(w) < 2:
            rows.append(dict(E=E.date().isoformat(), status="no_snap"))
            continue
        old_d, new_d, marg = [], [], []
        for d, r in w.iterrows():
            if d <= E:
                old_px, new_px, other = r.F1, r.F2, r.F1
                sp = abs(r.F2 - r.F1)
                m_ = max(0.25 * sp, 0.02)
                ro = abs(r.close - old_px) + m_ < abs(r.close - new_px)
                rn = abs(r.close - new_px) + m_ < abs(r.close - old_px)
            else:
                sp = abs(r.F2 - r.F1)
                m_ = max(0.25 * sp, 0.02)
                ro = False
                rn = abs(r.close - r.F1) + m_ < abs(r.close - r.F2)
            old_d.append(ro)
            new_d.append(rn)
            marg.append(sp)
        idx = list(w.index)
        d1 = None
        for k in range(len(idx)):
            if old_d[k] and not any(old_d[k + 1:]):
                d1 = k
        d2 = None
        if d1 is not None:
            for k in range(d1 + 1, len(idx)):
                if new_d[k]:
                    d2 = k
                    break
        if d1 is not None and d2 is not None:
            a, b = idx[d1], idx[d2]
            status = "ok"
        else:
            after = [d for d in days if d > E]
            on_e = [d for d in days if d <= E]
            if not after or not on_e:
                rows.append(dict(E=E.date().isoformat(), status="edge"))
                continue
            a, b = on_e[-1], after[0]
            status = "fallback"
        s_ms = int(j.loc[a, "t"]) + 60_000
        e_ms = int(j.loc[b, "t"]) + 60_000
        sp_a = float(j.loc[a, "F2"] - j.loc[a, "F1"])
        wins.append((s_ms, e_ms))
        rows.append(dict(E=E.date().isoformat(), status=status, d1=a.date().isoformat(), d2=b.date().isoformat(),
                         sp_at_d1=round(sp_a, 3), hours=round((e_ms - s_ms) / 3.6e6, 1)))
    wins = sorted(set(wins))
    merged = []
    for s_ms, e_ms in wins:
        if merged and s_ms <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e_ms))
        else:
            merged.append((s_ms, e_ms))
    return merged, pd.DataFrame(rows)


def windows_to_bars(t, windows_ms):
    out = []
    for s_ms, e_ms in windows_ms:
        bs = int(np.searchsorted(t, s_ms, "left"))
        be = int(np.searchsorted(t, e_ms, "left"))
        if be > bs:
            out.append((bs, be))
    return out


def perp_reset_windows_ms(t_first_ms, t_last_ms, hol=None):
    hol = _nymex_holidays() if hol is None else hol
    bd = pd.offsets.CustomBusinessDay(holidays=hol)
    first = pd.Timestamp(int(t_first_ms), unit="ms", tz="UTC").tz_convert("America/New_York").tz_localize(None)
    last = pd.Timestamp(int(t_last_ms), unit="ms", tz="UTC").tz_convert("America/New_York").tz_localize(None)
    out = []
    for p in pd.period_range(first.to_period("M"), last.to_period("M") + 2, freq="M"):
        E = cl_expiry(p.to_timestamp(), hol)
        s = (E - bd).normalize() + pd.Timedelta(hours=14, minutes=30)
        e = E.normalize() + pd.Timedelta(hours=14, minutes=30)
        s_ms = int(pd.Timestamp(s).tz_localize("America/New_York").tz_convert("UTC").value // 10**6)
        e_ms = int(pd.Timestamp(e).tz_localize("America/New_York").tz_convert("UTC").value // 10**6)
        if t_first_ms < s_ms <= t_last_ms:
            out.append((s_ms, e_ms))
    return sorted(set(out))


def perp_reset_windows(t):
    return windows_to_bars(t, perp_reset_windows_ms(int(t[0]), int(t[-1])))


def level_arrays(o, h, l, c, A, delta, eps=EPS):
    la, lu, ld = math.log(A), math.log1p(eps), math.log1p(-eps)

    def up(p):
        return np.floor((np.log(p) - la - lu) / delta).astype(np.int64)

    def dn(p):
        return np.ceil((np.log(p) - la - ld) / delta).astype(np.int64)
    return up(o), dn(o), up(h), dn(l), up(c), dn(c)


def skeleton(bars, A, delta, eps=EPS, gap_ms=GAP_MS, order="near"):
    t, o, h, l, c = bars["t"], bars["o"], bars["h"], bars["l"], bars["c"]
    n = len(o)
    o_up, o_dn, h_up, l_dn, c_up, c_dn = level_arrays(o, h, l, c, A, delta, eps)
    gapf = np.empty(n, dtype=bool)
    gapf[0] = True
    gapf[1:] = np.diff(t) > gap_ms
    near_h = (h - o) <= (o - l)
    det_h = (h == o) | (l == c)
    det_l = ~det_h & ((l == o) | (h == c))
    j = int(math.floor(math.log(o[0] / A) / delta + 0.5))
    j0 = j
    sb, sd, sl, sg, so = [], [], [], [], []
    amb_b = amb_s = 0
    fewest = order == "fewest"
    for s0 in range(0, n, CHUNK):
        e0 = min(n, s0 + CHUNK)
        HU = h_up[s0:e0].tolist()
        LD = l_dn[s0:e0].tolist()
        for r in range(e0 - s0):
            hu = HU[r]
            ld = LD[r]
            if hu <= j and ld >= j:
                continue
            b = s0 + r
            ou = int(o_up[b])
            if ou > j:
                g = bool(gapf[b])
                for k in range(j + 1, ou + 1):
                    sb.append(b); sd.append(1); sl.append(k); sg.append(g); so.append(True)
                j = ou
            else:
                od = int(o_dn[b])
                if od < j:
                    g = bool(gapf[b])
                    for k in range(j - 1, od - 1, -1):
                        sb.append(b); sd.append(-1); sl.append(k); sg.append(g); so.append(True)
                    j = od
            a1 = hu if hu > j else j
            b1 = ld if ld < a1 else a1
            cu = int(c_up[b])
            c1 = cu if cu > b1 else b1
            n_h = (a1 - j) + (a1 - b1) + (c1 - b1)
            a2 = ld if ld < j else j
            b2 = hu if hu > a2 else a2
            cd = int(c_dn[b])
            c2 = cd if cd < b2 else b2
            n_l = (j - a2) + (b2 - a2) + (b2 - c2)
            if n_h == 0 and n_l == 0:
                continue
            if det_h[b]:
                use_h = True
            elif det_l[b]:
                use_h = False
            else:
                use_h = bool(near_h[b])
                if n_h != n_l or c1 != c2:
                    amb_b += 1
                    amb_s += max(n_h, n_l)
                    if fewest and n_h != n_l:
                        use_h = n_h < n_l
            if use_h:
                for k in range(j + 1, a1 + 1):
                    sb.append(b); sd.append(1); sl.append(k); sg.append(False); so.append(False)
                for k in range(a1 - 1, b1 - 1, -1):
                    sb.append(b); sd.append(-1); sl.append(k); sg.append(False); so.append(False)
                for k in range(b1 + 1, c1 + 1):
                    sb.append(b); sd.append(1); sl.append(k); sg.append(False); so.append(False)
                j = c1
            else:
                for k in range(j - 1, a2 - 1, -1):
                    sb.append(b); sd.append(-1); sl.append(k); sg.append(False); so.append(False)
                for k in range(a2 + 1, b2 + 1):
                    sb.append(b); sd.append(1); sl.append(k); sg.append(False); so.append(False)
                for k in range(b2 - 1, c2 - 1, -1):
                    sb.append(b); sd.append(-1); sl.append(k); sg.append(False); so.append(False)
                j = c2
    return dict(sbar=sb, sdir=sd, slev=sl, sgap=sg, sopen=so, j0=j0, n_amb_bars=amb_b, n_amb_steps=amb_s)


def walk(sk, K, bars, A, delta, eps=EPS, maker=MAKER, taker=TAKER, slip=SLIP, lam=LAM, windows=(), want_pos=False):
    sbar, sdir, slev, sgap = sk["sbar"], sk["sdir"], sk["slev"], sk["sgap"]
    sopen = sk.get("sopen") or [False] * len(sbar)
    o, c = bars["o"], bars["c"]
    nb = len(c)
    ex = math.exp
    cc = taker + slip
    W = list(windows)
    wi, nw = 0, len(W)
    E_bar, E_G, E_adv, E_fee, E_stop, E_n, E_kind = [], [], [], [], [], [], []
    P_bar, P_pos = [], []
    level = sk["j0"]
    center = level
    active = True
    u = lam / ((K - 1) * A * ex(center * delta))
    pos = cash = adv = fee = stopc = 0.0
    nf = 0
    resume = -1
    skip_bar, skip_dir = -1, 0

    def close_ep(bar, kind):
        E_bar.append(bar); E_G.append(cash + adv); E_adv.append(adv); E_fee.append(fee)
        E_stop.append(stopc); E_n.append(nf); E_kind.append(kind)

    for i in range(len(sbar)):
        b = sbar[i]
        d = sdir[i]
        lv = slev[i]
        g = sgap[i]
        so = sopen[i]
        while wi < nw and W[wi][0] <= b:
            bs, be = W[wi]
            if active:
                if pos != 0.0:
                    px = c[bs - 1] if bs > 0 else o[0]
                    cash += pos * px
                    stopc += cc * abs(pos) * px
                    pos = 0.0
                    if want_pos:
                        P_bar.append(max(bs - 1, 0)); P_pos.append(0.0)
                close_ep(max(bs - 1, 0), 1)
                active = False
            resume = max(resume, be)
            wi += 1
        if not active:
            if b < resume:
                level = lv
                continue
            active = True
            center = level
            u = lam / ((K - 1) * A * ex(center * delta))
            pos = cash = adv = fee = stopc = 0.0
            nf = 0
            skip_bar = -1
        if skip_bar == b and so and d == skip_dir:
            center = lv
            level = lv
            u = lam / ((K - 1) * A * ex(center * delta))
            continue
        skip_bar = -1
        kn = lv - center
        if -K < kn < K:
            q = -d * u
            if g:
                px = o[b]
            else:
                px = A * ex(lv * delta)
                adv += eps * px * u
            cash -= q * px
            pos += q
            fee += maker * u * px
            nf += 1
            if want_pos:
                P_bar.append(b); P_pos.append(pos)
        else:
            px = o[b] if (g or so) else A * ex(lv * delta) * (1.0 + d * eps)
            cash += pos * px
            stopc += cc * abs(pos) * px
            pos = 0.0
            if want_pos:
                P_bar.append(b); P_pos.append(0.0)
            close_ep(b, 0)
            center = lv
            u = lam / ((K - 1) * A * ex(center * delta))
            cash = adv = fee = stopc = 0.0
            nf = 0
            if so:
                skip_bar, skip_dir = b, d
        level = lv
    while active and wi < nw and W[wi][0] < nb:
        bs, be = W[wi]
        if pos != 0.0:
            px = c[bs - 1] if bs > 0 else o[0]
            cash += pos * px
            stopc += cc * abs(pos) * px
            pos = 0.0
            if want_pos:
                P_bar.append(max(bs - 1, 0)); P_pos.append(0.0)
        close_ep(max(bs - 1, 0), 1)
        active = False
        wi += 1
    if active:
        if pos != 0.0:
            cash += pos * c[-1]
            pos = 0.0
            if want_pos:
                P_bar.append(nb - 1); P_pos.append(0.0)
        close_ep(nb - 1, 2)
    out = dict(end_bar=np.asarray(E_bar, dtype=np.int64), G=np.asarray(E_G), adv=np.asarray(E_adv),
               fee=np.asarray(E_fee), stop=np.asarray(E_stop), nfill=np.asarray(E_n, dtype=np.int64),
               kind=np.asarray(E_kind, dtype=np.int64))
    if want_pos:
        out["pos_bar"] = np.asarray(P_bar, dtype=np.int64)
        out["pos"] = np.asarray(P_pos)
    return out


def funding_pnl(ep, bars):
    ft = bars.get("fund_t")
    if ft is None or len(ft) == 0 or "pos_bar" not in ep:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    t, c = bars["t"], bars["c"]
    bf = np.searchsorted(t, ft, "left") - 1
    idx = np.searchsorted(ep["pos_bar"], bf, "right") - 1
    pos = np.where(idx >= 0, ep["pos"][np.maximum(idx, 0)], 0.0)
    mark = bars["fund_mark"]
    px = np.where(np.isfinite(mark), mark, c[np.maximum(bf, 0)])
    return ft, -pos * px * bars["fund_rate"]


def period_sums(keys_all, ep, bars, key_fn, trim=0.0, fund=None):
    pos_of = {k: i for i, k in enumerate(keys_all)}
    n = len(keys_all)
    keep = np.ones(len(ep["G"]), dtype=bool)
    if trim > 0 and len(ep["G"]) > 0:
        m = int(math.floor(len(ep["G"]) * trim))
        if m > 0:
            keep[np.argsort(ep["G"])[-m:]] = False
    kk = key_fn(bars["t"][ep["end_bar"][keep]])
    ii = np.array([pos_of[k] for k in kk.tolist()], dtype=np.int64)
    out = {}
    for name in ("G", "adv", "fee", "stop"):
        out[name] = np.bincount(ii, weights=ep[name][keep], minlength=n)
    out["n_ep"] = np.bincount(ii, minlength=n).astype(float)
    out["n_fill"] = np.bincount(ii, weights=ep["nfill"][keep].astype(float), minlength=n)
    out["fund"] = np.zeros(n)
    if fund is not None and len(fund[0]):
        fk = key_fn(fund[0])
        fi = np.array([pos_of.get(k, -1) for k in fk.tolist()], dtype=np.int64)
        ok = fi >= 0
        out["fund"] = np.bincount(fi[ok], weights=fund[1][ok], minlength=n)
    return out


def net_of(s):
    return s["G"] - s["adv"] - s["fee"] - s["stop"] + s["fund"]


def block_boot_se(x, block, reps, seed):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        return float("nan")
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    idx = idx.reshape(reps, -1)[:, :n]
    return float(x[idx].mean(axis=1).std(ddof=1))


def zstat(x, block, reps=BOOT_REPS, seed=SEED):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        return dict(mean=float(x.mean()) if n else float("nan"), se=float("nan"), z=float("nan"), n=n)
    se_iid = float(x.std(ddof=1) / math.sqrt(n))
    se_b = block_boot_se(x, block, reps, seed)
    se = max(se_iid, se_b if np.isfinite(se_b) else 0.0)
    m = float(x.mean())
    return dict(mean=m, se=se, se_iid=se_iid, se_boot=se_b, z=(m / se if se > 0 else float("nan")), n=n)


def max_drawdown(x):
    cum = np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=float))])
    return float((np.maximum.accumulate(cum) - cum).max())


def decide(c, z95, z80):
    core = c["z"] >= z80 and c["ann_net"] > 0 and c["R1"] and c["R2"]
    full = (c["z"] >= z95 and c["ann_net"] > 0 and c["R1"] and c["R2"] and c["R3"] and c["R4"] and c["R5"])
    return "通過" if full else ("邊緣" if core else "不成立")


VARIANTS_MAIN = {"main": dict(maker=MAKER, slip=SLIP, trim=0.0)}
VARIANTS_HD = {"main": dict(maker=MAKER, slip=SLIP, trim=0.0),
               "trim": dict(maker=MAKER, slip=SLIP, trim=TRIM_TOP),
               "stress": dict(maker=STRESS_MAKER, slip=STRESS_SLIP, trim=0.0)}


def run_series(bars, cells=CELLS, phases=PHASES, order="near", windows=(), key="month", want_pos=False,
               variants=None):
    variants = variants or VARIANTS_MAIN
    key_fn = month_key if key == "month" else week_key
    keys_all = sorted(set(key_fn(bars["t"]).tolist()))
    res = {v: {} for v in variants}
    diag = {}
    deltas = sorted(set(d for d, _ in cells))
    for d in deltas:
        ks = [k for dd, k in cells if dd == d]
        acc = {(v, k): None for v in variants for k in ks}
        steps = amb_b = amb_s = 0
        for ph in phases:
            A = float(bars["o"][0]) * math.exp(-ph * d)
            sk = skeleton(bars, A, d, order=order)
            steps += len(sk["sbar"])
            amb_b += sk["n_amb_bars"]
            amb_s += sk["n_amb_steps"]
            for k in ks:
                for v, cfg in variants.items():
                    ep = walk(sk, k, bars, A, d, maker=cfg["maker"], slip=cfg["slip"], windows=windows,
                              want_pos=want_pos)
                    fund = funding_pnl(ep, bars) if want_pos else None
                    s = period_sums(keys_all, ep, bars, key_fn, trim=cfg["trim"], fund=fund)
                    if acc[(v, k)] is None:
                        acc[(v, k)] = {nm: x / len(phases) for nm, x in s.items()}
                    else:
                        for nm, x in s.items():
                            acc[(v, k)][nm] = acc[(v, k)][nm] + x / len(phases)
        for v in variants:
            for k in ks:
                res[v][cell_name(d, k)] = acc[(v, k)]
        diag["d%.2f%%" % (d * 100)] = dict(steps_per_phase=steps / len(phases),
                                           amb_bars_per_phase=amb_b / len(phases),
                                           amb_step_share=(amb_s / steps if steps else 0.0))
    return dict(keys=keys_all, cells=res, diag=diag)


def summarize(sums, keys, block, per_year, mask=None, seed=SEED):
    G = sums["G"]
    N = net_of(sums)
    if mask is not None:
        G, N = G[mask], N[mask]
    zg = zstat(G, block, seed=seed)
    return dict(z=zg["z"], mean_G=zg["mean"], se=zg["se"], ann_gross=zg["mean"] * per_year,
                ann_net=float(np.mean(N)) * per_year if len(N) else float("nan"),
                mdd_net=max_drawdown(N), n_periods=len(G))


def signflip_bars(bars, rng, block=1):
    o, h, l, c = bars["o"], bars["h"], bars["l"], bars["c"]
    n = len(o)
    g = np.zeros(n)
    g[1:] = np.log(o[1:] / c[:-1])
    ho, lo, co = np.log(h / o), np.log(l / o), np.log(c / o)
    s = np.repeat(rng.choice(np.array([-1.0, 1.0]), size=-(-n // block)), block)[:n]
    g2 = s * g
    ho2 = np.where(s > 0, ho, -lo)
    lo2 = np.where(s > 0, lo, -ho)
    co2 = s * co
    lc = math.log(o[0]) + np.cumsum(g2 + co2)
    lop = lc - co2
    out = dict(bars)
    out.update(o=np.exp(lop), h=np.exp(lop + ho2), l=np.exp(lop + lo2), c=np.exp(lc))
    return out


NULL_VERSION = 3
VARIANTS_NULL = {"main": dict(maker=MAKER, slip=SLIP, trim=0.0),
                 "trim": dict(maker=MAKER, slip=SLIP, trim=TRIM_TOP)}
CENTER_KEYS = ("mean_G", "h1", "h2", "recent", "trim", "perp_mean_G")


def _null_rep(args):
    rep, phases = args
    bars, windows, perp = _NULL_CTX["bars"], _NULL_CTX["windows"], _NULL_CTX.get("perp")
    rng = np.random.default_rng(SEED + 1000 + rep)
    nb = signflip_bars(bars, rng, block=NULL_BLOCK)
    r = run_series(nb, phases=phases, windows=windows, key="month", variants=VARIANTS_NULL)
    keys = np.asarray(r["keys"])
    out = {}
    for nm, s in r["cells"]["main"].items():
        full = summarize(s, keys, BOOT_BLOCK_M, 12, seed=SEED + rep)
        h1 = summarize(s, keys, BOOT_BLOCK_M, 12, mask=keys < HALF_SPLIT, seed=SEED + rep)
        h2 = summarize(s, keys, BOOT_BLOCK_M, 12, mask=keys >= HALF_SPLIT, seed=SEED + rep)
        rc = summarize(s, keys, BOOT_BLOCK_M, 12, mask=keys >= HD_RECENT, seed=SEED + rep)
        tr = summarize(r["cells"]["trim"][nm], keys, BOOT_BLOCK_M, 12, seed=SEED + rep)
        out[nm] = dict(z=full["z"], mean_G=full["mean_G"], se=full["se"], ann_net=full["ann_net"],
                       h1=h1["mean_G"], h2=h2["mean_G"], recent=rc["mean_G"], se_recent=rc["se"],
                       trim=tr["mean_G"])
    if perp is not None:
        pb = signflip_bars(perp, np.random.default_rng(SEED + 5000 + rep), block=NULL_BLOCK)
        pr = run_series(pb, phases=phases, key="week", windows=_NULL_CTX.get("perp_windows", ()))
        wk = np.asarray(pr["keys"])
        for nm, s in pr["cells"]["main"].items():
            pz = summarize(s, wk, BOOT_BLOCK_W, 52.18, seed=SEED + rep)
            out[nm]["perp_mean_G"] = pz["mean_G"]
            out[nm]["perp_se"] = pz["se"]
    return rep, out


_NULL_CTX = {}


def _low_priority():
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000040)
    except Exception:
        pass


def _null_init(bars, windows, perp=None, perp_windows=()):
    _low_priority()
    _NULL_CTX["bars"] = bars
    _NULL_CTX["windows"] = windows
    _NULL_CTX["perp"] = perp
    _NULL_CTX["perp_windows"] = perp_windows


def run_null(n_reps, workers, phases=PHASES):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _low_priority()
    bars = load_hd_wti()
    wins_ms, _ = roll_windows_wti(bars)
    windows = windows_to_bars(bars["t"], wins_ms)
    perp = load_perp("CLUSDT")
    perp_windows = perp_reset_windows(perp["t"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = {}
    if NULL_FILE.exists():
        try:
            old = json.loads(NULL_FILE.read_text(encoding="utf-8"))
            if old.get("phases") == list(phases) and old.get("version") == NULL_VERSION:
                done = {int(k): v for k, v in old.get("reps", {}).items()}
        except Exception:
            done = {}
    todo = [r for r in range(n_reps) if r not in done]
    t0 = time.time()
    print("null:%d 次(已有 %d、待跑 %d)、相位 %s、workers %d" % (n_reps, len(done), len(todo), phases, workers), flush=True)
    if workers > 1 and todo:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, initializer=_null_init, initargs=(bars, windows, perp, perp_windows)) as pool:
            for k, (rep, out) in enumerate(pool.imap_unordered(_null_rep, [(r, phases) for r in todo])):
                done[rep] = out
                if (k + 1) % 10 == 0 or k + 1 == len(todo):
                    _save_null(done, phases)
                    print("  %d/%d(%.0f 秒)" % (k + 1, len(todo), time.time() - t0), flush=True)
    else:
        _null_init(bars, windows, perp, perp_windows)
        for k, r in enumerate(todo):
            rep, out = _null_rep((r, phases))
            done[rep] = out
            if (k + 1) % 5 == 0 or k + 1 == len(todo):
                _save_null(done, phases)
                print("  %d/%d(%.0f 秒)" % (k + 1, len(todo), time.time() - t0), flush=True)
    _save_null(done, phases)
    th = null_thresholds(done)
    print("null 門檻(置中後):家族 %s;z80 %.3f、z95 %.3f(模擬 %.3f、Bonferroni 下限 %.3f);n=%d;"
          "誤報率:邊緣 %.3f、通過上界 %.3f" % (th["family"], th["z80"], th["z95"], th["z95_sim"], th["z_bonf"], th["n"],
                                           th["fpr_marginal"], th["fpr_pass_upper"]))
    return 0


def _save_null(done, phases):
    obj = dict(version=NULL_VERSION, phases=list(phases), seed=SEED, reps={str(k): v for k, v in sorted(done.items())},
               thresholds=null_thresholds(done), saved_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    tmp = NULL_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_jdef), encoding="utf-8")
    os.replace(tmp, NULL_FILE)


SCALE_KEYS = ("mean_G", "recent", "perp_mean_G")


def null_centers(done):
    reps = list(done.values())
    cells = list(reps[0].keys())
    mu = {}
    for nm in cells:
        mu[nm] = {}
        for k in CENTER_KEYS:
            xs = [v[nm][k] for v in reps if k in v[nm] and v[nm][k] is not None and np.isfinite(v[nm][k])]
            mu[nm][k] = float(np.mean(xs)) if xs else 0.0
            if k in SCALE_KEYS:
                mu[nm]["sd_" + k] = float(np.std(xs, ddof=1)) if len(xs) > 2 else float("nan")
    return mu


def _std(v, mu, key):
    sd = mu.get("sd_" + key)
    if v is None or sd is None or not np.isfinite(sd) or sd <= 0 or not np.isfinite(v):
        return float("nan")
    return (v - mu[key]) / sd


def centered(x, mu):
    zc = _std(x["mean_G"], mu, "mean_G")
    zc_se = (x["mean_G"] - mu["mean_G"]) / x["se"] if x.get("se", 0) and x["se"] > 0 else float("nan")
    r1 = bool(x["h1"] - mu["h1"] > 0 and x["h2"] - mu["h2"] > 0)
    zr = _std(x.get("recent"), mu, "recent")
    zp = _std(x.get("perp_mean_G"), mu, "perp_mean_G")
    r3 = bool(x["trim"] - mu["trim"] > 0)
    return dict(zc=zc, zc_se=zc_se, R1=r1, z_recent_c=zr, z_perp_c=zp, R2=bool(zr > -1 and zp > -1), R3=r3)


def null_thresholds(done):
    from statistics import NormalDist
    if not done:
        return dict(n=0, z80=float("nan"), z95_sim=float("nan"), z95=Z_BONF, z_bonf=Z_BONF, family=[], mu={},
                    fpr_marginal=float("nan"), fpr_pass_upper=float("nan"), per_cell={})
    mu = null_centers(done)
    reps = list(done.values())
    cells = list(reps[0].keys())
    share = {nm: float(np.mean([v[nm]["ann_net"] > 0 for v in reps])) for nm in cells}
    family = [nm for nm in cells if share[nm] >= FAMILY_MIN_NET_SHARE] or list(cells)
    fi = [cells.index(nm) for nm in family]
    zc = np.array([[centered(v[nm], mu[nm])["zc"] for nm in cells] for v in reps])
    mz = np.nanmax(zc[:, fi], axis=1)
    z80 = float(np.quantile(mz, 0.80))
    z95s = float(np.quantile(mz, 0.95))
    z_bonf = float(NormalDist().inv_cdf(1 - 0.05 / len(family)))
    z95 = max(z_bonf, z95s)
    fm = fp = 0
    for v in reps:
        hm = hp = False
        for nm in family:
            c = centered(v[nm], mu[nm])
            core = v[nm]["ann_net"] > 0 and c["R1"] and c["R2"]
            hm = hm or (c["zc"] >= z80 and core)
            hp = hp or (c["zc"] >= z95 and core and c["R3"])
        fm += hm
        fp += hp
    zr = np.array([[v[nm]["z"] for nm in cells] for v in reps])
    zse = np.array([[centered(v[nm], mu[nm])["zc_se"] for nm in cells] for v in reps])
    per_cell = {nm: dict(z_raw_mean=float(np.nanmean(zr[:, i])), z_raw_sd=float(np.nanstd(zr[:, i])),
                         zc_mean=float(np.nanmean(zc[:, i])), zc_sd=float(np.nanstd(zc[:, i])),
                         zc_se_sd=float(np.nanstd(zse[:, i])), drag_per_year=12 * mu[nm]["mean_G"],
                         sd_ann=12 * mu[nm]["sd_mean_G"], share_net_pos=share[nm],
                         max_ann_net=float(max(v[nm]["ann_net"] for v in reps)))
                for i, nm in enumerate(cells)}
    return dict(n=len(mz), z80=z80, z95_sim=z95s, z95=z95, z_bonf=z_bonf, family=family, mu=mu,
                fpr_marginal=fm / len(reps), fpr_pass_upper=fp / len(reps), per_cell=per_cell)


def run_main():
    if not NULL_FILE.exists():
        print("[錯誤] 沒有 null_maxz.json:判定門檻要先由 --null 量出(方法審查階段)")
        return 1
    nf = json.loads(NULL_FILE.read_text(encoding="utf-8"))
    if nf.get("version") != NULL_VERSION or nf.get("phases") != list(PHASES) or len(nf.get("reps", {})) < 300:
        print("[錯誤] null_maxz.json 版本 / 相位 / 次數不符登記(需 version %d、四相位、≥ 300 次)" % NULL_VERSION)
        return 1
    th = null_thresholds({int(k): v for k, v in nf["reps"].items()})
    z80, z95, mu = th["z80"], th["z95"], th["mu"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hd = load_hd_wti()
    wins_ms, _ = roll_windows_wti(hd)
    W = windows_to_bars(hd["t"], wins_ms)
    print("HistData WTI %d 根;換約窗口 %d 個;載入 %.0f 秒" % (len(hd["t"]), len(W), time.time() - t0), flush=True)
    hdr = run_series(hd, windows=W, variants=VARIANTS_HD)
    print("主檢定 + 修剪 + 成本加壓完成 %.0f 秒" % (time.time() - t0), flush=True)
    ordB = run_series(hd, windows=W, order="fewest")
    print("盤中順序 B 完成 %.0f 秒" % (time.time() - t0), flush=True)
    keys = np.asarray(hdr["keys"])
    perps = {}
    for sym in PERPS:
        pb = load_perp(sym)
        perps[sym] = (pb, run_series(pb, key="week", want_pos=True, windows=perp_reset_windows(pb["t"])))
    print("永續完成 %.0f 秒" % (time.time() - t0), flush=True)
    rows = []
    for (d, k) in CELLS:
        nm = cell_name(d, k)
        s = hdr["cells"]["main"][nm]
        full = summarize(s, keys, BOOT_BLOCK_M, 12)
        h1 = summarize(s, keys, BOOT_BLOCK_M, 12, mask=keys < HALF_SPLIT)
        h2 = summarize(s, keys, BOOT_BLOCK_M, 12, mask=keys >= HALF_SPLIT)
        rc = summarize(s, keys, BOOT_BLOCK_M, 12, mask=keys >= HD_RECENT)
        tr = summarize(hdr["cells"]["trim"][nm], keys, BOOT_BLOCK_M, 12)
        ob = summarize(ordB["cells"]["main"][nm], keys, BOOT_BLOCK_M, 12)
        st = summarize(hdr["cells"]["stress"][nm], keys, BOOT_BLOCK_M, 12)
        pv = {}
        for sym in PERPS:
            pb, pr = perps[sym]
            wk = np.asarray(pr["keys"])
            ps = pr["cells"]["main"][nm]
            pz = summarize(ps, wk, BOOT_BLOCK_W, 52.18)
            pv[sym] = dict(z=pz["z"], mean_G=pz["mean_G"], se=pz["se"], ann_gross=pz["ann_gross"],
                           ann_net=pz["ann_net"], ann_fund=float(np.mean(ps["fund"])) * 52.18,
                           ep_per_week=float(np.mean(ps["n_ep"])), mdd_net=pz["mdd_net"])
        m = mu[nm]
        x = dict(mean_G=full["mean_G"], se=full["se"], h1=h1["mean_G"], h2=h2["mean_G"], recent=rc["mean_G"],
                 se_recent=rc["se"], trim=tr["mean_G"], perp_mean_G=pv["CLUSDT"]["mean_G"], perp_se=pv["CLUSDT"]["se"])
        cz = centered(x, m)
        pv["CLUSDT"]["z_c"] = cz["z_perp_c"]
        c = dict(cell=nm, delta=d, K=k, z=cz["zc"], z_c_se=cz["zc_se"], z_raw=full["z"], null_drag=12 * m["mean_G"],
                 null_sd_ann=12 * m["sd_mean_G"],
                 ann_gross=full["ann_gross"], ann_gross_adj=12 * (full["mean_G"] - m["mean_G"]), ann_net=full["ann_net"],
                 mdd_net=full["mdd_net"], worst_month_net=float(np.min(net_of(s))),
                 ep_per_month=float(np.mean(s["n_ep"])), fills_per_month=float(np.mean(s["n_fill"])),
                 cost_per_year=float(np.mean(s["adv"] + s["fee"] + s["stop"])) * 12,
                 half1_G_adj=12 * (h1["mean_G"] - m["h1"]), half2_G_adj=12 * (h2["mean_G"] - m["h2"]),
                 recent_z_c=cz["z_recent_c"], recent_ann_net=rc["ann_net"],
                 trim_G_adj=12 * (tr["mean_G"] - m["trim"]), orderB_net=ob["ann_net"], stress_net=st["ann_net"],
                 perps=pv)
        c["R1"] = cz["R1"]
        c["R2"] = cz["R2"]
        c["R3"] = cz["R3"]
        c["R4"] = bool(ob["ann_net"] > 0)
        c["R5"] = bool(st["ann_net"] > 0)
        if nm in th["family"]:
            c["role"] = "判定"
            c["verdict"] = decide(c, z95, z80)
        else:
            c["role"] = "診斷"
            c["verdict"] = "意外(需新登記)" if (c["z"] >= Z_BONF and c["ann_net"] > 0) else "診斷"
        rows.append(c)
    diag = dict(hd=hdr["diag"], hd_orderB=ordB["diag"],
                perps={sym: perps[sym][1]["diag"] for sym in PERPS})
    fam_rows = [r for r in rows if r["role"] == "判定"]
    best = "通過" if any(r["verdict"] == "通過" for r in fam_rows) else (
        "邊緣" if any(r["verdict"] == "邊緣" for r in fam_rows) else "不成立")
    surprises = [r["cell"] for r in rows if r["verdict"].startswith("意外")]
    res = dict(generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               prereg=PREREG.name, prereg_sha256=sha256_file(PREREG),
               thresholds=dict(z80=z80, z95=z95, z_bonf=th["z_bonf"], family=th["family"], n_null=th["n"],
                               fpr_marginal=th.get("fpr_marginal"), fpr_pass_upper=th.get("fpr_pass_upper")),
               surprises=surprises,
               hd=dict(bars=int(len(hd["t"])), first=_iso(hd["t"][0]), last=_iso(hd["t"][-1]), roll_windows=len(W),
                       months=int(len(keys))),
               cells=rows, overall=best, diag=diag, seconds=round(time.time() - t0))
    (OUT_DIR / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_jdef), encoding="utf-8")
    (OUT_DIR / "report.md").write_text(render_report(res), encoding="utf-8")
    print(render_report(res))
    return 0


def _iso(ms):
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def _jdef(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def _pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else ("%+.*f%%" % (nd, x * 100))


def render_report(res):
    L = []
    L.append("# G6 原油網格:結果(%s)" % res["generated_utc"])
    L.append("")
    th = res["thresholds"]
    L.append("預先登記:`docs/%s`(sha256 `%s`)。判定家族(登記 §11 M3,由無優勢世界決定):%s。"
             "門檻(無優勢世界 %d 次、60 根區塊翻轉):邊緣 z_c ≥ %.2f、通過 z_c ≥ %.2f(Bonferroni 下限 %.2f);"
             "家族在無優勢世界的誤報率:邊緣 %s、通過 ≤ %s(不含 R4/R5)。其餘格子是診斷(δ ≤ 0.5%% 的 z_c 主要反映分鐘級微結構)。" %
             (res["prereg"], (res["prereg_sha256"] or "")[:12], "、".join(th["family"]), th["n_null"], th["z80"],
              th["z95"], th["z_bonf"], _pct(th.get("fpr_marginal"), 1), _pct(th.get("fpr_pass_upper"), 1)))
    if res.get("surprises"):
        L.append("")
        L.append("**意外**(診斷格子 z_c ≥ 2.64 且年化淨 > 0,需要新的預先登記才能採信):%s" % "、".join(res["surprises"]))
    L.append("")
    L.append("主資料:HistData WTI 1 分鐘 %s → %s(%d 根、%d 個月、換約窗口 %d 個)。λ = 1(滿倉名目 = 資本)。" %
             (res["hd"]["first"], res["hd"]["last"], res["hd"]["bars"], res["hd"]["months"], res["hd"]["roll_windows"]))
    L.append("z_c = (毛 G 月平均 − 無優勢世界平均) / 無優勢世界各次的標準差(整根隨機翻轉的隨機化檢定);"
             "「無優勢拖累」= 無優勢世界的年化毛 G(分鐘內延續等造成的逆選擇);「無優勢 1σ」= 無優勢世界年化毛 G 的標準差。"
             "年化淨是原始回測數字(已含拖累,保守)。z_c(SE) 是用資料自己標準誤的舊版置中 z,只供參考。")
    L.append("")
    L.append("**整體判定:%s**" % res["overall"])
    L.append("")
    L.append("| 格子 | 角色 | z_c | z_c(SE) | z 原始 | 無優勢拖累 | 無優勢 1σ | 年化毛 | 置中毛 | 年化淨 | 年化成本 | 淨回撤 | 最差月(淨) | 每月輪數 | 前半(置中) | 後半(置中) | 2022+ z_c | CLUSDT z_c | 修剪(置中) | 順序B淨 | 加壓淨 | 判定 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in res["cells"]:
        L.append("| %s | %s | %.2f | %.2f | %.2f | %s | %s | %s | %s | %s | %s | %s | %s | %.1f | %s | %s | %.2f | %.2f | %s | %s | %s | %s |" % (
            r["cell"], r["role"], r["z"], r["z_c_se"], r["z_raw"], _pct(r["null_drag"]), _pct(r["null_sd_ann"]),
            _pct(r["ann_gross"]), _pct(r["ann_gross_adj"]),
            _pct(r["ann_net"]), _pct(r["cost_per_year"]), _pct(r["mdd_net"]), _pct(r["worst_month_net"]),
            r["ep_per_month"],
            _pct(r["half1_G_adj"]), _pct(r["half2_G_adj"]), r["recent_z_c"], r["perps"]["CLUSDT"]["z_c"],
            _pct(r["trim_G_adj"]), _pct(r["orderB_net"]), _pct(r["stress_net"]), r["verdict"]))
    L.append("")
    L.append("淨回撤與累積數字都是 λ = 1 的簡單加總;超過 100% 代表帳戶在實際操作中已經歸零(爆倉),不是可以撐過去的回撤。")
    L.append("")
    L.append("## 幣安永續(2026-04 → 2026-10,週資料,含實際資金費;照 CL 日曆每月重設;只做比對)")
    L.append("")
    L.append("| 格子 | CLUSDT z 原始 | z_c | 年化毛 | 年化淨 | 其中資金費 | 每週輪數 | BZUSDT z 原始 | BZ 年化毛 | BZ 年化淨 | BZ 資金費 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in res["cells"]:
        a, b = r["perps"]["CLUSDT"], r["perps"]["BZUSDT"]
        L.append("| %s | %.2f | %.2f | %s | %s | %s | %.1f | %.2f | %s | %s | %s |" % (
            r["cell"], a["z"], a["z_c"], _pct(a["ann_gross"]), _pct(a["ann_net"]), _pct(a["ann_fund"]),
            a["ep_per_week"], b["z"], _pct(b["ann_gross"]), _pct(b["ann_net"]), _pct(b["ann_fund"])))
    L.append("")
    L += render_power_table()
    L.append("## 註記(登記 §11-5)")
    L.append("")
    L.append("- L2:2010-11 的退回窗口可能漏一筆 0.65% 換約跳空;2014-07 ~ 2015-05 有 5 個窗口價差大但窗內沒有跳空。"
             "殘留的換約位移對網格不利,方向保守(AR-45);AR-46 查窗口外殘差中位數 0.056%,沒有漏網的換約跳空。")
    L.append("- L3:2010–2011 每日重開約偏 2 小時;2011–2018 美歐夏令錯開的那幾週,換算後晚 1 小時(AR-46 I-2);"
             "2017、2023 缺口較多。K 線順序不變、null 同步存在,不影響 z_c。")
    L.append("- 事後診斷(不是登記的閘):逐年見 `fpr_audit/g6_posthoc/by_year.md`;2020 除外與變異比佐證見 "
             "`docs/AR-46_結果驗收_G6原油網格_2026-10-12.md`。")
    L.append("")
    return "\n".join(L)


def render_power_table():
    base = HERE / "fpr_audit" / "g6"
    L = ["## 檢定力(AR-45;方向選擇世界:真實振幅 + 植入方向動態;半衰期 240 根約 4 小時、1,380 根約 1 天、"
         "6,900 根約 5 天、13,800 根約 2 週)", ""]
    try:
        ss = json.loads((base / "ss_analyze.json").read_text(encoding="utf-8"))
        fam = json.loads((base / "x_extra.json").read_text(encoding="utf-8")).get("ss_by_family", {})
    except Exception:
        return L + ["(找不到 `fpr_audit/g6/ss_analyze.json` / `x_extra.json`)", ""]
    L.append("| 世界 | 次數 | VR(1天) | VR(5天) | 12 格家族 通過/邊緣/不成立 | 判定家族(δ2% K8/K16)通過/邊緣/不成立 |")
    L.append("|---|---|---|---|---|---|")
    for k, v in ss.items():
        if k == "ssnull":
            continue
        vr = v.get("vr_mean", {})
        a = v.get("verdicts", {})
        f = fam.get(k, {}).get("live", {})
        L.append("| %s | %d | %.3f | %.3f | %d / %d / %d | %s |" % (
            k, v.get("n", 0), vr.get("1380", float("nan")), vr.get("6900", float("nan")),
            a.get("通過", 0), a.get("邊緣", 0), a.get("不成立", 0),
            ("%d / %d / %d" % (f.get("通過", 0), f.get("邊緣", 0), f.get("不成立", 0))) if f else "—"))
    L.append("")
    L.append("讀法:只有很強的均值回歸(5 天變異比約 0.6~0.9、半衰期 ≤ 數天)才抓得到;真實原油的變異比通常在 0.9~1.1,"
             "這個量級幾乎沒有檢定力。所以「不成立」的意思是「沒有看到足以付掉成本的均值回歸」,不是「原油沒有均值回歸」。"
             "動能世界(mom_*)全部不成立、粗格子 z_c 明顯為負。")
    L.append("")
    return L


def run_qa():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hd = load_hd_wti()
    wins_ms, tab = roll_windows_wti(hd)
    W = windows_to_bars(hd["t"], wins_ms)
    tab.to_csv(OUT_DIR / "roll_windows_wti.csv", index=False, encoding="utf-8")
    t = hd["t"]
    dt = np.diff(t) / 60_000
    in_win = sum(be - bs for bs, be in W)
    q = dict(hd=dict(bars=int(len(t)), first=_iso(t[0]), last=_iso(t[-1]), fixed_hl=int(hd["fixed"]),
                     gaps_gt5min=int((dt > 5).sum()), gaps_ge60min=int((dt >= 60).sum()),
                     min_low=float(hd["l"].min()), max_high=float(hd["h"].max()),
                     roll_windows=len(W), roll_status=tab.status.value_counts().to_dict() if len(tab) else {},
                     bars_in_roll_windows=int(in_win), share_in_roll_windows=round(in_win / len(t), 4)),
             perps={})
    for sym in PERPS:
        try:
            pb = load_perp(sym)
            dtp = np.diff(pb["t"]) / 60_000
            q["perps"][sym] = dict(bars=int(len(pb["t"])), first=_iso(pb["t"][0]), last=_iso(pb["t"][-1]),
                                   gaps_gt1min=int((dtp > 1).sum()), funding_events=int(len(pb["fund_t"])),
                                   funding_ann_mean=float(np.mean(pb["fund_rate"]) * 6 * 365) if len(pb["fund_rate"]) else None,
                                   fixed_hl=int(pb["fixed"]))
        except Exception as e:
            q["perps"][sym] = dict(error="%s: %s" % (type(e).__name__, e))
    files = {}
    for p in sorted(RAW_HD.glob("WTIUSD_20*.zip")):
        files[p.name] = sha256_file(p)
    for p in sorted(GRID_DIR.glob("*.csv")):
        files[p.name] = sha256_file(p)
    q["files_sha256"] = files
    q["eia_sha256"] = sha256_file(EIA_FILE)
    (OUT_DIR / "qa.json").write_text(json.dumps(q, ensure_ascii=False, indent=1, default=_jdef), encoding="utf-8")
    print(json.dumps({k: v for k, v in q.items() if k != "files_sha256"}, ensure_ascii=False, indent=1, default=_jdef))
    return 0


def run_fetch():
    import requests
    base = "https://data.binance.vision/data/futures/um"
    S = requests.Session()
    S.headers.update({"User-Agent": "Mozilla/5.0"})
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)

    def get_zip_csv(url):
        r = S.get(url, timeout=120)
        if r.status_code != 200:
            return None
        ck = S.get(url + ".CHECKSUM", timeout=60)
        if ck.status_code == 200 and ck.text.split()[0].strip().lower() != hashlib.sha256(r.content).hexdigest():
            raise RuntimeError("checksum 不符 %s" % url)
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        return zf.read([n for n in zf.namelist() if n.endswith(".csv")][0]).decode("utf-8")

    def read_kl(text):
        first = text.split("\n", 1)[0]
        hdr = not first[:1].isdigit()
        df = pd.read_csv(io.StringIO(text), header=0 if hdr else None)
        if not hdr:
            df.columns = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count",
                          "taker_buy_volume", "taker_buy_quote_volume", "ignore"][:df.shape[1]]
        return df[["open_time", "open", "high", "low", "close", "volume", "quote_volume"]]

    months = pd.period_range("2026-03", (now - pd.Timedelta(days=now.day)).strftime("%Y-%m"), freq="M")
    cur = pd.Timestamp(now.year, now.month, 1)
    days = pd.date_range(cur, (now - pd.Timedelta(days=1)).normalize().tz_localize(None), freq="D")
    for sym in PERPS:
        frames = []
        for p in months:
            tx = get_zip_csv("%s/monthly/klines/%s/1m/%s-1m-%s.zip" % (base, sym, sym, p.strftime("%Y-%m")))
            if tx:
                frames.append(read_kl(tx))
            time.sleep(0.3)
        for d in days:
            tx = get_zip_csv("%s/daily/klines/%s/1m/%s-1m-%s.zip" % (base, sym, sym, d.strftime("%Y-%m-%d")))
            if tx:
                frames.append(read_kl(tx))
            time.sleep(0.3)
        kl = pd.concat(frames, ignore_index=True).drop_duplicates("open_time").sort_values("open_time")
        kl.to_csv(GRID_DIR / ("%s_1m.csv" % sym), index=False)
        fr = []
        for p in months:
            tx = get_zip_csv("%s/monthly/fundingRate/%s/%s-fundingRate-%s.zip" % (base, sym, sym, p.strftime("%Y-%m")))
            if tx:
                fr.append(pd.read_csv(io.StringIO(tx)))
            time.sleep(0.3)
        (pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()).to_csv(
            GRID_DIR / ("%s_funding_monthly.csv" % sym), index=False)
        r = S.get("https://fapi.binance.com/fapi/v1/fundingRate",
                  params={"symbol": sym, "startTime": int(cur.tz_localize("UTC").value // 10**6), "limit": 1000},
                  timeout=30)
        (pd.DataFrame(r.json()) if r.status_code == 200 else pd.DataFrame()).to_csv(
            GRID_DIR / ("%s_funding_oct.csv" % sym), index=False)
        print("%s:%d 根 1 分鐘、資金費月檔 %d 個" % (sym, len(kl), len(fr)), flush=True)
    return 0


def selftest():
    res = []

    def check(name, ok, detail=None):
        res.append(bool(ok))
        tail = "" if detail is None or (isinstance(detail, str) and not detail) else "  " + str(detail)
        print("  [%s] %s%s" % ("OK" if ok else "FAIL", name, tail))

    def mk(t, o, h, l, c):
        b, _ = sanitize_bars(np.asarray(t), np.asarray(o, float), np.asarray(h, float), np.asarray(l, float),
                             np.asarray(c, float))
        return b

    A, d = 100.0, 0.01
    o_up, o_dn, h_up, l_dn, c_up, c_dn = level_arrays(np.array([100.0]), np.array([101.03]), np.array([98.9]),
                                                      np.array([100.0]), A, d, eps=0.0002)
    check("格線觸發索引(上 1 / 下 -1)", int(h_up[0]) == 1 and int(l_dn[0]) == -1, (int(h_up[0]), int(l_dn[0])))
    _, _, h2, _, _, _ = level_arrays(np.array([100.0]), np.array([101.02]), np.array([100.0]), np.array([100.0]), A, d)
    check("未穿過 ε 不觸發(101.02 < 101.025)", int(h2[0]) == 0, int(h2[0]))

    t = np.arange(8) * 60_000
    L = lambda n: 100.0 * math.exp(n * 0.01)
    o = [100, 100, L(1) + 0.01, L(2) + 0.01, L(1) - 0.01, L(0) - 0.01, L(-1) - 0.01, L(0) + 0.01]
    c = o[1:] + [o[-1]]
    h = [max(a, b) for a, b in zip(o, c)]
    lo = [min(a, b) for a, b in zip(o, c)]
    bars = mk(t, o, h, lo, c)
    sk = skeleton(bars, 100.0, 0.01, eps=0.0)
    seq = list(zip(sk["sdir"], sk["slev"]))
    want = [(1, 1), (1, 2), (-1, 1), (-1, 0), (-1, -1), (1, 0)]
    check("骨架:鋸齒路徑的穿越序列", seq == want, seq)

    ep = walk(sk, 4, bars, 100.0, 0.01, eps=0.0, maker=0.0, taker=0.0, slip=0.0)
    u = 1.0 / (3 * 100.0)
    cash = 0.0
    pos = 0.0
    for dd, lv in want:
        px = L(lv)
        cash += dd * u * px
        pos -= dd * u
    cash += pos * bars["c"][-1]
    check("單輪毛損益 = 手算(含資料結束按收盤平倉)", abs(ep["G"].sum() - cash) < 1e-12, (ep["G"].sum(), cash))

    t = np.array([0, 60_000, 60_000 + 3_600_000])
    o = [100.0, 100.0, L(3) + 0.2]
    c = [100.0, 100.0, L(3) + 0.2]
    bars = mk(t, o, o, o, c)
    sk = skeleton(bars, 100.0, 0.01, eps=0.0002)
    check("跳空:一次跨 3 格、全部標跳空", sk["slev"] == [1, 2, 3] and all(sk["sgap"]), (sk["slev"], sk["sgap"]))
    ep = walk(sk, 8, bars, 100.0, 0.01, maker=0.0)
    u = 1.0 / (7 * 100.0)
    want_cash = 3 * u * o[2] - 3 * u * c[-1]
    check("跳空成交價 = 開盤價、無逆選擇加回", abs(ep["G"].sum() - want_cash) < 1e-12 and ep["adv"].sum() == 0.0,
          (ep["G"].sum(), want_cash))

    t = np.arange(5) * 60_000
    o = [100.0, 100.0, L(1) + 0.05, L(2) + 0.05, L(3) + 0.05]
    c = o[1:] + [o[-1]]
    bars = mk(t, o, [max(a, b) for a, b in zip(o, c)], [min(a, b) for a, b in zip(o, c)], c)
    sk = skeleton(bars, 100.0, 0.01, eps=0.0)
    ep = walk(sk, 2, bars, 100.0, 0.01, eps=0.0, maker=0.0, taker=0.0, slip=0.0)
    u1 = 1.0 / (1 * 100.0)
    first = u1 * L(1) - u1 * L(2)
    check("停損:第一輪損益 = 賣 L1、L2 買回", abs(ep["G"][0] - first) < 1e-12 and ep["kind"][0] == 0, ep["G"][:2])
    check("停損後新一輪以第 2 格為中心、第 3 格賣出", len(ep["G"]) == 2 and ep["nfill"][1] == 1, ep["nfill"])

    t = np.array([0, 60_000, 60_000 + 3_600_000])
    o = [100.0, 100.0, L(4) + 0.05]
    bars = mk(t, o, o, o, o)
    sk = skeleton(bars, 100.0, 0.01, eps=0.0)
    ep = walk(sk, 2, bars, 100.0, 0.01, eps=0.0, maker=0.0, taker=0.0, slip=0.0)
    u1 = 1.0 / (1 * 100.0)
    check("跳空停損:開盤價平倉、新中心不追成交", len(ep["G"]) == 2 and abs(ep["G"][0] - (u1 * o[2] - u1 * o[2])) < 1e-12
          and ep["nfill"][1] == 0, (ep["G"], ep["nfill"]))

    t = np.arange(10) * 60_000
    o = [100.0, 100.0, L(1) + 0.05, L(1) + 0.05, L(3) + 0.05, L(3) + 0.05, L(3) + 0.05, L(2) - 0.05, L(2) - 0.05, L(2) - 0.05]
    c = o[1:] + [o[-1]]
    bars = mk(t, o, [max(a, b) for a, b in zip(o, c)], [min(a, b) for a, b in zip(o, c)], c)
    sk = skeleton(bars, 100.0, 0.01, eps=0.0)
    ep = walk(sk, 8, bars, 100.0, 0.01, eps=0.0, maker=0.0, taker=0.0, slip=0.0, windows=[(3, 6)])
    check("換約窗口:第一輪 kind = 1、在第 2 根結束", ep["kind"][0] == 1 and ep["end_bar"][0] == 2, (ep["kind"], ep["end_bar"]))
    check("換約窗口內的穿越不成交、之後重開", ep["nfill"][0] == 1 and ep["nfill"][1] == 1 and len(ep["G"]) == 2, ep["nfill"])

    bars = dict(t=np.arange(4) * 60_000, c=np.array([100.0] * 4), fund_t=np.array([180_000]),
                fund_rate=np.array([-0.001]), fund_mark=np.array([np.nan]))
    ep = dict(pos_bar=np.array([0, 2]), pos=np.array([0.5, 1.0]))
    ft, fp = funding_pnl(ep, bars)
    check("資金費:多 1 單位、費率 −0.1%、價 100 → +0.1", abs(fp[0] - 0.1) < 1e-12, fp)

    t = np.arange(3) * 60_000
    o = [100.0, 100.0, 100.0]
    h = [100.0, 100.0, L(2) + 0.05]
    lo = [100.0, 100.0, L(-1) - 0.05]
    c = [100.0, 100.0, L(1) + 0.01]
    bars = mk(t, o, h, lo, c)
    a = skeleton(bars, 100.0, 0.01, eps=0.0, order="near")
    b = skeleton(bars, 100.0, 0.01, eps=0.0, order="fewest")
    check("盤中順序:near 先到較近的低點", len(a["sbar"]) == 4 and a["sdir"][0] == -1, (a["sdir"], a["slev"]))
    check("盤中順序:fewest 取穿越較少者、計入模糊根", len(b["sbar"]) == 4 and b["n_amb_bars"] == 1, b["n_amb_bars"])

    rng = np.random.default_rng(7)
    n, sub = 200_000, 20
    vol = 0.0004 * np.where(rng.random(n) < 0.3, 2.0, 1.0)
    inc = rng.standard_normal((n, sub)) * (vol * 80.0 / math.sqrt(sub))[:, None]
    jump = np.where(rng.random(n) < 0.002, rng.standard_normal(n) * 0.004 * 80.0, 0.0)
    path = 80.0 + np.cumsum((inc + np.pad(jump[:, None], ((0, 0), (0, sub - 1)))).reshape(-1)).reshape(n, sub)
    tt = np.cumsum(np.where(jump != 0, 3_600_000, 60_000)).astype(np.int64)
    oo = np.concatenate([[80.0], path[:-1, -1]]) + jump
    pa = path[:, -1]
    bars = mk(tt, oo, np.maximum(path.max(axis=1), oo), np.minimum(path.min(axis=1), oo), pa)
    zs = []
    for dd in (0.0025, 0.005):
        sk = skeleton(bars, float(oo[0]), dd)
        for k in (4, 8):
            ep = walk(sk, k, bars, float(oo[0]), dd)
            x = ep["G"]
            zs.append(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))
    check("鞅世界:4 格的毛 G 平均都在 ±3 個標準誤內", all(abs(z) < 3 for z in zs), np.round(zs, 2))

    n = 400_000
    x = np.zeros(n)
    e = rng.standard_normal(n) * 0.0008
    for i in range(1, n):
        x[i] = 0.995 * x[i - 1] + e[i]
    lvl = 80.0 * np.exp(x + np.cumsum(rng.standard_normal(n) * 0.0002))
    oo = np.concatenate([[lvl[0]], lvl[:-1]])
    tt = np.arange(n, dtype=np.int64) * 60_000
    bars = mk(tt, oo, np.maximum(oo, lvl), np.minimum(oo, lvl), lvl)
    sk = skeleton(bars, float(oo[0]), 0.005)
    ep = walk(sk, 4, bars, float(oo[0]), 0.005)
    zmr = ep["G"].mean() / (ep["G"].std(ddof=1) / math.sqrt(len(ep["G"])))
    check("均值回歸世界:毛 G 的 z > 5", zmr > 5, round(float(zmr), 2))

    t = np.arange(6) * 60_000 + 1_775_001_600_000
    o = [100.0, 100.0, L(1) + 0.05, L(0) - 0.05, L(1) + 0.05, L(1) + 0.05]
    c = o[1:] + [o[-1]]
    bars = mk(t, o, [max(a, b) for a, b in zip(o, c)], [min(a, b) for a, b in zip(o, c)], c)
    r = run_series(bars, cells=[(0.01, 4)], phases=(0.0, 0.5), key="month")
    s = r["cells"]["main"][cell_name(0.01, 4)]
    check("期間加總:一個月、相位平均後輪數 ≤ 2", len(r["keys"]) == 1 and s["n_ep"][0] <= 2, s["n_ep"])

    xs = np.random.default_rng(3).standard_normal(120) + 0.3
    z1 = zstat(xs, 3, seed=11)
    z2 = zstat(xs, 3, seed=11)
    check("bootstrap 可重現", z1["z"] == z2["z"], (z1["z"], z2["z"]))
    check("z 量級合理(平均 0.3、n 120 → z 約 2~5)", 1.5 < z1["z"] < 6, round(z1["z"], 2))

    base = dict(z=3.0, ann_net=0.02, R1=True, R2=True, R3=True, R4=True, R5=True)
    check("判定:全過 → 通過", decide(base, 2.7, 2.0) == "通過")
    check("判定:z 夠邊緣但 R3 不過 → 邊緣", decide(dict(base, R3=False), 2.7, 2.0) == "邊緣")
    check("判定:淨 ≤ 0 → 不成立", decide(dict(base, ann_net=-0.01), 2.7, 2.0) == "不成立")
    check("判定:z 低於邊緣 → 不成立", decide(dict(base, z=1.5), 2.7, 2.0) == "不成立")

    rng = np.random.default_rng(9)
    done = {}
    for rep in range(200):
        v = {}
        for nm, center in (("A", -1.0), ("B", 0.0)):
            m = center + rng.standard_normal()
            v[nm] = dict(z=m, mean_G=m, se=1.0, ann_net=-0.1, h1=m, h2=m, recent=m, se_recent=1.0, trim=m - 0.5,
                         perp_mean_G=0.0, perp_se=1.0)
        done[rep] = v
    th = null_thresholds(done)
    check("置中:偏負的格子平均約 −1、z_c 以它為中心", abs(th["mu"]["A"]["mean_G"] + 1) < 0.25
          and abs(th["per_cell"]["A"]["zc_mean"]) < 1e-9, (th["mu"]["A"]["mean_G"], th["per_cell"]["A"]["zc_mean"]))
    check("門檻:家族空 → 全部格子、z95 ≥ 該家族 Bonferroni 下限、淨 ≤ 0 時邊緣誤報 0",
          th["family"] == ["A", "B"] and th["z95"] >= th["z_bonf"] and abs(th["z_bonf"] - 1.95996) < 1e-3
          and th["fpr_marginal"] == 0.0, (th["family"], th["z80"], th["z95"], th["z_bonf"], th["fpr_marginal"]))
    for v in done.values():
        v["B"]["ann_net"] = 0.1 if v["B"]["mean_G"] > 0 else -0.1
    th2 = null_thresholds(done)
    check("家族(§11 M3):無優勢年化淨 > 0 ≥ 1% 的格子才進家族;單格 Bonferroni 1.645", th2["family"] == ["B"]
          and abs(th2["z_bonf"] - 1.64485) < 1e-3, (th2["family"], th2["z_bonf"]))
    cz = centered(dict(mean_G=0.5, se=0.5, h1=1, h2=1, recent=1, se_recent=1, trim=0, perp_mean_G=None, perp_se=None),
                  dict(mean_G=-0.5, sd_mean_G=0.25, h1=0, h2=0, recent=0, sd_recent=1.0, trim=-1, perp_mean_G=0,
                       sd_perp_mean_G=1.0))
    check("置中:z_c = (0.5 − (−0.5)) / 無優勢標準差 0.25 = 4(不是資料標準誤 0.5 → 2);缺 CLUSDT → R2 不過",
          abs(cz["zc"] - 4) < 1e-12 and abs(cz["zc_se"] - 2) < 1e-12 and not cz["R2"] and cz["R1"] and cz["R3"], cz)
    check("置中:無優勢世界 z_c 標準差 ≈ 1(尺標用它自己的分佈)", abs(th["per_cell"]["A"]["zc_sd"] - 1) < 0.05,
          th["per_cell"]["A"]["zc_sd"])

    t = np.arange(4) * 60_000
    o = [100.0, 100.0, L(1) + 0.02, L(4) + 0.02]
    c = [100.0, L(1) + 0.02, L(1) + 0.02, L(4) + 0.02]
    bars = mk(t, o, [max(a_, b_) for a_, b_ in zip(o, c)], [min(a_, b_) for a_, b_ in zip(o, c)], c)
    sk = skeleton(bars, 100.0, 0.01, eps=0.0)
    ep = walk(sk, 2, bars, 100.0, 0.01, eps=0.0, maker=0.0, taker=0.0, slip=0.0)
    u1 = 1.0 / (1 * 100.0)
    check("L4:開盤段停損以開盤價成交(賣 L1、開盤 L4+ 買回)、新一輪不追成交",
          sk["sopen"][1:] == [True, True, True] and abs(ep["G"][0] - (u1 * L(1) - u1 * o[3])) < 1e-12
          and len(ep["G"]) == 2 and ep["nfill"][1] == 0, (sk["sopen"], ep["G"], ep["nfill"]))

    t = np.arange(12, dtype=np.int64) * 60_000
    p = 50 * np.exp(np.cumsum(np.random.default_rng(4).standard_normal(12) * 0.002))
    oo = np.concatenate([[50.0], p[:-1]])
    bars = mk(t, oo, np.maximum(oo, p), np.minimum(oo, p), p)
    nb = signflip_bars(bars, np.random.default_rng(8), block=4)
    r0 = np.log(bars["c"] / bars["o"])
    r1 = np.log(nb["c"] / nb["o"])
    sg = np.sign(r1 / r0)
    check("區塊翻轉:每 4 根共用一個正負號", all(len(set(sg[i:i + 4].tolist())) == 1 for i in (0, 4, 8)), sg)

    t0 = int(pd.Timestamp("2026-05-01", tz="UTC").value // 10**6)
    t1 = int(pd.Timestamp("2026-07-31", tz="UTC").value // 10**6)
    w = perp_reset_windows_ms(t0, t1)
    ws = [pd.Timestamp(a_, unit="ms", tz="UTC").tz_convert("America/New_York").strftime("%m-%d %H:%M") for a_, _ in w]
    we = [pd.Timestamp(b_, unit="ms", tz="UTC").tz_convert("America/New_York").strftime("%m-%d %H:%M") for _, b_ in w]
    exp_e = [cl_expiry(pd.Timestamp(m)).strftime("%m-%d") + " 14:30" for m in ("2026-06-01", "2026-07-01", "2026-08-01")]
    check("永續重設窗口 = (E 前一營業日 14:30 ET, E 14:30 ET]、落在資料期間", we == [x for x in exp_e if x in we]
          and len(w) >= 2 and all(x.endswith("14:30") for x in ws), (ws, we, exp_e))

    rng = np.random.default_rng(5)
    t = np.arange(50, dtype=np.int64) * 60_000
    p = 50 * np.exp(np.cumsum(rng.standard_normal(50) * 0.001))
    oo = np.concatenate([[50.0], p[:-1]])
    bars = mk(t, oo, np.maximum(oo, p) * 1.0005, np.minimum(oo, p) * 0.9995, p)
    nb = signflip_bars(bars, np.random.default_rng(1))
    check("隨機正負號:每根 ln(h/l) 不變", np.allclose(np.log(nb["h"] / nb["l"]), np.log(bars["h"] / bars["l"])))
    ok = sum(res)
    print("grid_lab: %d/%d 通過" % (ok, len(res)))
    return 0 if ok == len(res) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="G6 原油網格實驗室")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--qa", action="store_true")
    ap.add_argument("--null", type=int, default=0, help="無優勢世界次數")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--null-phases", default=",".join(str(p) for p in PHASES),
                    help="null 用的相位(逗號分隔;登記 = 四相位,其他值只供診斷)")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true", help="只用既有 results.json 重畫 report.md(不重算)")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.fetch:
        return run_fetch()
    if a.qa:
        return run_qa()
    if a.null:
        return run_null(a.null, a.workers, tuple(float(x) for x in a.null_phases.split(",")))
    if a.report:
        res = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
        (OUT_DIR / "report.md").write_text(render_report(res), encoding="utf-8")
        print(render_report(res))
        return 0
    if a.run:
        return run_main()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
