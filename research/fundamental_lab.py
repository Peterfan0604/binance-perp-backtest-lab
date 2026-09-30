#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import hashlib
import io
import json
import math
import os
import re
import time
import uuid
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday)

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import crypto_panel

CACHE = os.path.join(HERE, "spot_cache", "fundamental")
ANN = 252
COST = 0.0007
NW_LAG = 21
MIN_SHIFT = 1
ROLL_LEAD = 5
MAX_STALE = 5
DECISIVE = 0.002
MEDIAN_WIN = 1260
MEDIAN_MIN = 252
BLOCK_YEARS = 5
BLOCK_ANCHOR = 2007
OIL_POSTPUB = "2007-01-01"
METHOD_VERSION = "fundamental_lab-2"
EIA_URL = "https://www.eia.gov/dnav/pet/hist/RCLC%dD.htm"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
YAHOO_TICKERS = ["GLD", "CL=F", "CLX26.NYM", "CLZ26.NYM"]
PERP_SYMBOLS = ["CLUSDT"]
SPECIAL_CLOSURES = ("1985-09-27", "1994-04-27", "2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14", "2004-06-11",
                    "2007-01-02", "2012-10-29", "2012-10-30", "2018-12-05")
PREREG = dict(n_runs=1000, seed=777, data={
    "eia_wti_futures.csv": "8e65608944a58c7378f8deb5b556d1ee129ffe37ff7b5008f462fbe810ea3e9a",
    "yahoo_GLD.csv": "4f37d3d2946f9614f778629ccb0ae7b4bec4ad971ce73d8d6921728115e5c4a6",
    "fred_DFII10.csv": "12ada82fad6f807cf98eca85633f6825c280b1e5b61f9c62025fa87c4376eead"})

FAMILIES = {
    "oil_curve": dict(
        label="原油期限結構(WTI)",
        grid=[dict(mode=m, R=r, thr=t) for m in ("long_flat", "long_short") for r in (5, 21) for t in ("zero", "median5y")],
        primary=dict(mode="long_flat", R=21, thr="zero"),
        hypothesis="逆價差(近月貴)代表現貨吃緊,持有期貨的人收到展期收益(Gorton & Rouwenhorst 2006;Gorton, Hayashi & Rouwenhorst 2013)。"),
    "gold_real_yield": dict(
        label="黃金與實質利率",
        grid=[dict(mode=m, L=l, R=r) for m in ("long_flat", "long_short") for l in (21, 63) for r in (5, 21)],
        primary=dict(mode="long_flat", L=63, R=21),
        hypothesis="黃金不生息,實質利率是持有的機會成本;實質利率的趨勢有持續性。"),
}
_MON = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def cfg_id(family, g):
    if family == "oil_curve":
        return "oil_%s_R%d_%s" % (g["mode"], g["R"], g["thr"])
    return "gold_%s_L%d_R%d" % (g["mode"], g["L"], g["R"])


def _atomic_write_bytes(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex)
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _atomic_write_text(path, text):
    _atomic_write_bytes(path, text.encode("utf-8"))


def _atomic_write_df(path, df, index=False):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex)
    try:
        df.to_csv(tmp, index=index, lineterminator="\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _atomic_write_json(path, obj):
    _atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1))


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_RE_EIA_ROW = re.compile(
    r"<td class='B6'>(?:&nbsp;|\s)*(\d{4})\s+([A-Za-z]{3})-\s*(\d{1,2})\s+to\s+([A-Za-z]{3})-\s*(\d{1,2})\s*</td>"
    r"((?:\s*<td class='B3'>[^<]*</td>){5})")
_RE_EIA_CELL = re.compile(r"<td class='B3'>([^<]*)</td>")


def parse_eia_weekly_html(html):
    out = {}
    n_rows = 0
    for m in _RE_EIA_ROW.finditer(html):
        n_rows += 1
        y, mon, d = int(m.group(1)), _MON.get(m.group(2).title()), int(m.group(3))
        if mon is None:
            raise RuntimeError("EIA 表格月份無法解析:%r" % m.group(2))
        d0 = date(y, mon, d)
        if d0.weekday() != 0:
            raise RuntimeError("EIA 表格列首日不是週一:%s(版面變了?fail-loud)" % d0)
        cells = _RE_EIA_CELL.findall(m.group(6))
        for i, c in enumerate(cells):
            c = c.replace("&nbsp;", "").strip()
            if not c:
                continue
            try:
                out[d0 + timedelta(days=i)] = float(c.replace(",", ""))
            except ValueError:
                raise RuntimeError("EIA 表格數值無法解析:%r(%s)" % (c, d0 + timedelta(days=i)))
    if n_rows == 0:
        raise RuntimeError("EIA 表格一列都沒解析到(版面變了?fail-loud)")
    s = pd.Series(out, dtype=float).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def parse_fred_csv(text):
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] < 2:
        raise RuntimeError("FRED CSV 欄位不足")
    dcol, vcol = df.columns[0], df.columns[1]
    v = pd.to_numeric(df[vcol], errors="coerce")
    s = pd.Series(v.values, index=pd.to_datetime(df[dcol]), dtype=float).dropna().sort_index()
    if not len(s):
        raise RuntimeError("FRED CSV 沒有任何數值")
    return s


class _ExchangeHolidays(AbstractHolidayCalendar):
    rules = [Holiday("NewYear", month=1, day=1, observance=nearest_workday), USMartinLutherKingJr, USPresidentsDay, GoodFriday,
             USMemorialDay, Holiday("Juneteenth", month=6, day=19, start_date="2022-06-19", observance=nearest_workday),
             Holiday("July4", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
             Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


def standard_holidays(start, end):
    hs = _ExchangeHolidays().holidays(pd.Timestamp(start), pd.Timestamp(end))
    return {h for h in hs if not (h.month == 1 and 15 <= h.day <= 21 and h.year < 1998)}


def _is_bridge(d):
    if d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29:
        return True
    if d.month == 12 and d.day in (24, 26, 31):
        return True
    if d.month == 1 and d.day == 2:
        return True
    return d.month == 7 and d.day in (3, 5)


def drop_filler_rows(df):
    F = df[["F1", "F2", "F3", "F4"]].values.astype(float)
    dup = np.zeros(len(df), dtype=bool)
    if len(df) > 1:
        same = (F[1:] == F[:-1]) | (np.isnan(F[1:]) & np.isnan(F[:-1]))
        dup[1:] = same.all(axis=1) & np.isfinite(F[1:]).any(axis=1)
    return df[~dup], [str(d)[:10] for d in df.index[dup]]


def closure_sets(idx):
    rows = set(idx)
    base = {h for h in standard_holidays(idx[0], idx[-1]) if h not in rows}
    base |= {pd.Timestamp(x) for x in SPECIAL_CLOSURES if pd.Timestamp(x) not in rows}
    absent = [d for d in pd.bdate_range(idx[0], idx[-1]) if d not in rows and d not in base]
    return base, base | {d for d in absent if _is_bridge(d)}


def rule_expiry(year, month, closed):
    def bd(d):
        return d.weekday() < 5 and d not in closed
    d = pd.Timestamp(year=year, month=month, day=25)
    while not bd(d):
        d -= pd.Timedelta(days=1)
    n = 0
    while n < 3:
        d -= pd.Timedelta(days=1)
        if bd(d):
            n += 1
    return d


def rows_rule_roll(idx, year, month):
    d25 = pd.Timestamp(year=year, month=month, day=25)
    i = int(idx.searchsorted(d25))
    e = (i - 3) if (i < len(idx) and idx[i] == d25) else (i - 4)
    return (e + 1) if (e >= 0 and e + 1 < len(idx)) else None


def continuity_score(lF, t):
    if t < 1 or t >= len(lF):
        return float("nan")
    a, b = lF[t], lF[t - 1]
    roll = np.array([a[0] - b[1], a[1] - b[2], a[2] - b[3]])
    stay = np.array([a[1] - b[1], a[2] - b[2], a[3] - b[3]])
    if np.isfinite(roll).sum() < 2 or np.isfinite(stay).sum() < 2:
        return float("nan")
    return float((np.nanmax(stay) - np.nanmin(stay)) - (np.nanmax(roll) - np.nanmin(roll)))


def _log_prices(df):
    F = df[["F1", "F2", "F3", "F4"]].values.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        lF = np.where(F > 0, np.log(np.where(F > 0, F, 1.0)), np.nan)
        bad = np.abs(lF[:, 3] - lF[:, 2]) > 0.15
    lF[bad, 3] = np.nan
    return lF


def choose_roll_rows(df, calendar="chosen"):
    idx = df.index
    lF = _log_prices(df)
    closed1, closed2 = closure_sets(idx)

    def first_row_after(d):
        i = int(idx.searchsorted(d, side="right"))
        return i if i < len(idx) else None
    out, detail = [], []
    for p in pd.period_range(idx[0], idx[-1], freq="M"):
        y, m = p.year, p.month
        if pd.Timestamp(year=y, month=m, day=25) > idx[-1]:
            continue
        c0 = rows_rule_roll(idx, y, m)
        e1, e2 = rule_expiry(y, m, closed1), rule_expiry(y, m, closed2)
        c1 = first_row_after(e1) if e1 >= idx[0] else None
        c2 = first_row_after(e2) if e2 >= idx[0] else None
        cands = dict(c0=c0, c1=c1, c2=c2)
        vals = [v for v in cands.values() if v is not None and v >= 1]
        if len(vals) < 3:
            continue
        uniq = sorted(set(vals))
        if calendar in ("c0", "c1", "c2"):
            pick, how = cands[calendar], calendar
        elif len(uniq) == 1:
            pick, how = uniq[0], "agree"
        else:
            sc = {c: continuity_score(lF, c) for c in uniq}
            fin = {c: s for c, s in sc.items() if np.isfinite(s)}
            best = max(fin, key=fin.get) if len(fin) == len(uniq) else None
            if best is not None and fin[best] - max(s for c, s in fin.items() if c != best) >= DECISIVE:
                pick, how = best, "data"
            else:
                counts = {c: vals.count(c) for c in uniq}
                top = max(counts.values())
                pick = [c for c in uniq if counts[c] == top][0] if top >= 2 else cands["c2"]
                how = "majority"
        out.append(int(pick))
        detail.append(dict(month=str(p), how=how, pick=str(idx[pick])[:10], c0=str(idx[c0])[:10], c1=str(idx[c1])[:10], c2=str(idx[c2])[:10]))
    rows = sorted(set(out))
    if len(rows) != len(out):
        raise RuntimeError("兩個月份被指到同一個換月列(日曆壞了,fail-loud)")
    return rows, detail


def validate_rolls(df, roll_rows, offsets=(-2, -1, 0, 1, 2)):
    F = df[["F1", "F2", "F3"]].values.astype(float)
    out = {}
    for off in offsets:
        hit = tot = 0
        for r in roll_rows:
            t = r + off
            if t < 1 or t >= len(F):
                continue
            v = [F[t, 0], F[t - 1, 0], F[t, 1], F[t - 1, 1], F[t - 1, 2]]
            if not all(np.isfinite(v)) or min(v) <= 0:
                continue
            d_roll = abs(F[t, 0] / F[t - 1, 1] - F[t, 1] / F[t - 1, 2])
            d_stay = abs(F[t, 0] / F[t - 1, 0] - F[t, 1] / F[t - 1, 1])
            if abs(d_roll - d_stay) < 1e-4:
                continue
            tot += 1
            hit += int(d_roll < d_stay)
        out[int(off)] = (hit / tot) if tot else float("nan")
    return out


def rolls_ok(v):
    z = v.get(0, float("nan"))
    others = [x for k, x in v.items() if k != 0 and np.isfinite(x)]
    return bool(np.isfinite(z) and z >= 0.6 and (not others or z >= 1.5 * max(others)))


def build_oil_series(df, roll_rows, roll_lead=ROLL_LEAD, max_stale=MAX_STALE):
    n = len(df)
    F = df[["F1", "F2", "F3", "F4"]].values.astype(float)
    is_roll = np.zeros(n, dtype=bool)
    is_roll[list(roll_rows)] = True
    m = np.cumsum(is_roll)
    hold2 = np.zeros(n, dtype=bool)
    for r in roll_rows:
        hold2[max(0, r - 1 - int(roll_lead)):r] = True
    target = m + hold2.astype(int)
    ret = np.zeros(n)
    ret[0] = np.nan
    slope = np.full(n, np.nan)
    flat = np.zeros(n, dtype=bool)
    held, ref = None, None
    last_px, last_t = {}, {}
    delayed = 0
    for t in range(n):
        today = {}
        for k in range(4):
            v = F[t, k]
            if np.isfinite(v):
                cid = int(m[t]) + k
                today[cid] = v
                last_px[cid], last_t[cid] = v, t
        if t > 0:
            if held is None:
                flat[t] = True
            elif held in today and ref is not None and ref > 0:
                ret[t] = today[held] / ref - 1.0
                ref = today[held]
        tg = int(target[t])
        if held is None or held < int(m[t]) or (ref is not None and ref <= 0):
            held, ref = (tg, today[tg]) if (tg in today and today[tg] > 0) else (None, None)
        elif tg != held:
            if tg in today and held in today and today[tg] > 0:
                held, ref = tg, today[tg]
            else:
                delayed += 1
        h = held if held is not None else tg
        ph, pn = last_px.get(h), last_px.get(h + 1)
        if ph is not None and pn is not None and ph > 0 and pn > 0 and (t - last_t[h]) <= max_stale and (t - last_t[h + 1]) <= max_stale:
            slope[t] = math.log(ph / pn) * 12.0
    meta = dict(n_roll=int(len(roll_rows)), switch_delayed_rows=int(delayed), flat_rows=int(flat.sum()),
                slope_nan_rows=int(np.isnan(slope).sum()))
    return pd.DataFrame(dict(ret=ret, slope=slope, hold2=hold2, is_roll=is_roll, flat=flat), index=df.index), meta


def rolling_median_prev(x, win=MEDIAN_WIN, min_periods=MEDIAN_MIN):
    return pd.Series(x).rolling(int(win), min_periods=int(min_periods)).median().shift(1).values


def oil_indicator(slope, mode, thr):
    base = np.zeros(len(slope)) if thr == "zero" else rolling_median_prev(slope)
    with np.errstate(invalid="ignore"):
        up = slope > base
    lo = 0.0 if mode == "long_flat" else -1.0
    return np.where(np.isfinite(slope) & np.isfinite(base), np.where(up, 1.0, lo), np.nan)


def lagged_asof(dates, series):
    sd = series.index.values.astype("datetime64[D]")
    i = np.searchsorted(sd, np.asarray(dates, dtype="datetime64[D]"), side="left") - 1
    return np.where(i >= 0, series.values[np.maximum(i, 0)], np.nan)


def gold_indicator(ry_used, mode, L):
    d = np.full(len(ry_used), np.nan)
    L = int(L)
    d[L:] = ry_used[L:] - ry_used[:-L]
    lo = 0.0 if mode == "long_flat" else -1.0
    return np.where(np.isfinite(d), np.where(d < 0, 1.0, lo), np.nan)


def make_position(ind, R):
    return pd.Series(ind).rolling(int(R), min_periods=int(R)).mean().values


def strategy_returns(pos, r, cost=COST):
    fin = np.isfinite(pos)
    if not fin.any():
        return None
    s = int(np.argmax(fin))
    pos_v = np.nan_to_num(pos[s:-1], nan=0.0)
    r_next = np.nan_to_num(r[s + 1:], nan=0.0)
    turn = np.abs(np.diff(np.concatenate([[0.0], pos_v])))
    c = cost * turn
    gross = pos_v * r_next
    return dict(start=s, pos=pos_v, r=r_next, turn=turn, cost=c, gross=gross, net=gross - c)


def nw_t(x, lag=NW_LAG):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return 0.0
    e = x - x.mean()
    v = float(e @ e) / n
    for l in range(1, min(int(lag), n - 1) + 1):
        v += 2.0 * (1.0 - l / (lag + 1.0)) * float(e[l:] @ e[:-l]) / n
    if not (v > 0):
        return 0.0
    return float(x.mean() / math.sqrt(v / n))


def max_drawdown(x):
    eq = np.cumprod(1.0 + np.asarray(x, dtype=float))
    peak = np.maximum.accumulate(eq)
    return float(np.max(1.0 - eq / peak)) if len(eq) else 0.0


def block_ids(dates):
    y = np.asarray(dates, dtype="datetime64[Y]").astype(int) + 1970
    b = np.floor_divide(y - BLOCK_ANCHOR, BLOCK_YEARS)
    return (b - b.min()).astype(int)


def block_demean(pos, bid):
    cnt = np.bincount(bid)
    return pos - (np.bincount(bid, weights=pos) / np.maximum(cnt, 1))[bid]


def timing_series(pos, r, cost_series, bid):
    return block_demean(pos, bid) * r - cost_series


def half_split(bid):
    n = len(bid)
    starts = np.where(np.diff(bid) != 0)[0] + 1
    if not len(starts):
        return n // 2
    return int(starts[np.argmin(np.abs(starts - n / 2.0))])


def shift_null(pos, r, cost, offsets, bid, lag=NW_LAG):
    n = len(pos)
    turn = np.abs(pos - np.roll(pos, 1))
    cnt = np.maximum(np.bincount(bid), 1)
    out = np.empty(len(offsets))
    for i, k in enumerate(offsets):
        k = int(k) % n
        pk = np.roll(pos, k)
        x = (pk - (np.bincount(bid, weights=pk) / cnt)[bid]) * r - cost * np.roll(turn, k)
        out[i] = nw_t(x, lag=lag)
    return out


def draw_offsets(u, n, min_shift=MIN_SHIFT):
    if n <= 2 * min_shift + 1:
        raise RuntimeError("樣本太短(%d 格),無法做循環平移" % n)
    return (min_shift + np.floor(np.asarray(u) * (n - 2 * min_shift + 1))).astype(int)


def evaluate(family, g, dates, r, ind_fn, cost=COST, postpub=None):
    ind = ind_fn(g)
    pos = make_position(ind, g["R"])
    sr = strategy_returns(pos, r, cost=cost)
    cid = cfg_id(family, g)
    prim = (g == FAMILIES[family]["primary"])
    if sr is None or len(sr["net"]) < 3 * 252:
        return dict(id=cid, family=family, params=g, primary=prim, active=False)
    net, p, rr = sr["net"], sr["pos"], sr["r"]
    n = len(net)
    d_next = np.asarray(dates)[sr["start"] + 1:]
    bid = block_ids(d_next)
    ts = timing_series(p, rr, sr["cost"], bid)
    h = half_split(bid)
    te_full = (p - p.mean()) * rr - sr["cost"]
    out = dict(
        id=cid, family=family, params=g, primary=prim, active=True, n_days=n,
        first_day=str(d_next[0])[:10], last_day=str(d_next[-1])[:10],
        ann_ret=float(net.mean() * ANN), ann_vol=float(net.std(ddof=1) * math.sqrt(ANN)),
        sharpe=float(net.mean() / net.std(ddof=1) * math.sqrt(ANN)) if net.std(ddof=1) > 0 else 0.0,
        t_net=nw_t(net), maxdd=max_drawdown(net), avg_pos=float(p.mean()), avg_abs_pos=float(np.abs(p).mean()),
        turnover_per_year=float(sr["turn"].mean() * ANN), ann_cost=float(sr["cost"].mean() * ANN),
        bh_ann=float(rr.mean() * ANN), bh_vol=float(rr.std(ddof=1) * math.sqrt(ANN)), bh_t=nw_t(rr), bh_maxdd=max_drawdown(rr),
        t_timing=nw_t(ts), te_ann=float(ts.mean() * ANN), te_half1=float(ts[:h].mean() * ANN), te_half2=float(ts[h:].mean() * ANN),
        half_from=str(d_next[h])[:10], te_fullmean_ann=float(te_full.mean() * ANN), n_blocks=int(bid.max() + 1))
    if postpub is not None:
        m = d_next >= np.datetime64(postpub)
        ok = m.sum() > 252
        out["te_postpub"] = float(ts[m].mean() * ANN) if ok else None
        out["net_postpub"] = float(net[m].mean() * ANN) if ok else None
        out["bh_postpub"] = float(rr[m].mean() * ANN) if ok else None
        out["postpub_from"] = str(postpub)
    else:
        out["te_postpub"] = out["te_half2"]
        out["net_postpub"] = float(net[h:].mean() * ANN)
        out["bh_postpub"] = float(rr[h:].mean() * ANN)
        out["postpub_from"] = out["half_from"]
    blocks = {}
    yrs = d_next.astype("datetime64[Y]").astype(int) + 1970
    for b in range(int(bid.max()) + 1):
        mm = bid == b
        if mm.sum() > 60:
            blocks["%d~%d" % (yrs[mm].min(), yrs[mm].max())] = dict(
                n=int(mm.sum()), net=float(net[mm].mean() * ANN), bh=float(rr[mm].mean() * ANN), te=float(ts[mm].mean() * ANN),
                avg_pos=float(p[mm].mean()), pos_sd=float(p[mm].std()))
    out["blocks"] = blocks
    out["_sr"], out["_bid"] = sr, bid
    return out


def state_table(sig_pos, r):
    a = np.asarray(sig_pos[:-1], dtype=float)
    rn = np.asarray(r[1:], dtype=float)
    m = np.isfinite(a) & np.isfinite(rn)
    a, rn = a[m] > 0.5, rn[m]
    out = {}
    for name, mm in (("on", a), ("off", ~a)):
        out[name] = dict(n=int(mm.sum()), share=float(mm.mean()) if len(mm) else 0.0,
                         ann=float(rn[mm].mean() * ANN) if mm.any() else None, t=nw_t(rn[mm]) if mm.sum() > 30 else None)
    return out


def judge(real_by_id, null_by_id, families=FAMILIES):
    prim = {f: cfg_id(f, s["primary"]) for f, s in families.items()}
    stats = {}
    for i, a in null_by_id.items():
        a = np.asarray(a, dtype=float)
        stats[i] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)) if len(a) > 1 else 0.0, n=int(len(a)))
    zrows = []
    for f in families:
        i = prim[f]
        sd = stats[i]["sd"]
        zrows.append((np.asarray(null_by_id[i], dtype=float) - stats[i]["mean"]) / sd if sd > 0 else np.zeros(stats[i]["n"]))
    zmax = np.max(np.vstack(zrows), axis=0)
    thr = float(np.percentile(zmax, 95))
    fam = {}
    for f, spec in families.items():
        r = real_by_id[prim[f]]
        ids = [cfg_id(f, g) for g in spec["grid"]]
        zs = {}
        for i in ids:
            ri = real_by_id[i]
            zs[i] = ((ri["t_timing"] - stats[i]["mean"]) / stats[i]["sd"]) if (ri.get("active") and stats[i]["sd"] > 0) else None
        grid_pos = sum(1 for v in zs.values() if v is not None and v > 0)
        if not r.get("active"):
            fam[f] = dict(primary=prim[f], active=False, pass_prereg=False, grid_pos=grid_pos, grid_n=len(ids), grid_z=zs)
            continue
        z = zs[prim[f]]
        c1 = z is not None and z > thr
        c2 = r["te_ann"] > 0 and r["te_half1"] > 0 and r["te_half2"] > 0
        c3 = grid_pos >= 6
        c4 = r.get("te_postpub") is not None and r["te_postpub"] > 0
        fam[f] = dict(primary=prim[f], active=True, z=float(z), threshold=thr, c1_gate=bool(c1), c2_timing=bool(c2),
                      c3_grid=bool(c3), c4_postpub=bool(c4), grid_pos=int(grid_pos), grid_n=len(ids), grid_z=zs,
                      pass_prereg=bool(c1 and c2 and c3 and c4), null_mean=stats[prim[f]]["mean"], null_sd=stats[prim[f]]["sd"])
    return fam, thr, zmax, stats


def threshold_interval(zmax, n_boot=2000, seed=1):
    rng = np.random.default_rng(seed)
    zmax = np.asarray(zmax, dtype=float)
    b = [np.percentile(zmax[rng.integers(0, len(zmax), len(zmax))], 95) for _ in range(int(n_boot))]
    return float(np.percentile(b, 5)), float(np.percentile(b, 95))


def load_oil(cache=CACHE):
    p = os.path.join(cache, "eia_wti_futures.csv")
    if not os.path.exists(p):
        raise RuntimeError("找不到 %s(先跑 python fundamental_lab.py --fetch)" % p)
    df = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
    return df[["F1", "F2", "F3", "F4"]]


def load_gold(cache=CACHE):
    pg, pf = os.path.join(cache, "yahoo_GLD.csv"), os.path.join(cache, "fred_DFII10.csv")
    for p in (pg, pf):
        if not os.path.exists(p):
            raise RuntimeError("找不到 %s(先跑 python fundamental_lab.py --fetch)" % p)
    g = pd.read_csv(pg, parse_dates=["date"]).set_index("date").sort_index()
    f = pd.read_csv(pf, parse_dates=["date"]).set_index("date").sort_index()["value"]
    return g, f


def data_fingerprint(cache=CACHE):
    out = {}
    for n in ("eia_wti_futures.csv", "yahoo_GLD.csv", "fred_DFII10.csv"):
        p = os.path.join(cache, n)
        out[n] = _sha(p) if os.path.exists(p) else None
    return out


def source_hash():
    return _sha(os.path.abspath(__file__))


def fingerprint(data_fp, n_runs, seed):
    blob = json.dumps(dict(method=METHOD_VERSION, source=source_hash(), data=data_fp, n_runs=int(n_runs), seed=int(seed)),
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def is_prereg(data_fp, n_runs, seed):
    return bool(int(n_runs) == PREREG["n_runs"] and int(seed) == PREREG["seed"] and data_fp == PREREG["data"])


def _yahoo_daily(ticker):
    import spot_ingest
    res = spot_ingest.yahoo_fetch_daily(ticker)
    df = spot_ingest.to_canonical(res)
    out = pd.DataFrame(dict(date=pd.to_datetime(df["open_time"], unit="ms").dt.normalize(), close=df["close"].values))
    return out.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def run_fetch(cache=CACHE, log=print):
    import requests
    os.makedirs(cache, exist_ok=True)
    prov = dict(fetched_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), sources={})
    log("[1/4] EIA WTI 期貨合約 1~4")
    ser = {}
    for k in (1, 2, 3, 4):
        r = requests.get(EIA_URL % k, timeout=60)
        r.raise_for_status()
        raw = os.path.join(cache, "eia_RCLC%d.htm" % k)
        _atomic_write_bytes(raw, r.content)
        ser["F%d" % k] = parse_eia_weekly_html(r.text)
        prov["sources"]["eia_RCLC%d" % k] = dict(url=EIA_URL % k, sha256=_sha(raw), n=int(len(ser["F%d" % k])))
        time.sleep(0.5)
    oil = pd.DataFrame(ser).sort_index()
    oil = oil[oil["F1"].notna()]
    oil.index.name = "date"
    _atomic_write_df(os.path.join(cache, "eia_wti_futures.csv"), oil, index=True)
    log("      %d 個交易日,%s ~ %s" % (len(oil), str(oil.index[0])[:10], str(oil.index[-1])[:10]))
    log("[2/4] FRED DFII10")
    r = requests.get(FRED_URL, params={"id": "DFII10"}, timeout=60)
    r.raise_for_status()
    fred = parse_fred_csv(r.text)
    _atomic_write_df(os.path.join(cache, "fred_DFII10.csv"), pd.DataFrame(dict(date=fred.index, value=fred.values)))
    prov["sources"]["fred_DFII10"] = dict(url=FRED_URL + "?id=DFII10", n=int(len(fred)), first=str(fred.index[0])[:10], last=str(fred.index[-1])[:10])
    log("      %d 筆,%s ~ %s" % (len(fred), str(fred.index[0])[:10], str(fred.index[-1])[:10]))
    log("[3/4] Yahoo:%s" % ", ".join(YAHOO_TICKERS))
    for t in YAHOO_TICKERS:
        try:
            df = _yahoo_daily(t)
            _atomic_write_df(os.path.join(cache, "yahoo_%s.csv" % t.replace("=", "_")), df)
            prov["sources"]["yahoo_" + t] = dict(n=int(len(df)), first=str(df["date"].iloc[0])[:10], last=str(df["date"].iloc[-1])[:10])
            log("      %-10s %d 筆,%s ~ %s" % (t, len(df), str(df["date"].iloc[0])[:10], str(df["date"].iloc[-1])[:10]))
        except Exception as e:
            if t == "GLD":
                raise
            prov["sources"]["yahoo_" + t] = dict(error=str(e)[:160])
            log("      %-10s 抓不到(%s)— 機制核對會缺這一項" % (t, str(e)[:80]))
        time.sleep(0.5)
    log("[4/4] 幣安永續(機制核對用):%s" % ", ".join(PERP_SYMBOLS))
    now = int(time.time() * 1000)
    paced = crypto_panel.Pacer(crypto_panel.http_json)
    for s in PERP_SYMBOLS:
        kl = crypto_panel.rows_to_kl_df(crypto_panel.fetch_klines_pages(s, 1, now, paced), now)
        fd = crypto_panel.rows_to_fund_df(crypto_panel.fetch_funding_pages(s, 1, now, paced))
        _atomic_write_df(os.path.join(cache, "perp_%s_kl.csv" % s), kl)
        _atomic_write_df(os.path.join(cache, "perp_%s_fund.csv" % s), fd)
        prov["sources"]["perp_" + s] = dict(n_kl=int(len(kl)), n_fund=int(len(fd)))
        log("      %-8s 日 K %d 根、資金費 %d 筆" % (s, len(kl), len(fd)))
    prov["data_fingerprint"] = data_fingerprint(cache)
    _atomic_write_json(os.path.join(cache, "provenance.json"), prov)
    return prov


def perp_mechanism(perp_kl, perp_fund, front, near, far):
    if perp_kl is None or not len(perp_kl) or front is None or near is None or far is None:
        return None
    p = pd.DataFrame(dict(date=pd.to_datetime(perp_kl["open_time"], unit="ms").dt.normalize(), perp=perp_kl["close"].values.astype(float),
                          day=(perp_kl["open_time"].values // crypto_panel.DAY_MS).astype("int64")))
    fd = crypto_panel.funding_daily(perp_fund)
    p["fund"] = p["day"].map(fd).fillna(0.0).values
    m = p.merge(front.rename(columns={"close": "front"}), on="date").merge(near.rename(columns={"close": "near"}), on="date") \
        .merge(far.rename(columns={"close": "far"}), on="date").dropna().sort_values("date").reset_index(drop=True)
    if len(m) < 30:
        return None
    rp, rf = m["perp"].pct_change().values[1:], m["front"].pct_change().values[1:]
    ratio = (m["perp"] / m["front"]).values
    spread = np.log(m["near"].values / m["far"].values)
    first, last = m.iloc[0], m.iloc[-1]
    in_win = (p["date"] > first["date"]) & (p["date"] <= last["date"])
    fund_recv = float(-p.loc[in_win, "fund"].sum())
    n_cal = int((last["date"] - first["date"]).days)
    return dict(
        n_days=int(len(m)), first=str(first["date"])[:10], last=str(last["date"])[:10], calendar_days=n_cal,
        corr_ret=float(np.corrcoef(rp, rf)[0, 1]), ratio_median=float(np.median(ratio)), ratio_min=float(ratio.min()), ratio_max=float(ratio.max()),
        perp_price_ret=float(last["perp"] / first["perp"] - 1.0), fund_received=fund_recv,
        perp_total=float(last["perp"] / first["perp"] - 1.0 + fund_recv),
        front_ret=float(last["front"] / first["front"] - 1.0), near_ret=float(last["near"] / first["near"] - 1.0),
        far_ret=float(last["far"] / first["far"] - 1.0),
        fund_ann_received=float(fund_recv / max(n_cal, 1) * 365.0), spread_ann_mean=float(spread.mean() * 12.0),
        spread_ann_last=float(spread[-1] * 12.0))


def load_mechanism(cache=CACHE):
    def rd(name, parse_dates=None):
        p = os.path.join(cache, name)
        return pd.read_csv(p, parse_dates=parse_dates) if os.path.exists(p) else None
    kl, fd = rd("perp_CLUSDT_kl.csv"), rd("perp_CLUSDT_fund.csv")
    front, near, far = rd("yahoo_CL_F.csv", ["date"]), rd("yahoo_CLX26.NYM.csv", ["date"]), rd("yahoo_CLZ26.NYM.csv", ["date"])
    try:
        return perp_mechanism(kl, fd, front, near, far)
    except Exception as e:
        return dict(error="%s: %s" % (type(e).__name__, str(e)[:160]))


def _pct(x, d=1, sign=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return ("%+.*f%%" if sign else "%.*f%%") % (d, 100.0 * x)


def _yn(b):
    return "✅" if b else "❌"


def _param_str(family, g):
    if family == "oil_curve":
        return "%s、R %d、門檻 %s" % ("只做多" if g["mode"] == "long_flat" else "多空", g["R"], "0" if g["thr"] == "zero" else "5 年中位數")
    return "%s、L %d、R %d" % ("只做多" if g["mode"] == "long_flat" else "多空", g["L"], g["R"])


def render(ctx):
    fam, real, thr, iv = ctx["fam"], ctx["real"], ctx["threshold"], ctx["threshold_interval"]
    L = []
    L.append("# TradFi 基本面:原油期限結構 + 黃金與實質利率(B 軌)")
    L.append("")
    L.append("產生時間 %s;預先登記:`docs/G1提案_幣圈橫截面與TradFi基本面_預先登記_2026-09-30.md`(§B、§9)。" % ctx["generated_utc"])
    L.append("")
    if not ctx["prereg_run"]:
        L.append("> ⚠ **本次不是預先登記的正式設定**(次數 / 種子 / 資料指紋至少一項不同)。以下數字只供探索,不算通過或未通過。")
        L.append("")
    L.append("## 結論")
    L.append("")
    L.append("- **通過預先登記條件的家族:%d / %d。** 主閘門檻 z = %.2f(抽樣區間 %.2f ~ %.2f;null %d 次、種子 %d)。" % (
        sum(1 for f in fam.values() if f.get("pass_prereg")), len(fam), thr, iv[0], iv[1], ctx["n_runs"], ctx["seed"]))
    for f, j in fam.items():
        r = real[j["primary"]]
        if not j.get("active"):
            L.append("- `%s`:樣本不足,無法評估。" % f)
            continue
        L.append("- `%s`(%s;%s):策略年化 %s(單純持有 %s),區塊內時機超額年化 %s(t %.2f),z %.2f → %s" % (
            f, FAMILIES[f]["label"], _param_str(f, r["params"]), _pct(r["ann_ret"]), _pct(r["bh_ann"]), _pct(r["te_ann"], 2), r["t_timing"], j["z"],
            "**通過**" if j["pass_prereg"] else "未通過"))
    L.append("")
    L.append("## 資料")
    L.append("")
    o, g = ctx["oil_meta"], ctx["gold_meta"]
    L.append("- 原油:EIA WTI 期貨合約 1~4 日結算價,%s ~ %s,%d 個交易日(EIA 的合約 2 自 1985 年起才有;假日補列丟掉 %d 列)。" % (
        o["first"], o["last"], o["n"], o["n_filler"]))
    h = o["roll_how"]
    L.append("- 換月日曆:%d 個月。三份日曆一致 %d 個月;不一致的 %d 個月裡,依遠月報價連續性裁決 %d 個、取多數 %d 個。" % (
        o["n_roll"], h.get("agree", 0), o["n_roll"] - h.get("agree", 0), h.get("data", 0), h.get("majority", 0)))
    v = o["roll_validation"]
    L.append("- 整體錯位核對(換月列 + 位移那一列「像換月列」的月份比例):−2 / −1 / **0** / +1 / +2 = %s。" % " / ".join(
        "%.0f%%" % (100 * v[k]) if np.isfinite(v[k]) else "—" for k in ("-2", "-1", "0", "1", "2")))
    L.append("- 報酬建構:換倉因缺當日報價而順延 %d 列;沒有部位 %d 列;slope 缺值 %d 列。" % (
        o["switch_delayed_rows"], o["flat_rows"], o["slope_nan_rows"]))
    L.append("- 黃金:GLD(Yahoo 還原價)%s ~ %s,%d 個交易日;FRED DFII10 %s ~ %s(延遲 1 個交易日使用)。" % (
        g["first"], g["last"], g["n"], g["fred_first"], g["fred_last"]))
    L.append("- 成本 %.2f%% × |部位變化|;年化以 %d 個交易日計;時機序列的區塊 = 曆年 %d 年一段(對齊 %d 年)。" % (100 * COST, ANN, BLOCK_YEARS, BLOCK_ANCHOR))
    L.append("")
    L.append("## 家族判定(主參數)")
    L.append("")
    L.append("| 家族 | 主參數 | 期間 | 策略年化 | 單純持有年化 | 平均部位 | 區塊內時機超額年化 | 時機 t | null 平均 / 標準差 | z | 主閘 | 時機(全 / 前半 / 後半) | 格點 z > 0 | 發表後 | 通過 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f, j in fam.items():
        r = real[j["primary"]]
        if not j.get("active"):
            L.append("| `%s` | — | — | — | — | — | — | — | — | — | — | — | — | — | ❌ |" % f)
            continue
        L.append("| `%s` | %s | %s ~ %s | %s | %s | %.2f | %s | %.2f | %.2f / %.2f | %.2f | %s | %s(%s / %s / %s;分界 %s) | %s(%d / %d) | %s(%s 起 %s) | %s |" % (
            f, _param_str(f, r["params"]), r["first_day"], r["last_day"], _pct(r["ann_ret"]), _pct(r["bh_ann"]), r["avg_pos"],
            _pct(r["te_ann"], 2), r["t_timing"], j["null_mean"], j["null_sd"], j["z"], _yn(j["c1_gate"]),
            _yn(j["c2_timing"]), _pct(r["te_ann"], 2), _pct(r["te_half1"], 2), _pct(r["te_half2"], 2), r["half_from"],
            _yn(j["c3_grid"]), j["grid_pos"], j["grid_n"], _yn(j["c4_postpub"]), r["postpub_from"], _pct(r.get("te_postpub"), 2),
            _yn(j["pass_prereg"])))
    L.append("")
    L.append("讀法:「區塊內時機超額」= (部位 − 該 5 年區塊的平均部位)× 報酬 − 成本。它只算「在同一個年代裡挑對時間」的部分;"
             "「某個年代整段不在場、剛好那個年代報酬差」這種跨年代的差異不算(那是一次性的,分不出是本事還是巧合)。"
             "z 把真實策略的時機 t 跟「同一串部位平移到別的時間」的時機 t 相比。")
    L.append("")
    for f, j in fam.items():
        L.append("### %s:全部格點" % FAMILIES[f]["label"])
        L.append("")
        L.append("| 參數組 | 主 | 策略年化 | 波動 | Sharpe | 最大回撤 | 平均部位 | 每年換手 | 區塊內時機超額(t) | 對全期平均部位的時機超額 | 發表後 | z |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for gsp in FAMILIES[f]["grid"]:
            r = real[cfg_id(f, gsp)]
            if not r.get("active"):
                L.append("| %s | %s | — | — | — | — | — | — | — | — | — | — |" % (_param_str(f, gsp), "★" if r["primary"] else ""))
                continue
            z = j["grid_z"].get(r["id"])
            L.append("| %s | %s | %s | %s | %.2f | %s | %.2f | %.1f | %s(%.2f) | %s | %s | %s |" % (
                _param_str(f, gsp), "★" if r["primary"] else "", _pct(r["ann_ret"]), _pct(r["ann_vol"], sign=False), r["sharpe"], _pct(-r["maxdd"]),
                r["avg_pos"], r["turnover_per_year"], _pct(r["te_ann"], 2), r["t_timing"], _pct(r["te_fullmean_ann"], 2), _pct(r.get("te_postpub"), 2),
                "—" if z is None else "%.2f" % z))
        L.append("")
        r = real[j["primary"]]
        if r.get("active"):
            L.append("單純持有(同期間):年化 %s、波動 %s、t %.2f、最大回撤 %s。" % (_pct(r["bh_ann"]), _pct(r["bh_vol"], sign=False), r["bh_t"], _pct(-r["bh_maxdd"])))
            L.append("")
            L.append("| 區塊 | 天數 | 策略年化 | 單純持有年化 | 區塊內時機超額年化 | 平均部位 | 部位標準差 |")
            L.append("|---|---|---|---|---|---|---|")
            for k, d in r["blocks"].items():
                L.append("| %s | %d | %s | %s | %s | %.2f | %.2f |" % (k, d["n"], _pct(d["net"]), _pct(d["bh"]), _pct(d["te"], 2), d["avg_pos"], d["pos_sd"]))
            L.append("")
        st = ctx["states"].get(f)
        if st:
            on_name, off_name = ("逆價差(slope > 0)", "正價差(slope ≤ 0)") if f == "oil_curve" else ("實質利率下降", "實質利率上升或持平")
            L.append("| 狀態(收盤後已知) | 天數比例 | 隔日報酬年化 | t |")
            L.append("|---|---|---|---|")
            for nm, k in ((on_name, "on"), (off_name, "off")):
                s = st[k]
                L.append("| %s | %.0f%% | %s | %s |" % (nm, 100 * s["share"], _pct(s["ann"]), "—" if s["t"] is None else "%.2f" % s["t"]))
            L.append("")
            L.append("(這張表是全期間的粗比較,包含跨年代的差異;判定以上面的區塊內時機為準。)")
            L.append("")
    cs = ctx.get("calendar_sensitivity")
    if cs:
        L.append("### 換月日曆的敏感度(原油主參數;只報告)")
        L.append("")
        L.append("| 換月日曆 | 與採用日曆不同的月份 | 單純持有年化 | 區塊內時機超額年化 | 時機 t | z |")
        L.append("|---|---|---|---|---|---|")
        for k, d in cs.items():
            L.append("| %s | %d | %s | %s | %.2f | %.2f |" % (k, d["n_diff"], _pct(d["bh_ann"]), _pct(d["te_ann"], 2), d["t_timing"], d["z"]))
        L.append("")
    mech = ctx.get("mechanism")
    L.append("## 機制核對:幣安原油永續的資金費是不是展期收益(描述性,不是閘)")
    L.append("")
    if not mech:
        L.append("資料不足(永續或期貨合約抓不到),略過。")
    elif mech.get("error"):
        L.append("計算失敗:%s" % mech["error"])
    else:
        L.append("重疊期 %s ~ %s(%d 個共同交易日、%d 個日曆日)。指數成分實查(2026-09-30):Pyth `WTI_NOV_A` 45%% + RedStone `WTI.Y` 45%% + Hyperliquid 9%%,"
                 "也就是指定月份的期貨,指數會換月。" % (mech["first"], mech["last"], mech["n_days"], mech["calendar_days"]))
        L.append("")
        L.append("| 項目 | 數值 |")
        L.append("|---|---|")
        L.append("| 永續日報酬 vs `CL=F`(未調整近月)日報酬的相關 | %.3f |" % mech["corr_ret"])
        L.append("| 永續 / `CL=F` 價格比(中位數;最小 ~ 最大) | %.4f(%.4f ~ %.4f) |" % (mech["ratio_median"], mech["ratio_min"], mech["ratio_max"]))
        L.append("| 永續價格報酬 | %s |" % _pct(mech["perp_price_ret"]))
        L.append("| 永續多方收到的資金費(累計) | %s |" % _pct(mech["fund_received"]))
        L.append("| **永續多方總報酬(價格 + 資金費)** | **%s** |" % _pct(mech["perp_total"]))
        L.append("| `CL=F` 未調整近月連續的報酬(含換月下跳) | %s |" % _pct(mech["front_ret"]))
        L.append("| 一直持有 `CLX26`(11 月合約)的報酬 | %s |" % _pct(mech["near_ret"]))
        L.append("| 一直持有 `CLZ26`(12 月合約)的報酬 | %s |" % _pct(mech["far_ret"]))
        L.append("| 永續多方收到的資金費(年化) | %s |" % _pct(mech["fund_ann_received"]))
        L.append("| `CLX26` − `CLZ26` 年化價差(期間平均;期末) | %s;%s |" % (_pct(mech["spread_ann_mean"]), _pct(mech["spread_ann_last"])))
        L.append("")
        L.append("讀法:如果永續價格跟著「未調整近月」走(價格比接近 1、報酬接近 `CL=F`),而「價格 + 資金費」接近「一直持有單一合約」的報酬,"
                 "資金費就是展期收益的傳導,不是額外的錢。")
    L.append("")
    L.append("## 方法與已知限制")
    L.append("")
    L.append("- null 是「部位序列循環平移」後在同樣的 5 年區塊內去平均:在場比例、換手都跟真實策略一樣,只有時間對應被打散。"
             "審查(AR-31)實測:原本「對全期平均部位、排除 1 年內位移」的做法在「訊號與報酬各有一次年代轉換」的世界誤報率 16%;改成現在的做法後見預先登記 §9 的量測。")
    L.append("- 區塊內去平均的代價:如果訊號在某個區塊幾乎不變(整段都是正價差),那個區塊對檢定沒有貢獻;檢定力比原設計低。")
    L.append("- 原油報酬是期貨展期報酬(舊近月最後一列之前 %d 列換月),不含每月換月的交易成本;用永續做的話不需要自己換月,但要靠資金費傳導展期收益(見機制核對)。" % ROLL_LEAD)
    L.append("- 換月日曆:EIA 的列不是交易所日曆;不一致的月份以報價連續性或多數決處理,仍可能有個別月份差一列(影響見敏感度表)。")
    L.append("- EIA 的期貨資料止於 2024-04;之後沒有免費的完整曲線歷史。")
    L.append("- 黃金用現貨 ETF 報酬;在幣安永續做多黃金要另付資金費(近 9 個月年化約 13%),本表未扣。")
    L.append("- 單一標的、低頻訊號,檢定力低。主參數沒過但格點裡別組較好,**不算通過**。")
    L.append("")
    return "\n".join(L)


def prepare_oil(cache=CACHE, calendar="chosen"):
    raw = load_oil(cache)
    first2 = raw["F2"].first_valid_index()
    if first2 is None:
        raise RuntimeError("EIA 資料沒有次近月報價(fail-loud)")
    raw = raw[raw.index >= first2]
    raw, filler = drop_filler_rows(raw)
    rows, detail = choose_roll_rows(raw, calendar=calendar)
    oil, meta = build_oil_series(raw, rows)
    return dict(raw=raw, oil=oil, rows=rows, detail=detail, meta=meta, filler=filler)


def prepare(cache=CACHE):
    po = prepare_oil(cache)
    v = validate_rolls(po["raw"], po["rows"])
    if not rolls_ok(v):
        raise RuntimeError("換月日曆與資料整體對不上(位移 0 的成立比例不是明顯最高):%s — 報酬序列不可信,fail-loud" % v)
    gld, fred = load_gold(cache)
    g_dates = gld.index.values.astype("datetime64[D]")
    g_ret = np.full(len(gld), np.nan)
    g_ret[1:] = gld["close"].values[1:] / gld["close"].values[:-1] - 1.0
    ry = lagged_asof(g_dates, fred)
    return dict(oil_raw=po["raw"], oil=po["oil"], oil_dates=po["oil"].index.values.astype("datetime64[D]"), roll_validation=v,
                roll_rows=po["rows"], roll_detail=po["detail"], oil_build=po["meta"], filler=po["filler"],
                gold_dates=g_dates, gold_ret=g_ret, ry_used=ry, fred=fred, gld=gld)


def evaluate_oil(oil, dates, grid=None):
    slope, o_ret = oil["slope"].values, oil["ret"].values
    out = {}
    for g in (grid or FAMILIES["oil_curve"]["grid"]):
        r = evaluate("oil_curve", g, dates, o_ret, lambda gg: oil_indicator(slope, gg["mode"], gg["thr"]), postpub=OIL_POSTPUB)
        out[r["id"]] = r
    return out


def evaluate_all(prep):
    real = evaluate_oil(prep["oil"], prep["oil_dates"])
    for g in FAMILIES["gold_real_yield"]["grid"]:
        r = evaluate("gold_real_yield", g, prep["gold_dates"], prep["gold_ret"], lambda gg: gold_indicator(prep["ry_used"], gg["mode"], gg["L"]))
        real[r["id"]] = r
    return real


def null_for(r, u):
    sr = r["_sr"]
    return shift_null(sr["pos"], sr["r"], COST, draw_offsets(u, len(sr["net"])), r["_bid"])


def run_null(real, n_runs, seed):
    rng = np.random.default_rng(int(seed))
    out = {}
    for f, spec in FAMILIES.items():
        u = rng.random(int(n_runs))
        for g in spec["grid"]:
            r = real[cfg_id(f, g)]
            if r.get("active"):
                out[r["id"]] = null_for(r, u).tolist()
    return out


def calendar_sensitivity(cache, seed, n_runs):
    prim = FAMILIES["oil_curve"]["primary"]
    pid = cfg_id("oil_curve", prim)
    u = np.random.default_rng(int(seed)).random(int(n_runs))
    chosen = prepare_oil(cache)["rows"]
    out = {}
    names = dict(c0="把 EIA 的列當營業日", c1="交易所假日表(缺列視為漏資料)", c2="交易所假日表 + 連假前後缺列視為休市")
    for cal in ("c0", "c1", "c2"):
        po = prepare_oil(cache, calendar=cal)
        r = evaluate_oil(po["oil"], po["oil"].index.values.astype("datetime64[D]"), grid=[prim])[pid]
        if not r.get("active"):
            continue
        nt = null_for(r, u)
        sd = float(nt.std(ddof=1))
        out[names[cal]] = dict(n_diff=int(len(set(po["rows"]) - set(chosen))), bh_ann=r["bh_ann"], te_ann=r["te_ann"],
                               t_timing=r["t_timing"], z=float((r["t_timing"] - nt.mean()) / sd) if sd > 0 else 0.0)
    return out


def run(out_dir, n_runs, seed, report_only=False, cache=None, log=print):
    cache = cache or CACHE
    prep = prepare(cache)
    log("[1/3] 真實策略")
    real = evaluate_all(prep)
    dfp = data_fingerprint(cache)
    fp = fingerprint(dfp, n_runs, seed)
    null_path = os.path.join(out_dir, "null.json")
    if report_only:
        if not os.path.exists(null_path):
            raise RuntimeError("--report-only 但找不到 %s" % null_path)
        with open(null_path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("fingerprint") != fp:
            raise RuntimeError("null 指紋不符(資料 / 程式 / 次數 / 種子變了):不能沿用,請重跑 null")
        null = saved["t"]
    else:
        log("[2/3] null %d 次(種子 %d)" % (n_runs, seed))
        null = run_null(real, n_runs, seed)
        _atomic_write_json(null_path, dict(fingerprint=fp, n_runs=int(n_runs), seed=int(seed), t=null))
    for f, spec in FAMILIES.items():
        for g in spec["grid"]:
            null.setdefault(cfg_id(f, g), [0.0] * int(n_runs))
    fam, thr, zmax, stats = judge(real, null)
    log("[3/3] 報告")
    o = prep["oil"]
    sl, orr = o["slope"].values, o["ret"].values
    d = np.full(len(prep["ry_used"]), np.nan)
    Lp = FAMILIES["gold_real_yield"]["primary"]["L"]
    d[Lp:] = prep["ry_used"][Lp:] - prep["ry_used"][:-Lp]
    states = dict(oil_curve=state_table(np.where(np.isfinite(sl), sl > 0, np.nan), orr),
                  gold_real_yield=state_table(np.where(np.isfinite(d), d < 0, np.nan), prep["gold_ret"]))
    how = {}
    for x in prep["roll_detail"]:
        how[x["how"]] = how.get(x["how"], 0) + 1
    ctx = dict(
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), fam=fam, real=real, threshold=thr,
        threshold_interval=threshold_interval(zmax), n_runs=int(len(next(iter(null.values())))), seed=int(seed),
        prereg_run=is_prereg(dfp, n_runs, seed),
        oil_meta=dict(first=str(prep["oil_dates"][0]), last=str(prep["oil_dates"][-1]), n=int(len(o)), n_filler=int(len(prep["filler"])),
                      roll_how=how,
                      roll_validation={str(k): v for k, v in prep["roll_validation"].items()}, **prep["oil_build"]),
        gold_meta=dict(first=str(prep["gold_dates"][0]), last=str(prep["gold_dates"][-1]), n=int(len(prep["gold_dates"])),
                       fred_first=str(prep["fred"].index[0])[:10], fred_last=str(prep["fred"].index[-1])[:10]),
        states=states, mechanism=load_mechanism(cache), calendar_sensitivity=calendar_sensitivity(cache, seed, n_runs))
    _atomic_write_text(os.path.join(out_dir, "report.md"), render(ctx))
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in real.items()}
    _atomic_write_json(os.path.join(out_dir, "results.json"), dict(
        generated_utc=ctx["generated_utc"], fingerprint=fp, prereg_run=ctx["prereg_run"], threshold=thr, threshold_interval=ctx["threshold_interval"],
        families=fam, configs=clean, null_stats=stats, states=states, mechanism=ctx["mechanism"],
        calendar_sensitivity=ctx["calendar_sensitivity"], roll_detail=[x for x in prep["roll_detail"] if x["how"] != "agree"],
        oil_meta=ctx["oil_meta"], gold_meta=ctx["gold_meta"], data_fingerprint=dfp))
    for f, j in fam.items():
        if j.get("active"):
            r = real[j["primary"]]
            log("  %-16s z %.2f(門檻 %.2f)區塊內時機超額 %s(t %.2f)→ %s" % (f, j["z"], thr, _pct(r["te_ann"], 2), r["t_timing"], "通過" if j["pass_prereg"] else "未通過"))
    if not ctx["prereg_run"]:
        log("  ⚠ 本次不是預先登記的正式設定,結果只供探索")
    return ctx


def _biz_days(start, end, extra_closed=()):
    hol = standard_holidays(start, end) | {pd.Timestamp(x) for x in extra_closed}
    return pd.DatetimeIndex([d for d in pd.bdate_range(start, end) if d not in hol])


def _true_roll_rows(idx, extra_closed=()):
    closed = standard_holidays(idx[0], idx[-1]) | {pd.Timestamp(x) for x in extra_closed}
    rows = []
    for p in pd.period_range(idx[0], idx[-1], freq="M"):
        if pd.Timestamp(year=p.year, month=p.month, day=25) > idx[-1]:
            continue
        e = rule_expiry(p.year, p.month, closed)
        if e < idx[0]:
            continue
        i = int(idx.searchsorted(e, side="right"))
        if 1 <= i < len(idx):
            rows.append(i)
    return rows


def _syn_curve(idx, roll_rows, spot, b_month, curv=0.0):
    n = len(idx)
    is_roll = np.zeros(n, dtype=bool)
    is_roll[roll_rows] = True
    m = np.cumsum(is_roll)
    last_row = np.array(roll_rows) - 1
    b = np.broadcast_to(np.asarray(b_month, dtype=float), (n,))
    F = np.full((n, 4), np.nan)
    for t in range(n):
        for k in range(4):
            c = m[t] + k
            if c < len(last_row):
                tau = (last_row[c] - t) / 21.0
                F[t, k] = spot[t] * math.exp(-b[t] * tau - curv * tau * tau)
    df = pd.DataFrame(F, columns=["F1", "F2", "F3", "F4"], index=idx)
    return df.dropna()


def selftest():
    import tempfile
    res = []

    def check(name, ok, detail=""):
        res.append(bool(ok))
        print("  %s %s%s" % ("✅" if ok else "❌", name, (" — %s" % (detail,)) if (detail != "" and not ok) else ""))

    html = ("<tr> <td class='B6'>&nbsp;&nbsp;2020 Apr-20 to Apr-24</td> <td class='B3'>-37.63</td> <td class='B3'>10.01</td> "
            "<td class='B3'>13.78</td> <td class='B3'>16.50</td> <td class='B3'>16.94</td> </tr>"
            "<tr> <td class='B6'>&nbsp;&nbsp;2019 Dec-30 to Jan- 3</td> <td class='B3'>61.68</td> <td class='B3'>61.06</td> "
            "<td class='B3'></td> <td class='B3'>61.18</td> <td class='B3'>63.05</td> </tr>")
    s = parse_eia_weekly_html(html)
    check("EIA 解析:負值、空格(假日)、跨年週", len(s) == 9 and s[pd.Timestamp("2020-04-20")] == -37.63 and s[pd.Timestamp("2020-01-02")] == 61.18
          and pd.Timestamp("2020-01-01") not in s.index and s[pd.Timestamp("2019-12-31")] == 61.06, s.to_dict())
    try:
        parse_eia_weekly_html(html.replace("Apr-20 to", "Apr-21 to"))
        check("EIA 解析:列首日不是週一 → fail-loud", False)
    except RuntimeError:
        check("EIA 解析:列首日不是週一 → fail-loud", True)
    try:
        parse_eia_weekly_html("<html>no table</html>")
        check("EIA 解析:一列都沒有 → fail-loud", False)
    except RuntimeError:
        check("EIA 解析:一列都沒有 → fail-loud", True)
    fr = parse_fred_csv("observation_date,DFII10\n2003-01-02,2.43\n2003-01-03,.\n2003-01-06,\n2003-01-07,2.42\n")
    check("FRED 解析:缺值('.' / 空)丟掉", len(fr) == 2 and fr.iloc[-1] == 2.42)

    hol20 = standard_holidays("2020-01-01", "2020-12-31")
    check("例行假日:2020 含耶穌受難日 04-10、陣亡將士日 05-25、感恩節 11-26;1997 不含 MLK、1998 起含",
          {pd.Timestamp("2020-04-10"), pd.Timestamp("2020-05-25"), pd.Timestamp("2020-11-26")} <= hol20
          and pd.Timestamp("1997-01-20") not in standard_holidays("1997-01-01", "1997-12-31")
          and pd.Timestamp("1998-01-19") in standard_holidays("1998-01-01", "1998-12-31"))
    check("到期日:2020-02-20(25 日是營業日)、2020-04-21(25 日週六;負油價那天 04-20 不是)、2020-05-19(25 日假日)",
          [str(rule_expiry(2020, m, hol20))[:10] for m in (2, 4, 5)] == ["2020-02-20", "2020-04-21", "2020-05-19"])

    idx_true = _biz_days("2009-01-02", "2014-12-31")
    rr_true = _true_roll_rows(idx_true)
    rng = np.random.default_rng(2)
    spot = 80.0 * np.cumprod(1.0 + rng.normal(0, 0.015, len(idx_true)))
    full = _syn_curve(idx_true, rr_true, spot, 0.02, curv=0.004)
    idx_f = full.index
    rr_f = _true_roll_rows(idx_f)
    rows0, det0 = choose_roll_rows(full)
    check("換月日曆:資料完整時三份日曆一致,且等於真實換月列", rows0 == rr_f and all(d["how"] == "agree" for d in det0), (len(rows0), len(rr_f)))
    k = 20
    gap_day = idx_f[rr_f[k] + 1]
    holed = full.drop(gap_day)
    rows1, det1 = choose_roll_rows(holed)
    true1 = [int(holed.index.get_loc(idx_f[r])) for r in rr_f]
    d1 = [d for d in det1 if d["how"] != "agree"]
    check("換月日曆:EIA 漏一個營業日 → 把列當日曆(c0)會早一列,採用的換月列仍正確", rows1 == true1 and len(d1) == 1 and d1[0]["c0"] != d1[0]["pick"], d1)
    rows_c0, _ = choose_roll_rows(holed, calendar="c0")
    check("換月日曆:calendar='c0' 只用 EIA 列(供敏感度比較)→ 那個月早一列", rows_c0 != true1 and sum(a != b for a, b in zip(rows_c0, true1)) == 1)
    tg = [d for d in idx_f if d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29 and d.year == 2012][0]
    holed2 = full.drop(tg)
    rows2, det2 = choose_roll_rows(holed2)
    true2 = [int(holed2.index.get_loc(idx_f[r])) for r in rr_f]
    d2 = [d for d in det2 if d["month"] == "2012-11"]
    check("換月日曆:連假前後缺列(實際有開)→ c1 與 c2 不同,依遠月報價連續性選對", rows2 == true2 and d2 and d2[0]["how"] in ("data", "majority") and d2[0]["c1"] != d2[0]["c2"], d2)
    filler_day = pd.Timestamp("2012-11-22")
    prev = full.loc[:filler_day].iloc[-1]
    with_fill = pd.concat([full, pd.DataFrame([prev.values], columns=full.columns, index=[filler_day])]).sort_index()
    dedup, dropped = drop_filler_rows(with_fill)
    check("假日補列:與前一列四個價格全同 → 丟掉", dropped == ["2012-11-22"] and dedup.index.equals(full.index))
    lFt = _log_prices(full)
    sc_roll = [continuity_score(lFt, r) for r in rr_f[2:]]
    sc_prev = [continuity_score(lFt, r - 1) for r in rr_f[2:]]
    check("continuity_score:換月列 > 0、前一列 < 0(曲線有曲度)", min(sc_roll) > 0 and max(sc_prev) < 0, (min(sc_roll), max(sc_prev)))
    typo = full.copy()
    typo.iloc[100, 3] = typo.iloc[100, 3] * 0.8
    check("合約 4 打錯字(差 15% 以上)→ 不當證據", np.isnan(_log_prices(typo)[100, 3]))
    v_ok = validate_rolls(full, rr_f)
    shifted = full.copy()
    shifted[["F1", "F2", "F3", "F4"]] = full[["F1", "F2", "F3", "F4"]].shift(1)
    v_bad = validate_rolls(shifted.dropna(), [r - 1 for r in rr_f[1:]])
    check("整體錯位核對:正確 → 位移 0 明顯最高;資料整體錯一列 → 不通過", rolls_ok(v_ok) and not rolls_ok(v_bad), (v_ok, v_bad))

    b = 0.02
    flat_spot = np.full(len(idx_true), 80.0)
    dfc = _syn_curve(idx_true, rr_true, flat_spot, b)
    rr_c = _true_roll_rows(dfc.index)
    oil, meta = build_oil_series(dfc, rr_c)
    r = oil["ret"].values[1:]
    check("展期報酬:現貨不動、逆價差 2% / 月 → 每天都賺 exp(b/21) − 1,換月列與換倉列沒有跳空",
          np.allclose(r, math.exp(b / 21.0) - 1.0, atol=1e-12) and meta["flat_rows"] == 0 and meta["switch_delayed_rows"] == 0, (float(r.min()), float(r.max())))
    naive = dfc["F1"].pct_change().values[1:]
    check("對照:直接用近月價格算報酬會在換月列出現假的下跳", naive.min() < -0.015 and r.min() > 0)
    gaps = np.diff(np.array(rr_c))
    check("slope:ln(持有 / 下一個) × 12 ≈ 12b × (到期間隔 / 21)", np.nanmin(oil["slope"].values) > 12 * b * gaps.min() / 21 - 1e-9
          and np.nanmax(oil["slope"].values) < 12 * b * gaps.max() / 21 + 1e-9)
    check("hold2:舊近月最後一列與之前 5 列(共 6 列)持有次近月", int(oil["hold2"].sum()) == 6 * len([x for x in rr_c if x >= 6]))
    dfr = _syn_curve(idx_true, rr_true, spot, 0.015, curv=0.003)
    rr_r = _true_roll_rows(dfr.index)
    o_r, _ = build_oil_series(dfr, rr_r)
    n_r = len(dfr)
    is_roll = np.zeros(n_r, bool)
    is_roll[rr_r] = True
    mm = np.cumsum(is_roll)
    held = mm.copy()
    for x in rr_r:
        held[max(0, x - 6):x] += 1
    Fm = dfr.values
    expl = np.full(n_r, np.nan)
    for t in range(1, n_r):
        c = held[t - 1]
        expl[t] = Fm[t, c - mm[t]] / Fm[t - 1, c - mm[t - 1]] - 1.0
    check("展期報酬 = 明確合約帳(隨機現貨、有曲度;逐列一致)", np.allclose(o_r["ret"].values[1:], expl[1:], atol=1e-12))
    miss = dfc.copy()
    e1 = rr_c[7] - 1
    miss.iloc[e1 - 2, 1] = np.nan
    miss.iloc[e1 + 6, 0] = np.nan
    om, _ = build_oil_series(miss, rr_c)
    rm = om["ret"].values[1:]
    check("EIA 零星缺值:當日報酬 0、下次有報價時補回,累積報酬不變", abs(np.prod(1.0 + rm) - np.prod(1.0 + r)) < 1e-9 and rm[e1 - 3] == 0.0 and rm[e1 + 5] == 0.0)
    sw = dfr.copy()
    sw.iloc[rr_r[9] - 6, 1] = np.nan
    o_sw, m_sw = build_oil_series(sw, rr_r)
    held2 = held.copy()
    held2[rr_r[9] - 6] -= 1
    expl2 = np.full(n_r, np.nan)
    Fs = sw.values
    for t in range(1, n_r):
        c = held2[t - 1]
        expl2[t] = Fs[t, c - mm[t]] / Fs[t - 1, c - mm[t - 1]] - 1.0
    check("換倉當列次近月缺報價 → 順延一列(不用舊報價進場、當日漲跌不重複計)", m_sw["switch_delayed_rows"] == 1
          and np.allclose(o_sw["ret"].values[1:], expl2[1:], atol=1e-12, equal_nan=True), m_sw)
    neg = dfc.copy()
    neg.iloc[rr_c[10] - 2, 0] = -37.63
    on, _ = build_oil_series(neg, rr_c)
    check("近月負價(到期前一列):持有的是次近月,報酬不受影響", np.allclose(on["ret"].values[1:], r, atol=1e-12))
    gone = dfc.copy()
    gone.iloc[300:320, :] = np.nan
    og, mg = build_oil_series(gone, rr_c)
    check("連續多列全無報價:slope 記 NaN(過期超過 5 列不用)、期間報酬 0", mg["slope_nan_rows"] > 0 and np.all(og["ret"].values[301:320] == 0.0))

    sl = np.array([0.1, -0.2, np.nan, 0.3, 0.0])
    check("oil_indicator:門檻 0;long_flat 0 / 1、long_short −1 / 1、NaN 保留", np.array_equal(np.nan_to_num(oil_indicator(sl, "long_flat", "zero"), nan=9), [1, 0, 9, 1, 0])
          and np.array_equal(np.nan_to_num(oil_indicator(sl, "long_short", "zero"), nan=9), [1, -1, 9, 1, -1]))
    x = np.arange(400, dtype=float)
    med = rolling_median_prev(x, win=300, min_periods=252)
    check("rolling_median_prev:不含當根、前面不足 252 根 → NaN", np.isnan(med[:252]).all() and abs(med[252] - np.median(x[:252])) < 1e-9
          and abs(med[399] - np.median(x[99:399])) < 1e-9)
    ind_m = oil_indicator(x, "long_flat", "median5y")
    check("oil_indicator:門檻 = 過去中位數(遞增序列 → 有門檻後恆為 1)", np.isnan(ind_m[:252]).all() and (ind_m[252:] == 1).all())
    fs = pd.Series([2.0, 1.5, 1.0], index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]))
    la = lagged_asof(np.array(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"], dtype="datetime64[D]"), fs)
    check("lagged_asof:只用「日期嚴格早於當日」的最後一筆(公布延遲)", np.isnan(la[0]) and la[1] == 2.0 and la[2] == 1.5 and la[3] == 1.0)
    ry = np.array([2.0, 2.1, 1.9, 1.8, 2.2])
    gi = gold_indicator(ry, "long_short", 2)
    check("gold_indicator:實質利率 L 日變化 < 0 → 1,否則 0 / −1", np.isnan(gi[:2]).all() and gi[2] == 1 and gi[3] == 1 and gi[4] == -1
          and gold_indicator(ry, "long_flat", 2)[4] == 0)
    pos = make_position(np.array([np.nan, 1, 1, 0, 1, 1]), 3)
    check("make_position:R 日平均、視窗內有 NaN → NaN", np.isnan(pos[:3]).all() and abs(pos[3] - 2 / 3) < 1e-12 and abs(pos[5] - 2 / 3) < 1e-12)

    p = np.array([np.nan, 1.0, 1.0, 0.0, 0.5])
    rr = np.array([0.0, 0.01, 0.02, -0.03, 0.04])
    sr = strategy_returns(p, rr, cost=0.001)
    check("strategy_returns:pos[t] 吃 r[t+1];成本 = 費率 × |部位變化|", sr["start"] == 1 and np.allclose(sr["gross"], [0.02, -0.03, 0.0])
          and np.allclose(sr["cost"], [0.001, 0.0, 0.001]) and np.allclose(sr["net"], [0.019, -0.03, -0.001]))
    dts = np.array(["2006-12-28", "2006-12-29", "2007-01-02", "2007-01-03", "2011-12-30", "2012-01-03"], dtype="datetime64[D]")
    bid = block_ids(dts)
    check("block_ids:曆年 5 年一段、2007 是一段的開頭", bid.tolist() == [0, 0, 1, 1, 1, 2])
    pp = np.array([1.0, 0.0, 1.0, 0.0, 0.5, 0.2])
    check("block_demean:各段自己去平均", np.allclose(block_demean(pp, bid), [0.5, -0.5, 0.5, -0.5, 0.0, 0.0]))
    check("half_split:取最接近中點的區塊邊界", half_split(bid) == 2 and half_split(np.zeros(10, dtype=int)) == 5)
    n_h = 1260
    dd = np.concatenate([np.arange(np.datetime64("2002-01-01"), np.datetime64("2002-01-01") + n_h), np.arange(np.datetime64("2007-01-01"), np.datetime64("2007-01-01") + n_h)])
    pos2 = np.concatenate([np.full(n_h, 0.2), np.full(n_h, 0.9)])
    ret2 = np.concatenate([np.full(n_h, -0.10 / 252), np.full(n_h, 0.15 / 252)])
    ts2 = timing_series(pos2, ret2, np.zeros(2 * n_h), block_ids(dd))
    te_full2 = (pos2 - pos2.mean()) * ret2
    check("時機序列:部位只在年代之間不同 → 區塊內時機超額 = 0(對全期平均則被算成正的)", np.allclose(ts2, 0.0) and te_full2.mean() > 0)

    rng = np.random.default_rng(4)
    n = 3000
    rets = rng.normal(0.0004, 0.02, n)
    ind = (np.sin(np.arange(n) / 30.0) > 0).astype(float)
    sr = strategy_returns(make_position(ind, 21), rets, cost=COST)
    nn = len(sr["pos"])
    bid3 = block_ids(pd.bdate_range("2000-01-03", periods=nn).values.astype("datetime64[D]"))
    offs = draw_offsets(np.random.default_rng(1).random(400), nn)
    check("draw_offsets:位移落在 [1, n − 1](任何非零位移)", offs.min() >= 1 and offs.max() <= nn - 1 and draw_offsets([0.0, 0.999999], 100).tolist() == [1, 99])
    nt = shift_null(sr["pos"], sr["r"], COST, offs, bid3)
    t_real = nw_t(timing_series(sr["pos"], sr["r"], sr["cost"], bid3))
    check("shift_null:沒有優勢的訊號 → 真實 t 落在 null 分布內;null 以 0 附近為中心(區塊內去平均後不含持有報酬)",
          abs((t_real - nt.mean()) / nt.std(ddof=1)) < 2.5 and abs(nt.mean()) < 0.5, (t_real, nt.mean(), nt.std()))
    k0 = int(offs[0])
    direct = nw_t(block_demean(np.roll(sr["pos"], k0), bid3) * sr["r"] - COST * np.roll(np.abs(sr["pos"] - np.roll(sr["pos"], 1)), k0))
    check("shift_null:與逐步直接計算一致", abs(nt[0] - direct) < 1e-12)
    try:
        draw_offsets([0.5], 3)
        check("draw_offsets:樣本太短 → fail-loud", False)
    except RuntimeError:
        check("draw_offsets:樣本太短 → fail-loud", True)

    peek = np.concatenate([(rets[1:] > 0).astype(float), [np.nan]])
    srp = strategy_returns(make_position(peek, 1), rets, cost=0.0)
    srn = strategy_returns(make_position((rets > 0).astype(float), 1), rets, cost=0.0)
    b_p = block_ids(pd.bdate_range("2000-01-03", periods=len(srp["pos"])).values.astype("datetime64[D]"))
    b_n = block_ids(pd.bdate_range("2000-01-03", periods=len(srn["pos"])).values.astype("datetime64[D]"))
    check("時間對齊:指標 = 明天漲跌(偷看)→ t 極大;指標 = 今天漲跌 → 無優勢",
          nw_t(timing_series(srp["pos"], srp["r"], srp["cost"], b_p)) > 20 and abs(nw_t(timing_series(srn["pos"], srn["r"], srn["cost"], b_n))) < 3.5)

    idx3 = _biz_days("1990-01-02", "2019-12-31")
    rr3 = _true_roll_rows(idx3)
    rng = np.random.default_rng(6)
    bser = 0.012 * np.sign(np.sin(np.arange(len(idx3)) / 180.0)) + 0.002
    drift = np.where(bser > 0, 0.0009, -0.0006)
    spot3 = 60.0 * np.cumprod(1.0 + drift + rng.normal(0, 0.012, len(idx3)))
    oil_df = _syn_curve(idx3, rr3, spot3, bser, curv=0.003)
    gd = _biz_days("2005-01-03", "2019-12-31")
    rng = np.random.default_rng(8)
    ry_true = 1.0 + np.cumsum(rng.normal(0, 0.03, len(gd)))
    gold_px = 100.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.01, len(gd)))
    with tempfile.TemporaryDirectory() as tdir:
        cache = os.path.join(tdir, "cache")
        os.makedirs(cache)
        o2 = oil_df.copy()
        o2.index.name = "date"
        _atomic_write_df(os.path.join(cache, "eia_wti_futures.csv"), o2, index=True)
        _atomic_write_df(os.path.join(cache, "yahoo_GLD.csv"), pd.DataFrame(dict(date=gd, close=gold_px)))
        _atomic_write_df(os.path.join(cache, "fred_DFII10.csv"), pd.DataFrame(dict(date=gd, value=ry_true)))
        out = os.path.join(tdir, "out")
        ctx = run(out, 200, 777, cache=cache, log=lambda *a: None)
        fo, fg = ctx["fam"]["oil_curve"], ctx["fam"]["gold_real_yield"]
        check("植入效應(區塊內有輪替):oil_curve 通過、gold_real_yield(純隨機)不通過", fo["pass_prereg"] and not fg["pass_prereg"], (fo, fg))
        st = ctx["states"]["oil_curve"]
        check("狀態表:逆價差時隔日報酬年化 > 正價差時", st["on"]["ann"] > st["off"]["ann"] and abs(st["on"]["share"] + st["off"]["share"] - 1) < 1e-9)
        rep = open(os.path.join(out, "report.md"), encoding="utf-8").read()
        check("端到端:報告 / results.json / null.json 寫出;非正式設定有標示;機制核對缺資料時標示略過;有日曆敏感度表",
              all(os.path.exists(os.path.join(out, x)) for x in ("report.md", "results.json", "null.json"))
              and "家族判定" in rep and "資料不足" in rep and "不是預先登記的正式設定" in rep and "換月日曆的敏感度" in rep and not ctx["prereg_run"])
        ctx2 = run(out, 200, 777, report_only=True, cache=cache, log=lambda *a: None)
        check("--report-only:沿用 null、判定一致", ctx2["fam"]["oil_curve"]["z"] == fo["z"])
        try:
            run(out, 201, 777, report_only=True, cache=cache, log=lambda *a: None)
            check("--report-only:指紋不符 → 拒絕", False)
        except RuntimeError:
            check("--report-only:指紋不符 → 拒絕", True)
        bad = o2.copy()
        bad[["F1", "F2", "F3", "F4"]] = o2[["F1", "F2", "F3", "F4"]].shift(2)
        _atomic_write_df(os.path.join(cache, "eia_wti_futures.csv"), bad.dropna(), index=True)
        try:
            run(out, 50, 777, cache=cache, log=lambda *a: None)
            check("資料整體錯位 → 主流程 fail-loud", False)
        except RuntimeError:
            check("資料整體錯位 → 主流程 fail-loud", True)
    idx4 = _biz_days("1990-01-02", "2019-12-31")
    rr4 = _true_roll_rows(idx4)
    rng = np.random.default_rng(12)
    half = int(idx4.searchsorted(pd.Timestamp("2007-01-01")))
    b4 = np.where(np.arange(len(idx4)) < half, 0.012, -0.010)
    dr4 = np.where(np.arange(len(idx4)) < half, 0.0006, -0.0003)
    spot4 = 60.0 * np.cumprod(1.0 + dr4 + rng.normal(0, 0.012, len(idx4)))
    df4 = _syn_curve(idx4, rr4, spot4, b4, curv=0.003)
    o4, _ = build_oil_series(df4, _true_roll_rows(df4.index))
    real4 = evaluate_oil(o4, df4.index.values.astype("datetime64[D]"), grid=[FAMILIES["oil_curve"]["primary"]])
    r4 = real4[cfg_id("oil_curve", FAMILIES["oil_curve"]["primary"])]
    nt4 = null_for(r4, np.random.default_rng(3).random(300))
    z4 = (r4["t_timing"] - nt4.mean()) / nt4.std(ddof=1)
    check("一次性年代轉換:對全期平均的時機超額為正,但區塊內時機的 z 不顯著(這種巧合不再過閘)", r4["te_fullmean_ann"] > 0.01 and z4 < 1.9, (r4["te_fullmean_ann"], z4))

    rng = np.random.default_rng(9)
    ids = [cfg_id(f, g) for f, sp in FAMILIES.items() for g in sp["grid"]]
    nullT = {i: rng.normal(0.0, 1.0, 500).tolist() for i in ids}
    base = dict(active=True, t_timing=3.5, te_ann=0.05, te_half1=0.03, te_half2=0.02, te_postpub=0.02)

    def fam_with(**over):
        rb = {i: dict(base) for i in ids}
        rb[cfg_id("oil_curve", FAMILIES["oil_curve"]["primary"])].update(over)
        return judge(rb, nullT)[0]["oil_curve"]
    check("judge:全部條件成立 → 通過", fam_with()["pass_prereg"])
    check("judge:z 不過門檻 → 不通過", not fam_with(t_timing=1.5)["pass_prereg"])
    check("judge:時機超額任一半 ≤ 0 → 不通過", not fam_with(te_half1=-0.01)["pass_prereg"] and not fam_with(te_ann=0.0)["pass_prereg"])
    check("judge:發表後時機超額 ≤ 0 或缺 → 不通過", not fam_with(te_postpub=-0.01)["pass_prereg"] and not fam_with(te_postpub=None)["pass_prereg"])
    rb = {i: dict(base) for i in ids}
    for g in FAMILIES["oil_curve"]["grid"][5:]:
        rb[cfg_id("oil_curve", g)]["t_timing"] = -1.0
    jf = judge(rb, nullT)[0]["oil_curve"]
    check("judge:8 組只有 5 組 z > 0 → 不通過", jf["grid_pos"] == 5 and not jf["pass_prereg"])
    thr2 = judge({i: dict(base) for i in ids}, nullT)[1]
    check("主閘門檻:兩家族取最大後的 p95 介於 1.7 與 2.6", 1.7 < thr2 < 2.6, thr2)
    fp0 = dict(PREREG["data"])
    check("is_prereg:次數 / 種子 / 資料指紋任一不同 → 否", is_prereg(fp0, 1000, 777) and not is_prereg(fp0, 999, 777) and not is_prereg(fp0, 1000, 778)
          and not is_prereg(dict(fp0, **{"yahoo_GLD.csv": "x"}), 1000, 777))
    check("fingerprint:含程式本身的雜湊(改程式就不能沿用舊 null)", len(source_hash()) == 64
          and fingerprint(fp0, 1000, 777) != fingerprint(fp0, 1000, 778))

    days = np.arange(20550, 20550 + 120)
    dts2 = pd.to_datetime(days * 86400, unit="s")
    is_wd = dts2.dayofweek < 5
    far_px = 70.0 * np.cumprod(1.0 + np.where(is_wd, 0.001, 0.0))
    roll_every = 30
    gap = 0.02
    front_px = far_px * (1.0 + gap * (roll_every - (np.arange(120) % roll_every)) / roll_every)
    kl = pd.DataFrame(dict(open_time=days * crypto_panel.DAY_MS, open=front_px, high=front_px, low=front_px, close=front_px,
                           volume=1.0, close_time=days * crypto_panel.DAY_MS + crypto_panel.DAY_MS - 1, quote_volume=1.0))
    fund = pd.DataFrame(dict(fundingTime=np.repeat(days, 3) * crypto_panel.DAY_MS + np.tile([8, 16, 24], 120) * crypto_panel.HOUR_MS,
                             fundingRate=-gap / roll_every / 3.0))

    def mk(px):
        return pd.DataFrame(dict(date=dts2[is_wd], close=px[is_wd]))
    mech = perp_mechanism(kl, fund, mk(front_px), mk(far_px * 1.01), mk(far_px))
    check("機制核對:資金費為負 → 多方收到的為正;年化 ≈ 價差年化", mech is not None and mech["fund_received"] > 0
          and abs(mech["fund_ann_received"] - gap / roll_every * 365) < 0.02, mech)
    check("機制核對:永續價格比 = 1、資料不足 → None", abs(mech["ratio_median"] - 1) < 1e-9 and perp_mechanism(kl.iloc[:10], fund, mk(front_px), mk(far_px), mk(far_px)) is None
          and perp_mechanism(None, fund, None, None, None) is None)

    ok = all(res)
    print("fundamental_lab: %d/%d 通過" % (sum(res), len(res)))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="TradFi 基本面實驗室(B 軌)")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--null-runs", type=int, default=PREREG["n_runs"])
    ap.add_argument("--seed", type=int, default=PREREG["seed"])
    ap.add_argument("--out-dir", default=os.path.join(HERE, "research_out", "fundamental_lab"))
    ap.add_argument("--cache-dir", default=CACHE)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--validate", action="store_true", help="只做資料核對(換月日曆),不算策略")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if selftest() else 1
    if a.fetch:
        run_fetch(cache=a.cache_dir)
        return 0
    if a.validate:
        po = prepare_oil(a.cache_dir)
        v = validate_rolls(po["raw"], po["rows"])
        how = {}
        for x in po["detail"]:
            how[x["how"]] = how.get(x["how"], 0) + 1
        print("交易日 %d(%s ~ %s);假日補列丟掉 %d 列;換月 %d 個月:%s" % (
            len(po["raw"]), str(po["raw"].index[0])[:10], str(po["raw"].index[-1])[:10], len(po["filler"]), len(po["rows"]), how))
        for x in po["detail"]:
            if x["how"] != "agree":
                print("  %s  %-8s 採用 %s(c0 %s / c1 %s / c2 %s)" % (x["month"], x["how"], x["pick"], x["c0"], x["c1"], x["c2"]))
        print("整體錯位核對(位移: 成立比例):%s → %s" % ({k: round(x, 3) for k, x in v.items()}, "OK" if rolls_ok(v) else "對不上"))
        print("報酬建構:%s" % po["meta"])
        return 0 if rolls_ok(v) else 1
    run(a.out_dir, a.null_runs, a.seed, report_only=a.report_only, cache=a.cache_dir)
    print("報告:%s" % os.path.join(a.out_dir, "report.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
