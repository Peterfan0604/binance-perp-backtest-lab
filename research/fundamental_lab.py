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

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import crypto_panel

CACHE = os.path.join(HERE, "spot_cache", "fundamental")
ANN = 252
COST = 0.0007
NW_LAG = 21
MIN_SHIFT = 252
ROLL_LEAD = 5
MEDIAN_WIN = 1260
MEDIAN_MIN = 252
OIL_POSTPUB = "2007-01-01"
METHOD_VERSION = "fundamental_lab-1"
EIA_URL = "https://www.eia.gov/dnav/pet/hist/RCLC%dD.htm"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
YAHOO_TICKERS = ["GLD", "CL=F", "CLX26.NYM", "CLZ26.NYM"]
PERP_SYMBOLS = ["CLUSDT"]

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


def expiry_indices(dates):
    dates = np.asarray(dates, dtype="datetime64[D]")
    out = []
    if not len(dates):
        return out
    m0, m1 = dates[0].astype("datetime64[M]"), dates[-1].astype("datetime64[M]")
    for m in np.arange(m0, m1 + 1):
        d25 = m.astype("datetime64[D]") + 24
        if d25 > dates[-1]:
            continue
        i = int(np.searchsorted(dates, d25))
        e = (i - 3) if (i < len(dates) and dates[i] == d25) else (i - 4)
        if e >= 0 and dates[e].astype("datetime64[M]") == m:
            out.append(e)
    return out


def build_oil_series(df, roll_lead=ROLL_LEAD, max_stale=5):
    dates = df.index.values.astype("datetime64[D]")
    n = len(dates)
    F = df[["F1", "F2", "F3", "F4"]].values.astype(float)
    E = expiry_indices(dates)
    Ea = np.array(E, dtype=int)
    is_exp = np.zeros(n, dtype=bool)
    hold2 = np.zeros(n, dtype=bool)
    for e in E:
        is_exp[e] = True
        hold2[max(0, e - int(roll_lead)):e + 1] = True
    m = np.searchsorted(Ea, np.arange(n), side="left")
    held = m + hold2.astype(int)
    last_px, last_t = {}, {}
    ret = np.full(n, np.nan)
    slope = np.full(n, np.nan)
    stale = np.zeros(n, dtype=int)
    for t in range(n):
        c_prev = int(held[t - 1]) if t > 0 else None
        p0 = last_px.get(c_prev) if t > 0 else None
        s0 = (t - 1 - last_t[c_prev]) if (t > 0 and c_prev in last_t) else None
        for k in range(4):
            v = F[t, k]
            if np.isfinite(v):
                last_px[int(m[t]) + k] = v
                last_t[int(m[t]) + k] = t
        if t > 0 and p0 is not None and p0 > 0 and s0 is not None and s0 <= max_stale:
            ret[t] = last_px[c_prev] / p0 - 1.0
        h = int(held[t])
        ph, pn = last_px.get(h), last_px.get(h + 1)
        if ph is not None and pn is not None and ph > 0 and pn > 0:
            st = max(t - last_t[h], t - last_t[h + 1])
            stale[t] = st
            if st <= max_stale:
                slope[t] = math.log(ph / pn) * 12.0
    return pd.DataFrame(dict(ret=ret, slope=slope, hold2=hold2, is_exp=is_exp, stale=stale), index=df.index)


def validate_rolls(df, offsets=(-2, -1, 0, 1, 2)):
    dates = df.index.values.astype("datetime64[D]")
    F1, F2, F3 = (df[c].values.astype(float) for c in ("F1", "F2", "F3"))
    E = expiry_indices(dates)
    out = {}
    for off in offsets:
        hit = tot = 0
        for e in E:
            t = e + 1 + off
            if t < 1 or t >= len(dates):
                continue
            v = [F1[t], F1[t - 1], F2[t], F2[t - 1], F3[t - 1]]
            if not all(np.isfinite(v)) or min(v) <= 0:
                continue
            d_roll = abs(F1[t] / F2[t - 1] - F2[t] / F3[t - 1])
            d_stay = abs(F1[t] / F1[t - 1] - F2[t] / F2[t - 1])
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


def timing_excess(pos, r, cost_series, pbar=None):
    pbar = float(np.mean(pos)) if pbar is None else float(pbar)
    return (pos - pbar) * r - cost_series


def shift_null(pos, r, cost, offsets, lag=NW_LAG):
    n = len(pos)
    turn = np.abs(pos - np.roll(pos, 1))
    out = np.empty(len(offsets))
    for i, k in enumerate(offsets):
        k = int(k) % n
        net = np.roll(pos, k) * r - cost * np.roll(turn, k)
        out[i] = nw_t(net, lag=lag)
    return out


def draw_offsets(rng, n, n_runs, min_shift=MIN_SHIFT):
    if n <= 2 * min_shift + 1:
        raise RuntimeError("樣本太短(%d 格),無法做 ≥ %d 格的循環平移" % (n, min_shift))
    return rng.integers(min_shift, n - min_shift, size=int(n_runs))


def evaluate(family, g, dates, r, ind_fn, cost=COST, postpub=None):
    ind = ind_fn(g)
    pos = make_position(ind, g["R"])
    sr = strategy_returns(pos, r, cost=cost)
    cid = cfg_id(family, g)
    prim = (g == FAMILIES[family]["primary"])
    if sr is None or len(sr["net"]) < 3 * MIN_SHIFT:
        return dict(id=cid, family=family, params=g, primary=prim, active=False)
    net, p, rr = sr["net"], sr["pos"], sr["r"]
    n = len(net)
    d_next = np.asarray(dates)[sr["start"] + 1:]
    te = timing_excess(p, rr, sr["cost"])
    h = n // 2
    out = dict(
        id=cid, family=family, params=g, primary=prim, active=True, n_days=n,
        first_day=str(d_next[0])[:10], last_day=str(d_next[-1])[:10],
        ann_ret=float(net.mean() * ANN), ann_vol=float(net.std(ddof=1) * math.sqrt(ANN)),
        sharpe=float(net.mean() / net.std(ddof=1) * math.sqrt(ANN)) if net.std(ddof=1) > 0 else 0.0,
        t_net=nw_t(net), maxdd=max_drawdown(net), avg_pos=float(p.mean()), avg_abs_pos=float(np.abs(p).mean()),
        turnover_per_year=float(sr["turn"].mean() * ANN), ann_cost=float(sr["cost"].mean() * ANN),
        bh_ann=float(rr.mean() * ANN), bh_vol=float(rr.std(ddof=1) * math.sqrt(ANN)), bh_t=nw_t(rr), bh_maxdd=max_drawdown(rr),
        te_ann=float(te.mean() * ANN), te_t=nw_t(te), te_half1=float(te[:h].mean() * ANN), te_half2=float(te[h:].mean() * ANN),
        half1_ann=float(net[:h].mean() * ANN), half2_ann=float(net[h:].mean() * ANN))
    if postpub is not None:
        m = d_next >= np.datetime64(postpub)
        out["te_postpub"] = float(te[m].mean() * ANN) if m.sum() > 252 else None
        out["net_postpub"] = float(net[m].mean() * ANN) if m.sum() > 252 else None
        out["bh_postpub"] = float(rr[m].mean() * ANN) if m.sum() > 252 else None
        out["postpub_from"] = str(postpub)
    else:
        out["te_postpub"] = out["te_half2"]
        out["net_postpub"] = out["half2_ann"]
        out["bh_postpub"] = float(rr[h:].mean() * ANN)
        out["postpub_from"] = str(d_next[h])[:10]
    dec = {}
    yrs = d_next.astype("datetime64[Y]").astype(int) + 1970
    for d0 in sorted(set((yrs // 10 * 10).tolist())):
        m = (yrs // 10 * 10) == d0
        if m.sum() > 60:
            dec["%ds" % d0] = dict(n=int(m.sum()), net=float(net[m].mean() * ANN), bh=float(rr[m].mean() * ANN),
                                   te=float(te[m].mean() * ANN), avg_pos=float(p[m].mean()))
    out["decades"] = dec
    out["_sr"] = sr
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
            zs[i] = ((ri["t_net"] - stats[i]["mean"]) / stats[i]["sd"]) if (ri.get("active") and stats[i]["sd"] > 0) else None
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


def fingerprint(data_fp, n_runs, seed):
    blob = json.dumps(dict(method=METHOD_VERSION, data=data_fp, n_runs=int(n_runs), seed=int(seed), cost=COST, nw_lag=NW_LAG,
                           min_shift=MIN_SHIFT, roll_lead=ROLL_LEAD, grid={f: s["grid"] for f, s in FAMILIES.items()}),
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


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


def _pct(x, d=1):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else ("%+.*f%%" % (d, 100.0 * x))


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
    L.append("產生時間 %s;預先登記:`docs/G1提案_幣圈橫截面與TradFi基本面_預先登記_2026-09-30.md`。" % ctx["generated_utc"])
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
        L.append("- `%s`(%s;%s):策略年化 %s(單純持有 %s),時機超額年化 %s(t %.2f),z %.2f → %s" % (
            f, FAMILIES[f]["label"], _param_str(f, r["params"]), _pct(r["ann_ret"]), _pct(r["bh_ann"]), _pct(r["te_ann"]), r["te_t"], j["z"],
            "**通過**" if j["pass_prereg"] else "未通過"))
    L.append("")
    L.append("## 資料")
    L.append("")
    o, g = ctx["oil_meta"], ctx["gold_meta"]
    L.append("- 原油:EIA WTI 期貨合約 1~4 日結算價,%s ~ %s,%d 個交易日(EIA 的合約 2 自 1985 年起才有);到期日 %d 個;"
             "EIA 零星缺值以「同一合約上一次報價」沿用的有 %d 日(最久 %d 個交易日),報酬無法計算 %d 日(以 0 計)。" % (
        o["first"], o["last"], o["n"], o["n_expiry"], o["n_stale"], o["max_stale"], o["n_nan_ret"]))
    v = o["roll_validation"]
    L.append("- 換月日曆核對(規則日的下一個交易日「像換月日」的月份比例):位移 −2 / −1 / **0** / +1 / +2 = %s。" % " / ".join(
        "%.0f%%" % (100 * v[k]) if np.isfinite(v[k]) else "—" for k in ("-2", "-1", "0", "1", "2")))
    L.append("- 黃金:GLD(Yahoo 還原價)%s ~ %s,%d 個交易日;FRED DFII10 %s ~ %s(延遲 1 個交易日使用)。" % (
        g["first"], g["last"], g["n"], g["fred_first"], g["fred_last"]))
    L.append("- 成本 %.2f%% × |部位變化|;年化以 %d 個交易日計。" % (100 * COST, ANN))
    L.append("")
    L.append("## 家族判定(主參數)")
    L.append("")
    L.append("| 家族 | 主參數 | 期間 | 策略年化 | 單純持有年化 | 平均部位 | 時機超額年化(t) | 淨 t | null 平均 / 標準差 | z | 主閘 | 時機(全 / 前半 / 後半) | 格點 z > 0 | 發表後 | 通過 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f, j in fam.items():
        r = real[j["primary"]]
        if not j.get("active"):
            L.append("| `%s` | — | — | — | — | — | — | — | — | — | — | — | — | — | ❌ |" % f)
            continue
        L.append("| `%s` | %s | %s ~ %s | %s | %s | %.2f | %s(%.2f) | %.2f | %.2f / %.2f | %.2f | %s | %s(%s / %s / %s) | %s(%d / %d) | %s(%s 起 %s) | %s |" % (
            f, _param_str(f, r["params"]), r["first_day"], r["last_day"], _pct(r["ann_ret"]), _pct(r["bh_ann"]), r["avg_pos"],
            _pct(r["te_ann"]), r["te_t"], r["t_net"], j["null_mean"], j["null_sd"], j["z"], _yn(j["c1_gate"]),
            _yn(j["c2_timing"]), _pct(r["te_ann"]), _pct(r["te_half1"]), _pct(r["te_half2"]),
            _yn(j["c3_grid"]), j["grid_pos"], j["grid_n"], _yn(j["c4_postpub"]), r["postpub_from"], _pct(r.get("te_postpub")),
            _yn(j["pass_prereg"])))
    L.append("")
    L.append("讀法:「時機超額」= (部位 − 平均部位)× 報酬 − 成本,量的是「挑時間進出」比「一直持有同樣比例」多賺多少。"
             "z 把真實策略的 t 跟「同一串部位隨機平移到別的時間」的 t 相比。")
    L.append("")
    for f, j in fam.items():
        L.append("### %s:全部格點" % FAMILIES[f]["label"])
        L.append("")
        L.append("| 參數組 | 主 | 策略年化 | 波動 | Sharpe | 最大回撤 | 平均部位 | 每年換手 | 時機超額年化(t) | 發表後時機超額 | z |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for gsp in FAMILIES[f]["grid"]:
            r = real[cfg_id(f, gsp)]
            if not r.get("active"):
                L.append("| %s | %s | — | — | — | — | — | — | — | — | — |" % (_param_str(f, gsp), "★" if r["primary"] else ""))
                continue
            z = j["grid_z"].get(r["id"])
            L.append("| %s | %s | %s | %s | %.2f | %s | %.2f | %.1f | %s(%.2f) | %s | %s |" % (
                _param_str(f, gsp), "★" if r["primary"] else "", _pct(r["ann_ret"]), _pct(r["ann_vol"]), r["sharpe"], _pct(-r["maxdd"]),
                r["avg_pos"], r["turnover_per_year"], _pct(r["te_ann"]), r["te_t"], _pct(r.get("te_postpub")),
                "—" if z is None else "%.2f" % z))
        L.append("")
        r = real[j["primary"]]
        if r.get("active"):
            L.append("單純持有(同期間):年化 %s、波動 %s、t %.2f、最大回撤 %s。" % (_pct(r["bh_ann"]), _pct(r["bh_vol"]), r["bh_t"], _pct(-r["bh_maxdd"])))
            L.append("")
            L.append("| 年代 | 天數 | 策略年化 | 單純持有年化 | 時機超額年化 | 平均部位 |")
            L.append("|---|---|---|---|---|---|")
            for k, d in r["decades"].items():
                L.append("| %s | %d | %s | %s | %s | %.2f |" % (k, d["n"], _pct(d["net"]), _pct(d["bh"]), _pct(d["te"]), d["avg_pos"]))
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
    L.append("- null 是「部位序列循環平移」:在場比例、換手都跟真實策略一樣,只有時間對應被打散。偏多策略的 null 平均是正的(單純持有的報酬)。")
    L.append("- 原油報酬是期貨展期報酬(到期前 %d 個交易日換月),不含每月換月的交易成本;用永續做的話不需要自己換月,但要靠資金費傳導展期收益(見機制核對)。" % ROLL_LEAD)
    L.append("- EIA 的期貨資料止於 2024-04;之後沒有免費的完整曲線歷史。")
    L.append("- 黃金用現貨 ETF 報酬;在幣安永續做多黃金要另付資金費(近 9 個月年化約 13%),本表未扣。")
    L.append("- 單一標的、低頻訊號,檢定力低:原油年化波動約 35%,時機超額每年 5% 在 41 年資料下只對應 t ≈ 1.3。")
    L.append("- 主參數沒過但格點裡別組較好,**不算通過**。")
    L.append("")
    return "\n".join(L)


def prepare(cache=CACHE):
    oil_raw = load_oil(cache)
    first2 = oil_raw["F2"].first_valid_index()
    if first2 is None:
        raise RuntimeError("EIA 資料沒有次近月報價(fail-loud)")
    oil_raw = oil_raw[oil_raw.index >= first2]
    oil = build_oil_series(oil_raw)
    v = validate_rolls(oil_raw)
    if not rolls_ok(v):
        raise RuntimeError("換月日曆與資料對不上(位移 0 的成立比例不是明顯最高):%s — 報酬序列不可信,fail-loud" % v)
    gld, fred = load_gold(cache)
    g_dates = gld.index.values.astype("datetime64[D]")
    g_ret = np.full(len(gld), np.nan)
    g_ret[1:] = gld["close"].values[1:] / gld["close"].values[:-1] - 1.0
    ry = lagged_asof(g_dates, fred)
    return dict(oil_raw=oil_raw, oil=oil, oil_dates=oil.index.values.astype("datetime64[D]"), roll_validation=v,
                gold_dates=g_dates, gold_ret=g_ret, ry_used=ry, fred=fred, gld=gld)


def evaluate_all(prep):
    real = {}
    o = prep["oil"]
    slope, o_ret = o["slope"].values, o["ret"].values
    for g in FAMILIES["oil_curve"]["grid"]:
        r = evaluate("oil_curve", g, prep["oil_dates"], o_ret, lambda gg: oil_indicator(slope, gg["mode"], gg["thr"]), postpub=OIL_POSTPUB)
        real[r["id"]] = r
    for g in FAMILIES["gold_real_yield"]["grid"]:
        r = evaluate("gold_real_yield", g, prep["gold_dates"], prep["gold_ret"], lambda gg: gold_indicator(prep["ry_used"], gg["mode"], gg["L"]))
        real[r["id"]] = r
    return real


def run_null(real, n_runs, seed):
    rng = np.random.default_rng(int(seed))
    out = {}
    for f, spec in FAMILIES.items():
        act = [real[cfg_id(f, g)] for g in spec["grid"] if real[cfg_id(f, g)].get("active")]
        if not act:
            continue
        u = rng.random(int(n_runs))
        for r in act:
            sr = r["_sr"]
            n = len(sr["net"])
            if n <= 2 * MIN_SHIFT + 1:
                raise RuntimeError("%s 樣本太短(%d)" % (r["id"], n))
            offs = (MIN_SHIFT + np.floor(u * (n - 2 * MIN_SHIFT))).astype(int)
            out[r["id"]] = shift_null(sr["pos"], sr["r"], COST, offs).tolist()
    return out


def run(out_dir, n_runs, seed, report_only=False, cache=None, log=print):
    cache = cache or CACHE
    prep = prepare(cache)
    log("[1/3] 真實策略")
    real = evaluate_all(prep)
    fp = fingerprint(data_fingerprint(cache), n_runs, seed)
    null_path = os.path.join(out_dir, "null.json")
    if report_only:
        if not os.path.exists(null_path):
            raise RuntimeError("--report-only 但找不到 %s" % null_path)
        with open(null_path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("fingerprint") != fp:
            raise RuntimeError("null 指紋不符(資料 / 格點 / 次數 / 種子變了):不能沿用,請重跑 null")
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
    ctx = dict(
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), fam=fam, real=real, threshold=thr,
        threshold_interval=threshold_interval(zmax), n_runs=int(len(next(iter(null.values())))), seed=int(seed),
        oil_meta=dict(first=str(prep["oil_dates"][0]), last=str(prep["oil_dates"][-1]), n=int(len(o)),
                      n_expiry=int(o["is_exp"].sum()), n_nan_ret=int(np.isnan(orr[1:]).sum()),
                      n_stale=int((o["stale"].values > 0).sum()), max_stale=int(o["stale"].values.max()),
                      roll_validation={str(k): v for k, v in prep["roll_validation"].items()}),
        gold_meta=dict(first=str(prep["gold_dates"][0]), last=str(prep["gold_dates"][-1]), n=int(len(prep["gold_dates"])),
                       fred_first=str(prep["fred"].index[0])[:10], fred_last=str(prep["fred"].index[-1])[:10]),
        states=states, mechanism=load_mechanism(cache))
    _atomic_write_text(os.path.join(out_dir, "report.md"), render(ctx))
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in real.items()}
    _atomic_write_json(os.path.join(out_dir, "results.json"), dict(
        generated_utc=ctx["generated_utc"], fingerprint=fp, threshold=thr, threshold_interval=ctx["threshold_interval"],
        families=fam, configs=clean, null_stats=stats, states=states, mechanism=ctx["mechanism"],
        oil_meta=ctx["oil_meta"], gold_meta=ctx["gold_meta"], data_fingerprint=data_fingerprint(cache)))
    for f, j in fam.items():
        if j.get("active"):
            r = real[j["primary"]]
            log("  %-16s z %.2f(門檻 %.2f)時機超額 %s(t %.2f)→ %s" % (f, j["z"], thr, _pct(r["te_ann"]), r["te_t"], "通過" if j["pass_prereg"] else "未通過"))
    return ctx


def _trading_days(start, end, holidays=()):
    d = np.arange(np.datetime64(start), np.datetime64(end) + 1)
    wd = (d.astype("datetime64[D]").view("int64") + 3) % 7
    hol = set(np.datetime64(h) for h in holidays)
    return np.array([x for x, w in zip(d, wd) if w < 5 and x not in hol], dtype="datetime64[D]")


def _syn_curve(dates, spot, b_month):
    n = len(dates)
    E = expiry_indices(dates)
    b = np.broadcast_to(np.asarray(b_month, dtype=float), (n,))
    F = np.full((n, 4), np.nan)
    Ea = np.array(E)
    for t in range(n):
        nxt = Ea[Ea >= t]
        if len(nxt) < 4:
            continue
        for k in range(4):
            F[t, k] = spot[t] * math.exp(-b[t] * (nxt[k] - t) / 21.0)
    df = pd.DataFrame(F, columns=["F1", "F2", "F3", "F4"], index=pd.to_datetime(dates))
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

    hol = ["2020-01-01", "2020-01-20", "2020-02-17", "2020-04-10", "2020-05-25", "2020-07-03", "2020-09-07", "2020-11-26", "2020-12-25"]
    td = _trading_days("2020-01-02", "2020-12-31", hol)
    E = expiry_indices(td)
    exp_dates = [str(td[e]) for e in E]
    check("到期日:2020-02-20(25 日是交易日 → 往前第 3 個)", "2020-02-20" in exp_dates, exp_dates)
    check("到期日:2020-04-21(25 日週六);負油價那天 04-20 不是到期日", "2020-04-21" in exp_dates and "2020-04-20" not in exp_dates)
    check("到期日:2020-05-19(25 日是假日週一)", "2020-05-19" in exp_dates)
    check("到期日:每月一個、樣本尾端未到 25 日的月份不算", len(E) == 12 and len(expiry_indices(td[td <= np.datetime64("2020-06-20")])) == 5)

    td2 = _trading_days("2010-01-04", "2014-12-31")
    b = 0.02
    df = _syn_curve(td2, np.full(len(td2), 80.0), b)
    oil = build_oil_series(df)
    r = oil["ret"].values[1:]
    check("展期報酬:現貨不動、逆價差 2% / 月 → 每天都賺 exp(b/21) − 1,換月日與換倉日沒有跳空",
          np.allclose(r, math.exp(b / 21.0) - 1.0, atol=1e-12), (float(np.nanmin(r)), float(np.nanmax(r))))
    naive = df["F1"].pct_change().values[1:]
    check("對照:直接用近月價格算報酬會在換月日出現假的下跳", naive.min() < -0.015 and r.min() > 0)
    gaps = np.diff(np.array(expiry_indices(df.index.values.astype("datetime64[D]"))))
    check("slope:ln(持有 / 下一個) × 12 ≈ 12b × (到期間隔 / 21)", np.nanmin(oil["slope"].values) > 12 * b * gaps.min() / 21 - 1e-9
          and np.nanmax(oil["slope"].values) < 12 * b * gaps.max() / 21 + 1e-9, (float(np.nanmin(oil["slope"])), float(np.nanmax(oil["slope"]))))
    check("hold2:到期前 5 個交易日(含到期日)持有次近月", int(oil["hold2"].sum()) == int(oil["is_exp"].sum()) * 6)
    rng = np.random.default_rng(2)
    spot = 80.0 * np.cumprod(1.0 + rng.normal(0, 0.02, len(td2)))
    bvar = 0.02 + 0.015 * np.sin(np.arange(len(td2)) / 40.0)
    dfv = _syn_curve(td2, spot, bvar)
    v = validate_rolls(dfv)
    check("換月日曆核對:正確日曆 → 位移 0 明顯最高", rolls_ok(v), v)
    shifted = dfv.copy()
    shifted[["F1", "F2", "F3", "F4"]] = dfv[["F1", "F2", "F3", "F4"]].shift(1)
    v2 = validate_rolls(shifted.dropna())
    check("換月日曆核對:資料整體錯位一天 → 不通過(fail-loud 的依據)", not rolls_ok(v2), v2)
    miss = df.copy()
    e1 = expiry_indices(df.index.values.astype("datetime64[D]"))[7]
    miss.iloc[e1 - 2, 1] = np.nan
    miss.iloc[e1 + 6, 0] = np.nan
    om = build_oil_series(miss)
    rm = om["ret"].values[1:]
    check("EIA 零星缺值:當日報酬 0、隔日補回,累積報酬不變;不拿別的合約頂替",
          abs(np.prod(1.0 + rm) - np.prod(1.0 + r)) < 1e-9 and rm[e1 - 3] == 0.0 and rm[e1 + 5] == 0.0 and int((om["stale"] > 0).sum()) >= 2,
          (float(np.prod(1.0 + rm)), float(np.prod(1.0 + r))))
    gone = df.copy()
    gone.iloc[300:320, 0] = np.nan
    og = build_oil_series(gone)
    check("報價過期超過 5 個交易日 → 報酬 / slope 記 NaN(不用太舊的價格)", int(np.isnan(og["ret"].values[1:]).sum()) > 0 and int(np.isnan(og["slope"].values).sum()) > 0)
    neg = df.copy()
    e0 = expiry_indices(df.index.values.astype("datetime64[D]"))[10]
    neg.iloc[e0 - 1, 0] = -37.63
    on = build_oil_series(neg)
    check("近月負價(到期前一日):持有的是次近月,報酬不受影響", np.allclose(on["ret"].values[1:], r, atol=1e-12))

    sl = np.array([0.1, -0.2, np.nan, 0.3, 0.0])
    check("oil_indicator:門檻 0;long_flat 0 / 1、long_short −1 / 1、NaN 保留", np.array_equal(np.nan_to_num(oil_indicator(sl, "long_flat", "zero"), nan=9), [1, 0, 9, 1, 0])
          and np.array_equal(np.nan_to_num(oil_indicator(sl, "long_short", "zero"), nan=9), [1, -1, 9, 1, -1]))
    x = np.arange(400, dtype=float)
    med = rolling_median_prev(x, win=300, min_periods=252)
    check("rolling_median_prev:不含當根、前面不足 252 根 → NaN", np.isnan(med[:252]).all() and abs(med[252] - np.median(x[:252])) < 1e-9
          and abs(med[399] - np.median(x[99:399])) < 1e-9, (med[251], med[252], med[399]))
    ind_m = oil_indicator(x, "long_flat", "median5y")
    check("oil_indicator:門檻 = 過去中位數(遞增序列 → 有門檻後恆為 1)", np.isnan(ind_m[:252]).all() and (ind_m[252:] == 1).all())
    fs = pd.Series([2.0, 1.5, 1.0], index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]))
    la = lagged_asof(np.array(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"], dtype="datetime64[D]"), fs)
    check("lagged_asof:只用「日期嚴格早於當日」的最後一筆(公布延遲)", np.isnan(la[0]) and la[1] == 2.0 and la[2] == 1.5 and la[3] == 1.0, la.tolist())
    ry = np.array([2.0, 2.1, 1.9, 1.8, 2.2])
    gi = gold_indicator(ry, "long_short", 2)
    check("gold_indicator:實質利率 L 日變化 < 0 → 1,否則 0 / −1", np.isnan(gi[:2]).all() and gi[2] == 1 and gi[3] == 1 and gi[4] == -1
          and gold_indicator(ry, "long_flat", 2)[4] == 0, gi.tolist())
    pos = make_position(np.array([np.nan, 1, 1, 0, 1, 1]), 3)
    check("make_position:R 日平均、視窗內有 NaN → NaN", np.isnan(pos[:3]).all() and abs(pos[3] - 2 / 3) < 1e-12 and abs(pos[5] - 2 / 3) < 1e-12)

    p = np.array([np.nan, 1.0, 1.0, 0.0, 0.5])
    rr = np.array([0.0, 0.01, 0.02, -0.03, 0.04])
    sr = strategy_returns(p, rr, cost=0.001)
    check("strategy_returns:pos[t] 吃 r[t+1];成本 = 費率 × |部位變化|", sr["start"] == 1 and np.allclose(sr["gross"], [0.02, -0.03, 0.0])
          and np.allclose(sr["cost"], [0.001, 0.0, 0.001]) and np.allclose(sr["net"], [0.019, -0.03, -0.001]), (sr["gross"].tolist(), sr["cost"].tolist()))
    te = timing_excess(sr["pos"], sr["r"], sr["cost"])
    check("timing_excess:Σ(te) + Σ成本 = Σ(部位 − 平均部位)× 報酬", abs(te.sum() + sr["cost"].sum() - ((sr["pos"] - sr["pos"].mean()) * sr["r"]).sum()) < 1e-15)

    rng = np.random.default_rng(4)
    n = 3000
    rets = rng.normal(0.0004, 0.02, n)
    ind = (np.sin(np.arange(n) / 30.0) > 0).astype(float)
    pos = make_position(ind, 21)
    sr = strategy_returns(pos, rets, cost=COST)
    offs = draw_offsets(np.random.default_rng(1), len(sr["pos"]), 200)
    check("draw_offsets:位移落在 [252, n − 252)", offs.min() >= MIN_SHIFT and offs.max() < len(sr["pos"]) - MIN_SHIFT)
    k = int(offs[0])
    psh = np.roll(sr["pos"], k)
    check("循環平移:平均部位與總換手不變", abs(psh.mean() - sr["pos"].mean()) < 1e-12
          and abs(np.abs(psh - np.roll(psh, 1)).sum() - np.abs(sr["pos"] - np.roll(sr["pos"], 1)).sum()) < 1e-9)
    nt = shift_null(sr["pos"], sr["r"], COST, offs)
    check("shift_null:沒有優勢的訊號 → 真實 t 落在 null 分布內", abs((nw_t(sr["net"]) - nt.mean()) / nt.std(ddof=1)) < 2.5, (nw_t(sr["net"]), nt.mean(), nt.std()))
    try:
        draw_offsets(np.random.default_rng(1), 400, 10)
        check("draw_offsets:樣本太短 → fail-loud", False)
    except RuntimeError:
        check("draw_offsets:樣本太短 → fail-loud", True)

    peek = np.concatenate([(rets[1:] > 0).astype(float), [np.nan]])
    srp = strategy_returns(make_position(peek, 1), rets, cost=0.0)
    srn = strategy_returns(make_position((rets > 0).astype(float), 1), rets, cost=0.0)
    check("時間對齊:指標 = 明天漲跌(偷看)→ t 極大;指標 = 今天漲跌 → 無優勢",
          nw_t(timing_excess(srp["pos"], srp["r"], srp["cost"])) > 20 and abs(nw_t(timing_excess(srn["pos"], srn["r"], srn["cost"]))) < 3.5)

    td3 = _trading_days("1990-01-02", "2019-12-31")
    rng = np.random.default_rng(6)
    bser = 0.012 * np.sign(np.sin(np.arange(len(td3)) / 180.0)) + 0.002
    drift = np.where(bser > 0, 0.0009, -0.0006)
    spot3 = 60.0 * np.cumprod(1.0 + drift + rng.normal(0, 0.012, len(td3)))
    oil_df = _syn_curve(td3, spot3, bser)
    gd = _trading_days("2005-01-03", "2019-12-31")
    rng = np.random.default_rng(8)
    ry_true = 1.0 + np.cumsum(rng.normal(0, 0.03, len(gd)))
    gold_px = 100.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.01, len(gd)))
    with tempfile.TemporaryDirectory() as tdir:
        cache = os.path.join(tdir, "cache")
        os.makedirs(cache)
        o2 = oil_df.copy()
        o2.index.name = "date"
        _atomic_write_df(os.path.join(cache, "eia_wti_futures.csv"), o2, index=True)
        _atomic_write_df(os.path.join(cache, "yahoo_GLD.csv"), pd.DataFrame(dict(date=pd.to_datetime(gd), close=gold_px)))
        _atomic_write_df(os.path.join(cache, "fred_DFII10.csv"), pd.DataFrame(dict(date=pd.to_datetime(gd), value=ry_true)))
        out = os.path.join(tdir, "out")
        ctx = run(out, 200, 777, cache=cache, log=lambda *a: None)
        fo, fg = ctx["fam"]["oil_curve"], ctx["fam"]["gold_real_yield"]
        check("植入效應:oil_curve 通過、gold_real_yield(純隨機)不通過", fo["pass_prereg"] and not fg["pass_prereg"], (fo, fg))
        ro = ctx["real"][fo["primary"]]
        check("偏多策略的 null 平均 > 0(單純持有的報酬留在 null 裡)、時機超額 < 策略報酬", fo["null_mean"] > 0 and ro["te_ann"] < ro["ann_ret"],
              (fo["null_mean"], ro["te_ann"], ro["ann_ret"]))
        st = ctx["states"]["oil_curve"]
        check("狀態表:逆價差時隔日報酬年化 > 正價差時", st["on"]["ann"] > st["off"]["ann"] and abs(st["on"]["share"] + st["off"]["share"] - 1) < 1e-9)
        rep = open(os.path.join(out, "report.md"), encoding="utf-8").read()
        check("端到端:報告 / results.json / null.json 寫出,機制核對缺資料時標示略過", all(os.path.exists(os.path.join(out, x)) for x in ("report.md", "results.json", "null.json"))
              and "家族判定" in rep and "資料不足" in rep)
        ctx2 = run(out, 200, 777, report_only=True, cache=cache, log=lambda *a: None)
        check("--report-only:沿用 null、判定一致", ctx2["fam"]["oil_curve"]["z"] == fo["z"])
        try:
            run(out, 201, 777, report_only=True, cache=cache, log=lambda *a: None)
            check("--report-only:指紋不符 → 拒絕", False)
        except RuntimeError:
            check("--report-only:指紋不符 → 拒絕", True)
        bad = o2.copy()
        bad[["F1", "F2", "F3", "F4"]] = o2[["F1", "F2", "F3", "F4"]].shift(1)
        _atomic_write_df(os.path.join(cache, "eia_wti_futures.csv"), bad.dropna(), index=True)
        try:
            run(out, 50, 777, cache=cache, log=lambda *a: None)
            check("換月日曆對不上 → 主流程 fail-loud", False)
        except RuntimeError:
            check("換月日曆對不上 → 主流程 fail-loud", True)

    rng = np.random.default_rng(9)
    ids = [cfg_id(f, g) for f, sp in FAMILIES.items() for g in sp["grid"]]
    nullT = {i: rng.normal(1.0, 1.0, 500).tolist() for i in ids}
    base = dict(active=True, t_net=4.5, te_ann=0.05, te_half1=0.03, te_half2=0.02, te_postpub=0.02)

    def fam_with(**over):
        rb = {i: dict(base) for i in ids}
        rb[cfg_id("oil_curve", FAMILIES["oil_curve"]["primary"])].update(over)
        return judge(rb, nullT)[0]["oil_curve"]
    check("judge:全部條件成立 → 通過", fam_with()["pass_prereg"])
    check("judge:z 不過門檻 → 不通過(null 平均 1.0,t 2.5 只有 z 1.5)", not fam_with(t_net=2.5)["pass_prereg"])
    check("judge:時機超額任一半 ≤ 0 → 不通過", not fam_with(te_half1=-0.01)["pass_prereg"] and not fam_with(te_ann=0.0)["pass_prereg"])
    check("judge:發表後時機超額 ≤ 0 或缺 → 不通過", not fam_with(te_postpub=-0.01)["pass_prereg"] and not fam_with(te_postpub=None)["pass_prereg"])
    rb = {i: dict(base) for i in ids}
    for g in FAMILIES["oil_curve"]["grid"][5:]:
        rb[cfg_id("oil_curve", g)]["t_net"] = -1.0
    jf = judge(rb, nullT)[0]["oil_curve"]
    check("judge:8 組只有 5 組 z > 0 → 不通過", jf["grid_pos"] == 5 and not jf["pass_prereg"])
    thr2 = judge({i: dict(base) for i in ids}, nullT)[1]
    check("主閘門檻:兩家族取最大後的 p95 介於 1.645 與 2.6", 1.7 < thr2 < 2.6, thr2)

    days = np.arange(20550, 20550 + 120)
    dts = pd.to_datetime(days * 86400, unit="s")
    is_wd = dts.dayofweek < 5
    far_px = 70.0 * np.cumprod(1.0 + np.where(is_wd, 0.001, 0.0))
    roll_every = 30
    gap = 0.02
    front_px = far_px * (1.0 + gap * (roll_every - (np.arange(120) % roll_every)) / roll_every)
    kl = pd.DataFrame(dict(open_time=days * crypto_panel.DAY_MS, open=front_px, high=front_px, low=front_px, close=front_px,
                           volume=1.0, close_time=days * crypto_panel.DAY_MS + crypto_panel.DAY_MS - 1, quote_volume=1.0))
    fund = pd.DataFrame(dict(fundingTime=np.repeat(days, 3) * crypto_panel.DAY_MS + np.tile([8, 16, 24], 120) * crypto_panel.HOUR_MS,
                             fundingRate=-gap / roll_every / 3.0))
    mk = lambda px: pd.DataFrame(dict(date=dts[is_wd], close=px[is_wd]))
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
    ap.add_argument("--null-runs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=777)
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
        raw = load_oil(a.cache_dir)
        raw = raw[raw.index >= raw["F2"].first_valid_index()]
        v = validate_rolls(raw)
        o = build_oil_series(raw)
        print("換月日曆核對(位移: 成立比例):%s → %s" % ({k: round(x, 3) for k, x in v.items()}, "OK" if rolls_ok(v) else "對不上"))
        print("交易日 %d(%s ~ %s)、到期日 %d、沿用舊報價 %d 日(最久 %d)、報酬無法計算 %d 日" % (
            len(o), str(o.index[0])[:10], str(o.index[-1])[:10], int(o["is_exp"].sum()), int((o["stale"].values > 0).sum()),
            int(o["stale"].values.max()), int(np.isnan(o["ret"].values[1:]).sum())))
        return 0 if rolls_ok(v) else 1
    run(a.out_dir, a.null_runs, a.seed, report_only=a.report_only, cache=a.cache_dir)
    print("報告:%s" % os.path.join(a.out_dir, "report.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
