#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import math
import os
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import qr_dataqa

CACHE = os.path.join(HERE, "data_cache")
OUT = os.path.join(HERE, "research_out", "perp_session", "report.md")
COST = 0.0014
EQUITY = ["QQQUSDT", "NVDAUSDT", "INTCUSDT", "MUUSDT", "SNDKUSDT", "MSTRUSDT", "CRCLUSDT"]
COMMOD = ["XAUUSDT", "XAGUSDT", "CLUSDT", "BZUSDT"]
DST_2026 = (pd.Timestamp("2026-03-08", tz="UTC"), pd.Timestamp("2026-11-01", tz="UTC"))
MS_H = 3_600_000


def is_dst(day_ts):
    return DST_2026[0] <= day_ts < DST_2026[1]


def cash_hours(day_ts):
    return (13.5, 20.0) if is_dst(day_ts) else (14.5, 21.0)


def cme_hours(day_ts, symbol=None):
    if symbol == "BZUSDT":
        return (22.0, 22.0) if is_dst(day_ts) else (23.0, 23.0)
    return (21.0, 22.0) if is_dst(day_ts) else (22.0, 23.0)


def load_15m(symbol, cache=None):
    p = qr_dataqa.find_kline_cache(cache or CACHE, symbol, "15m")
    if not p:
        return None
    d = pd.read_csv(p)
    d = d[["open_time", "open", "high", "low", "close"]].copy()
    d["open_time"] = d["open_time"].astype("int64")
    return d.sort_values("open_time").reset_index(drop=True)


def px_at(d, ts_ms, kind="open"):
    idx = d["open_time"].searchsorted(int(ts_ms))
    if kind == "open":
        if idx < len(d) and int(d["open_time"].iloc[idx]) == int(ts_ms):
            return float(d["open"].iloc[idx])
        return float("nan")
    j = idx - 1
    if j >= 0 and int(ts_ms) - int(d["open_time"].iloc[j]) <= 900_000:
        return float(d["close"].iloc[j])
    return float("nan")


def _hms(day_ts, hours):
    return int((day_ts + pd.Timedelta(hours=hours)).value // 1_000_000)


def equity_events(d):
    t0 = pd.Timestamp(int(d["open_time"].iloc[0]), unit="ms", tz="UTC").normalize()
    t1 = pd.Timestamp(int(d["open_time"].iloc[-1]), unit="ms", tz="UTC").normalize()
    rows = []
    for day in pd.date_range(t0, t1, freq="D"):
        if day.weekday() >= 5:
            continue
        o_h, c_h = cash_hours(day)
        p_open = px_at(d, _hms(day, o_h), "open")
        p_close = px_at(d, _hms(day, c_h), "close_before")
        if not (np.isfinite(p_open) and np.isfinite(p_close)):
            continue
        if day.weekday() == 0:
            fri = day - pd.Timedelta(days=3)
            _fo, fc_h = cash_hours(fri)
            p_fri = px_at(d, _hms(fri, fc_h), "close_before")
            p_mon0 = px_at(d, _hms(day, 0.0), "open")
            if np.isfinite(p_fri) and np.isfinite(p_mon0):
                rows.append(dict(date=day, kind="weekend", r_prev=p_mon0 / p_fri - 1.0,
                                 r_next=p_open / p_mon0 - 1.0, r_next2=p_close / p_mon0 - 1.0))
        else:
            prev = day - pd.Timedelta(days=1)
            _po, pc_h = cash_hours(prev)
            p_prev_close = px_at(d, _hms(prev, pc_h), "close_before")
            if np.isfinite(p_prev_close):
                rows.append(dict(date=day, kind="overnight", r_prev=p_open / p_prev_close - 1.0,
                                 r_next=p_close / p_open - 1.0, r_next2=np.nan))
    return pd.DataFrame(rows)


def commodity_events(d, symbol=None):
    t0 = pd.Timestamp(int(d["open_time"].iloc[0]), unit="ms", tz="UTC").normalize()
    t1 = pd.Timestamp(int(d["open_time"].iloc[-1]), unit="ms", tz="UTC").normalize()
    rows = []
    for day in pd.date_range(t0, t1, freq="D"):
        if day.weekday() != 6:
            continue
        fri = day - pd.Timedelta(days=2)
        mon = day + pd.Timedelta(days=1)
        fc_h, _x = cme_hours(fri, symbol)
        _y, ro_h = cme_hours(day, symbol)
        p_fri = px_at(d, _hms(fri, fc_h), "close_before")
        p_reopen = px_at(d, _hms(day, ro_h), "open")
        p_m6 = px_at(d, _hms(mon, 6.0), "open")
        p_m12 = px_at(d, _hms(mon, 12.0), "open")
        if all(np.isfinite(x) for x in (p_fri, p_reopen, p_m6, p_m12)):
            rows.append(dict(date=mon, kind="weekend", r_prev=p_reopen / p_fri - 1.0,
                             r_next=p_m6 / p_reopen - 1.0, r_next2=p_m12 / p_reopen - 1.0))
    return pd.DataFrame(rows)


def t_of(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return 0.0, len(x)
    sd = x.std(ddof=1)
    return (float(x.mean() / (sd / math.sqrt(len(x)))) if sd > 0 else 0.0), len(x)


def stats(ev, col="r_next"):
    e = ev.dropna(subset=["r_prev", col])
    if len(e) < 10:
        return None
    x, y = e["r_prev"].values, e[col].values
    corr = float(np.corrcoef(x, y)[0, 1])
    slope = float(np.polyfit(x, y, 1)[0])
    q = np.quantile(x, [0.2, 0.8])
    lo, hi = y[x <= q[0]], y[x >= q[1]]
    thr = np.quantile(np.abs(x), 0.5)
    m = np.abs(x) > thr
    fade = -np.sign(x[m]) * y[m] - COST
    follow = np.sign(x[m]) * y[m] - COST
    tf, nf = t_of(fade)
    tw, nw = t_of(follow)
    return dict(n=int(len(e)), corr=corr, slope=slope, mean_after_low=float(lo.mean()), mean_after_high=float(hi.mean()),
                fade_n=nf, fade_mean=float(fade.mean()), fade_t=tf, fade_wr=float((fade > 0).mean()),
                follow_mean=float(follow.mean()), follow_t=tw, abs_prev_med=float(np.median(np.abs(x))))


def date_level(evs, col="r_next"):
    if not evs:
        return None
    allv = pd.concat([e.assign(sym=s) for s, e in evs.items()], ignore_index=True)
    g = allv.dropna(subset=["r_prev", col]).groupby("date")[["r_prev", col]].mean()
    return stats(g.rename(columns={col: "r_next"}), "r_next")


def _atomic_write_text(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex)
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _row(name, s, col_note=""):
    if not s:
        return "| %s | - | | | | | | | | |" % name
    return "| %s | %d | %.3f | %.3f | %+.3f%% | %+.3f%% | %+.3f%% / %.2f / %.0f%% | %+.3f%% / %.2f | %.2f%% |" % (
        name, s["n"], s["corr"], s["slope"], s["mean_after_low"] * 100, s["mean_after_high"] * 100,
        s["fade_mean"] * 100, s["fade_t"], s["fade_wr"] * 100, s["follow_mean"] * 100, s["follow_t"], s["abs_prev_med"] * 100)


HDR = ("| 標的 | n | 相關 | 斜率 | 前段最低 20% 之後 | 前段最高 20% 之後 | 反向試算 平均 / t / 勝率 | 順向試算 平均 / t | 前段中位幅度 |\n"
       "|---|---|---|---|---|---|---|---|---|")


def run(cache=None, out=OUT, log=print):
    L = ["# 永續休市時段效應 EDA — %s" % datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "",
         "探索,不是閘。反向 / 順向試算 = |前段| 大於中位數時進場,扣來回成本 0.14%。日期層 = 同一天各標的先平均(保守)。", ""]
    cov = []
    eq_on, eq_we, eq_we2, cm_we, cm_we2 = {}, {}, {}, {}, {}
    for s in EQUITY:
        d = load_15m(s, cache)
        if d is None:
            continue
        ev = equity_events(d)
        cov.append((s, len(d), int((ev["kind"] == "overnight").sum()), int((ev["kind"] == "weekend").sum())))
        eq_on[s] = ev[ev["kind"] == "overnight"]
        eq_we[s] = ev[ev["kind"] == "weekend"]
        eq_we2[s] = ev[ev["kind"] == "weekend"].assign(r_next=lambda x: x["r_next2"])
    for s in COMMOD:
        d = load_15m(s, cache)
        if d is None:
            continue
        ev = commodity_events(d, s)
        cov.append((s, len(d), 0, len(ev)))
        cm_we[s] = ev
        cm_we2[s] = ev.assign(r_next=lambda x: x["r_next2"])
    L += ["## 資料", "", "| 標的 | 15m 根數 | 隔夜事件 | 週末事件 |", "|---|---|---|---|"]
    L += ["| %s | %d | %d | %d |" % c for c in cov]
    sections = [
        ("E1 股票永續:隔夜(前日現貨收盤 → 當日開盤)之後,現貨時段(開盤 → 收盤)", eq_on),
        ("E2 股票永續:週末(週五收盤 → 週一 00:00)之後,週一盤前(00:00 → 開盤)", eq_we),
        ("E2b 股票永續:週末之後,週一 00:00 → 收盤", eq_we2),
        ("E3 商品永續:週末(週五 CME 收盤 → 週日重開)之後,重開 → 週一 06:00", cm_we),
        ("E3b 商品永續:週末之後,重開 → 週一 12:00", cm_we2),
    ]
    findings = []
    for title, evs in sections:
        L += ["", "## " + title, "", HDR]
        for s, e in evs.items():
            L.append(_row(s, stats(e)))
        dl = date_level(evs)
        L.append(_row("**日期層(各標的平均)**", dl))
        if dl:
            findings.append((title, dl))
    L += ["", "## 判讀", ""]
    strong = [(t, d) for t, d in findings if d["fade_t"] >= 3 or d["follow_t"] >= 3]
    if strong:
        for t, d in strong:
            L.append("- **%s**:反向 t %.2f / 順向 t %.2f(日期層 n=%d)→ 值得預先登記成策略再驗。" % (t, d["fade_t"], d["follow_t"], d["n"]))
    else:
        L.append("- 日期層沒有任何事件的反向或順向試算 |t| ≥ 3。以現有 6~9 個月資料,看不到可交易的休市時段效應。")
    L += ["", "樣本:每個標的 100~200 個隔夜、20~35 個週末;跨標的同日高度相關,日期層才是可信的樣本數。",
          "限制:不含美國假日表(約 5% 的隔夜事件其實跨假日);股票週末窗的週一 00:00Z 已在 CME 指數期貨重開之後 2 小時(只影響 QQQ)。"]
    text = "\n".join(L) + "\n"
    _atomic_write_text(out, text)
    log(text)
    return findings


def _synth_15m(start, days, seed=1, drift_fn=None):
    rng = np.random.default_rng(seed)
    t0 = int(pd.Timestamp(start, tz="UTC").value // 1_000_000)
    n = days * 96
    ts = t0 + np.arange(n) * 900_000
    r = rng.normal(0, 0.0005, n)
    if drift_fn:
        r = r + np.array([drift_fn(pd.Timestamp(t, unit="ms", tz="UTC")) for t in ts])
    c = 100.0 * np.exp(np.cumsum(r))
    o = np.concatenate([[100.0], c[:-1]])
    return pd.DataFrame(dict(open_time=ts, open=o, high=np.maximum(o, c) * 1.0001, low=np.minimum(o, c) * 0.9999, close=c))


def selftest():
    res = []

    def check(name, ok, detail=""):
        res.append(bool(ok))
        print(("  ✓ " if ok else "  ✗ ") + name + (("  " + str(detail)) if detail and not ok else ""))

    check("夏令判定:2026-06-01 是、2026-02-01 否", is_dst(pd.Timestamp("2026-06-01", tz="UTC")) and not is_dst(pd.Timestamp("2026-02-01", tz="UTC")))
    check("現貨時段:夏令 13:30~20:00、冬令 14:30~21:00", cash_hours(pd.Timestamp("2026-06-01", tz="UTC")) == (13.5, 20.0)
          and cash_hours(pd.Timestamp("2026-02-02", tz="UTC")) == (14.5, 21.0))
    check("CME 夏令 21/22、冬令 22/23;ICE Brent 夏令 22/22、冬令 23/23",
          cme_hours(pd.Timestamp("2026-06-05", tz="UTC")) == (21.0, 22.0) and cme_hours(pd.Timestamp("2026-02-06", tz="UTC")) == (22.0, 23.0)
          and cme_hours(pd.Timestamp("2026-06-05", tz="UTC"), "BZUSDT") == (22.0, 22.0) and cme_hours(pd.Timestamp("2026-02-06", tz="UTC"), "BZUSDT") == (23.0, 23.0))
    dst_wk = _synth_15m("2026-03-02", 14, seed=7)
    evd = commodity_events(dst_wk)
    fri_close = px_at(dst_wk, _hms(pd.Timestamp("2026-03-06", tz="UTC"), 22.0), "close_before")
    reopen = px_at(dst_wk, _hms(pd.Timestamp("2026-03-08", tz="UTC"), 22.0), "open")
    e_dst = evd[evd["date"] == pd.Timestamp("2026-03-09", tz="UTC")].iloc[0]
    check("換日光節約的週末:收盤用週五(冬令 22:00)、重開用週日(夏令 22:00)", abs(e_dst["r_prev"] - (reopen / fri_close - 1)) < 1e-12)
    d = _synth_15m("2026-04-06", 28, seed=2)
    ev = equity_events(d)
    check("股票事件:4 週 → 16 個隔夜(週二~五)+ 3 個週末(第一個週一沒有前一個週五)",
          int((ev["kind"] == "overnight").sum()) == 16 and int((ev["kind"] == "weekend").sum()) == 3, ev["kind"].value_counts().to_dict())
    day = pd.Timestamp("2026-04-07", tz="UTC")
    p_open = px_at(d, _hms(day, 13.5), "open")
    p_prev_close = px_at(d, _hms(day - pd.Timedelta(days=1), 20.0), "close_before")
    e1 = ev[(ev["date"] == day)].iloc[0]
    check("隔夜報酬 = 開盤 13:30 那根開盤價 ÷ 前一日 19:45 那根收盤價 − 1", abs(e1["r_prev"] - (p_open / p_prev_close - 1)) < 1e-12)
    cm = commodity_events(d)
    check("商品事件:4 週 → 3 個週末(最後一個週日缺週一 06:00 / 12:00 的 bar,不算)", len(cm) == 3, len(cm))
    def drift(ts):
        return 0.0
    d2 = _synth_15m("2026-04-06", 120, seed=3)
    ev2 = equity_events(d2)
    on = ev2[ev2["kind"] == "overnight"].copy()
    on["r_next"] = -0.8 * on["r_prev"] + np.random.default_rng(4).normal(0, 0.001, len(on))
    s2 = stats(on)
    check("注入反向效應 → 相關 < −0.5、反向試算 t > 3", s2["corr"] < -0.5 and s2["fade_t"] > 3, s2)
    s3 = stats(ev2[ev2["kind"] == "overnight"])
    check("純隨機 → 相關接近 0;反向 + 順向平均恆等於 −2 × 成本(成本讓兩邊都負,t 為負是成本不是效應)",
          abs(s3["corr"]) < 0.3 and abs((s3["fade_mean"] + s3["follow_mean"]) + 2 * COST) < 1e-12, s3)
    dl = date_level({"A": on, "B": on})
    check("日期層:兩個相同標的平均後 n 不變(不當成兩倍樣本)", dl["n"] == s2["n"])
    check("px_at:缺那根 → NaN", not np.isfinite(px_at(d, _hms(day, 13.5) + 7, "open")))
    n_ok = sum(res)
    print("\nperp_session_eda: %d/%d 通過" % (n_ok, len(res)))
    return 0 if n_ok == len(res) else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    run(out=a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
