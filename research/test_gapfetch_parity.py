# -*- coding: utf-8 -*-
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import qr_data as D

STEP = 3_600_000
BASE = 1_600_000_000_000
DAYS = 2


def make_kl(n, price0=100.0):
    out = []
    for i in range(n):
        ot = BASE + i * STEP
        o = price0 + i
        out.append([ot, o, o + 1.0, o - 1.0, o + 0.5, 10.0 + i, ot + STEP - 1,
                    0, 0, 0, 0, 0])
    return out


def ex_kl(bars, start, upto):
    return [b for b in bars if start <= b[0] < upto]


def make_fund(n):
    out = []
    for i in range(n):
        out.append({"symbol": "X", "fundingTime": BASE + i * 8 * 3_600_000,
                    "fundingRate": "0.0001", "markPrice": "100"})
    return out


def ex_fund(rows, start, upto):
    return [r for r in rows if start <= r["fundingTime"] < upto]


def make_oi(n):
    out = []
    for i in range(n):
        out.append({"symbol": "X", "timestamp": BASE + i * STEP,
                    "sumOpenInterest": str(1000.0 + i), "sumOpenInterestValue": "0"})
    return out


def ex_oi(rows, start, upto):
    return [r for r in rows if start <= r["timestamp"] < upto]


def _csv(df):
    return None if df is None else df.to_csv(index=False)


def main():
    checks = []

    def ck(name, cond):
        checks.append((name, bool(cond)))
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    N = 100
    bars = make_kl(N)
    last_open = BASE + (N - 1) * STEP
    now = last_open + STEP
    cold_start = now - DAYS * 86_400_000

    df_cold = D._merge_kl_window(None, ex_kl(bars, cold_start, now), now, DAYS)
    all_ok = True
    for k in (60, 70, 80, 90):
        old_now = BASE + k * STEP
        old_cold = old_now - DAYS * 86_400_000
        old_df = D._merge_kl_window(None, ex_kl(bars, old_cold, old_now), old_now, DAYS)
        gap_start = D._gap_fetch_start(old_df, cold_start, "open_time")
        df_incr = D._merge_kl_window(old_df, ex_kl(bars, gap_start, now), now, DAYS)
        if _csv(df_incr) != _csv(df_cold):
            all_ok = False
    ck("kl_parity_cold_eq_incremental (split k=60/70/80/90)", all_ok)

    k = 80
    old_now = BASE + k * STEP
    old_df = D._merge_kl_window(None, ex_kl(bars, old_now - DAYS * 86_400_000, old_now), old_now, DAYS)
    old_df = old_df.copy()
    old_df.loc[old_df.index[-1], "close"] = -999.0
    gap_start = D._gap_fetch_start(old_df, cold_start, "open_time")
    df_incr = D._merge_kl_window(old_df, ex_kl(bars, gap_start, now), now, DAYS)
    ck("kl_inprogress_last_bar_refreshed (keep=last wins over stale)",
       _csv(df_incr) == _csv(df_cold))

    ck("kl_window_trim (len=48 & first_open>=cutoff)",
       len(df_cold) == 48 and int(df_cold["open_time"].iloc[0]) == cold_start)

    bad_gap_start = int(old_df["open_time"].iloc[-1]) + STEP
    df_bad = D._merge_kl_window(old_df, ex_kl(bars, bad_gap_start, now), now, DAYS)
    ck("kl_FAILINJECT_skip_last_bar_detected (stale kept -> != cold)",
       _csv(df_bad) != _csv(df_cold))

    clean_old = D._merge_kl_window(None, ex_kl(bars, old_now - DAYS * 86_400_000, old_now), old_now, DAYS)
    gap_rows = ex_kl(bars, D._gap_fetch_start(clean_old, cold_start, "open_time"), now)
    gap_missing = [r for r in gap_rows if r[0] != BASE + 85 * STEP]
    df_miss = D._merge_kl_window(clean_old, gap_missing, now, DAYS)
    ck("kl_FAILINJECT_missing_mid_bar_detected (!= cold)",
       _csv(df_miss) != _csv(df_cold))

    big_old = D._merge_kl_window(None, make_kl(60), BASE + 60 * STEP, 5)
    d1 = D._gap_fetch_start(big_old, 111, "open_time") == int(big_old["open_time"].iloc[-1])
    d2 = D._gap_fetch_start(None, 111, "open_time") == 111
    short_old = big_old.iloc[:10].copy()
    d3 = D._gap_fetch_start(short_old, 111, "open_time") == 111
    d4 = D._gap_fetch_start(big_old.rename(columns={"open_time": "x"}), 111, "open_time") == 111
    ck("gap_start_decision (valid->last / None->cold / short->cold / no-col->cold)",
       d1 and d2 and d3 and d4)

    NF = 60
    fr = make_fund(NF)
    f_last = BASE + (NF - 1) * 8 * 3_600_000
    f_now = f_last + 8 * 3_600_000
    f_cold_start = f_now - DAYS * 86_400_000
    f_cold = D._merge_fund_window(None, ex_fund(fr, f_cold_start, f_now), f_now, DAYS)
    fk = 40
    f_oldnow = BASE + fk * 8 * 3_600_000
    f_old = D._merge_fund_window(None, ex_fund(fr, f_oldnow - DAYS * 86_400_000, f_oldnow), f_oldnow, DAYS)
    f_gs = D._gap_fetch_start(f_old, f_cold_start, "fundingTime", min_rows=5)
    f_incr = D._merge_fund_window(f_old, ex_fund(fr, f_gs, f_now), f_now, DAYS)
    ck("fund_parity_cold_eq_incremental", _csv(f_incr) == _csv(f_cold))

    f_old2 = f_old.copy()
    f_old2.loc[f_old2.index[-1], "fundingRate"] = -9.9
    f_gs2 = D._gap_fetch_start(f_old2, f_cold_start, "fundingTime", min_rows=5)
    f_incr2 = D._merge_fund_window(f_old2, ex_fund(fr, f_gs2, f_now), f_now, DAYS)
    ck("fund_inprogress_last_refreshed", _csv(f_incr2) == _csv(f_cold))

    ck("cold_empty_returns_none",
       D._merge_kl_window(None, [], now, DAYS) is None
       and D._merge_fund_window(None, [], f_now, DAYS) is None)

    def oi_merge(old_df, raw, now_, days_, incr):
        new_df = D._oi_rows_to_df(raw) if raw else None
        return D._merge_oi_window(old_df if incr else None, new_df, now_, days_)

    NO = 100
    oi = make_oi(NO)
    oi_now = BASE + NO * STEP
    oi_cs = oi_now - DAYS * 86_400_000
    oi_cold = oi_merge(None, ex_oi(oi, oi_cs, oi_now), oi_now, DAYS, False)
    oi_ok = True
    for kk in (60, 70, 80, 90):
        o_now = BASE + kk * STEP
        o_old = oi_merge(None, ex_oi(oi, o_now - DAYS * 86_400_000, o_now), o_now, DAYS, False)
        o_gs = D._gap_fetch_start(o_old, oi_cs, "open_time", min_rows=2)
        o_incr = oi_merge(o_old, ex_oi(oi, o_gs, oi_now), oi_now, DAYS, True)
        if _csv(o_incr) != _csv(oi_cold):
            oi_ok = False
    ck("oi_parity_cold_eq_incremental (split k=60/70/80/90)", oi_ok)

    o_now = BASE + 80 * STEP
    o_old = oi_merge(None, ex_oi(oi, o_now - DAYS * 86_400_000, o_now), o_now, DAYS, False).copy()
    o_old.loc[o_old.index[-1], "oi"] = -999.0
    o_gs = D._gap_fetch_start(o_old, oi_cs, "open_time", min_rows=2)
    o_incr = oi_merge(o_old, ex_oi(oi, o_gs, oi_now), oi_now, DAYS, True)
    ck("oi_inprogress_last_refreshed (keep=last)", _csv(o_incr) == _csv(oi_cold))

    ck("oi_window_trim (len=48 & first>=cutoff)",
       len(oi_cold) == 48 and int(oi_cold["open_time"].iloc[0]) == oi_cs)

    o_bad_gs = int(o_old["open_time"].iloc[-1]) + STEP
    o_bad = oi_merge(o_old, ex_oi(oi, o_bad_gs, oi_now), oi_now, DAYS, True)
    ck("oi_FAILINJECT_skip_last_detected (!= cold)", _csv(o_bad) != _csv(oi_cold))

    o_clean = oi_merge(None, ex_oi(oi, BASE + 80 * STEP - DAYS * 86_400_000, BASE + 80 * STEP),
                       BASE + 80 * STEP, DAYS, False)
    o_gs2 = D._gap_fetch_start(o_clean, oi_cs, "open_time", min_rows=2)
    o_gap = [r for r in ex_oi(oi, o_gs2, oi_now) if r["timestamp"] != BASE + 85 * STEP]
    o_miss = oi_merge(o_clean, o_gap, oi_now, DAYS, True)
    ck("oi_FAILINJECT_missing_mid_detected (!= cold)", _csv(o_miss) != _csv(oi_cold))

    ck("oi_cold_empty_returns_none", D._merge_oi_window(None, None, oi_now, DAYS) is None)

    s_old = D._merge_kl_window(None, ex_kl(bars, BASE, BASE + 20 * STEP), BASE + 20 * STEP, 5)
    d_short = D._gap_fetch_start(s_old, cold_start, "open_time", min_rows=2) == int(s_old["open_time"].iloc[-1])
    d_def = D._gap_fetch_start(s_old, cold_start, "open_time") == cold_start
    ck("shortcache min_rows=2->gap / default->cold (3)", d_short and d_def)

    import os as _os, time as _time, tempfile as _tf, pandas as _pd
    with _tf.TemporaryDirectory() as _td:
        _now = int(_time.time() * 1000)
        _tail = _now - 10 * 3_600_000
        _ftimes = [_tail - i * 8 * 3_600_000 for i in range(9)][::-1]
        _pd.DataFrame({"fundingTime": _ftimes, "fundingRate": [0.0001] * 9}).to_csv(
            _os.path.join(_td, "fund_ZZQQUSDT_30d.csv"), index=False)

        def _raiser(url, params):
            raise AssertionError("getter should not be called")

        try:
            _ft, _fr = D.fetch_funding("ZZQQUSDT", 30, _td, getter=_raiser)
            ck("fund_fresh default(None): 10h 尾巴仍回快取、零 HTTP", int(_ft[-1]) == _tail)
        except AssertionError:
            ck("fund_fresh default(None): 10h 尾巴仍回快取、零 HTTP", False)
        _hit = []

        def _recorder(url, params):
            _hit.append(1)
            return []

        D.fetch_funding("ZZQQUSDT", 30, _td, getter=_recorder, fresh_hours=8)
        ck("fund_fresh override(8h): 10h 尾巴視為 stale → gap-fetch 被觸發", len(_hit) >= 1)

    npass = sum(1 for _, ok in checks if ok)
    ntot = len(checks)
    print("-" * 60)
    print(f"gapfetch_parity: {npass}/{ntot} 通過")
    return 0 if npass == ntot else 1


if __name__ == "__main__":
    sys.exit(main())
