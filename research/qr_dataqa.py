# -*- coding: utf-8 -*-
import os
import re
import glob
import json
import argparse
import numpy as np
import pandas as pd

try:
    from qr_data import INTERVAL_MS as _IV
except Exception:
    _IV = {"1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
           "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
           "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000}

_KL_RE = re.compile(r"^kl_([A-Z0-9]+)_([0-9]+[a-z]+)_(\d+)d\.csv$")
_FUND_RE = re.compile(r"^fund_([A-Z0-9]+)_(\d+)d\.csv$")


def _days_in_name(p):
    m = re.search(r"_(\d+)d\.csv$", os.path.basename(p))
    return int(m.group(1)) if m else 0


def find_kline_cache(cache_dir, symbol, interval):
    c = glob.glob(os.path.join(cache_dir, f"kl_{symbol}_{interval}_*d.csv"))
    return max(c, key=_days_in_name) if c else None


def find_funding_cache(cache_dir, symbol):
    c = glob.glob(os.path.join(cache_dir, f"fund_{symbol}_*d.csv"))
    return max(c, key=_days_in_name) if c else None


def check_klines(df, interval, now_ms=None):
    res = dict(kind="klines", interval=interval, n=0)
    if df is None or len(df) == 0:
        return dict(res, code="EMPTY", severity="FAIL")
    if not {"open_time", "open", "high", "low", "close"}.issubset(df.columns):
        return dict(res, code="MISSING_COLUMNS", severity="FAIL")
    t = pd.to_numeric(df["open_time"], errors="coerce")
    o = pd.to_numeric(df["open"], errors="coerce"); h = pd.to_numeric(df["high"], errors="coerce")
    l = pd.to_numeric(df["low"], errors="coerce"); c = pd.to_numeric(df["close"], errors="coerce")
    n = len(df); res["n"] = n
    res["last_open_time"] = (int(t.iloc[-1]) if (len(t) and pd.notna(t.iloc[-1])) else None)
    if t.isna().any() or o.isna().any() or h.isna().any() or l.isna().any() or c.isna().any():
        return dict(res, code="CORRUPT", severity="FAIL",
                    detail="NaN in time/OHLC (parse fail or truncated file)")
    n_dup = int(t.duplicated().sum())
    if not t.is_monotonic_increasing:
        return dict(res, code="NON_MONOTONIC", severity="FAIL", n_dup=n_dup)
    if n_dup > 0:
        return dict(res, code="DUP_TIMESTAMPS", severity="FAIL", n_dup=n_dup)
    bad_ohlc = int(((h < l) | (h < o) | (h < c) | (l > o) | (l > c)
                     | (o <= 0) | (c <= 0) | (h <= 0) | (l <= 0)).sum())
    if bad_ohlc > 0:
        return dict(res, code="OHLC_INVALID", severity="FAIL", n_ohlc_violations=bad_ohlc)
    n_anomaly = 0
    if len(c) >= 60:
        _cc = c.values.astype(float)
        _ret = np.abs(np.diff(_cc) / np.maximum(_cc[:-1], 1e-12))
        _rng = (h.values.astype(float) - l.values.astype(float))[1:]
        from qr_data import atr as _atr_fn
        _a14 = _atr_fn(df, 14).shift(1).values[1:]
        _mad = pd.Series(_ret).rolling(60, min_periods=30).median().values
        _bad_ret = np.where((_mad > 0) & (_ret > 20 * _mad))[0]
        _bad_rng = np.where((_a14 > 0) & np.isfinite(_a14) & (_rng > 10 * _a14))[0]
        n_anomaly = len(set(_bad_ret.tolist() + _bad_rng.tolist()))
    res["n_price_anomaly"] = n_anomaly
    if n_anomaly > 0:
        return dict(res, code="PRICE_ANOMALY", severity="WARN", n_price_anomaly=n_anomaly)
    step = _IV.get(interval)
    n_gaps = 0; missing_bars = 0
    if step:
        d = np.diff(t.values.astype("int64"))
        n_gaps = int((d != step).sum())
        big = d[d > step]
        missing_bars = int(np.sum((big // step) - 1)) if len(big) else 0
    now_ms = now_ms or int(pd.Timestamp.utcnow().value // 1_000_000)
    age_bars = ((now_ms - int(t.iloc[-1])) / step) if step else None
    res.update(n_gaps=n_gaps, missing_bars=missing_bars,
               span_days=round((int(t.iloc[-1]) - int(t.iloc[0])) / 86_400_000, 1),
               last_bar_age_bars=(round(age_bars, 1) if age_bars is not None else None))
    if missing_bars > 0:
        return dict(res, code="MISSING_BARS", severity="WARN")
    if age_bars is not None and age_bars > 3:
        return dict(res, code="STALE", severity="WARN")
    return dict(res, code="DATA_OK", severity="OK")


def check_funding(df, now_ms=None):
    res = dict(kind="funding", n=0)
    if df is None or len(df) == 0:
        return dict(res, code="EMPTY", severity="FAIL")
    if not {"fundingTime", "fundingRate"}.issubset(df.columns):
        return dict(res, code="MISSING_COLUMNS", severity="FAIL")
    t = pd.to_numeric(df["fundingTime"], errors="coerce")
    r = pd.to_numeric(df["fundingRate"], errors="coerce")
    n = len(df); res["n"] = n
    res["last_funding_time"] = (int(t.iloc[-1]) if (len(t) and pd.notna(t.iloc[-1])) else None)
    if t.isna().any() or r.isna().any():
        return dict(res, code="CORRUPT", severity="FAIL")
    if not t.is_monotonic_increasing:
        return dict(res, code="NON_MONOTONIC", severity="FAIL")
    n_dup = int(t.duplicated().sum())
    if n_dup > 0:
        return dict(res, code="DUP_TIMESTAMPS", severity="FAIL", n_dup=n_dup)
    n_outlier = int((r.abs() > 0.02 + 1e-9).sum())
    step = 8 * 3600 * 1000
    d = np.diff(t.values.astype("int64"))
    n_gaps = int((d > step + 60_000).sum())
    res.update(n_funding_gaps=n_gaps, n_rate_outliers=n_outlier, max_abs_rate=float(r.abs().max()))
    if n_outlier > 0:
        return dict(res, code="RATE_OUT_OF_BOUNDS", severity="WARN")
    if n_gaps > 0:
        return dict(res, code="MISSING_BARS", severity="WARN")
    return dict(res, code="DATA_OK", severity="OK")


def check_funding_coverage(kl_df, fund_df):
    res = dict(kind="fund_cover")
    try:
        ko = int(kl_df["open_time"].iloc[0]); kc = int(kl_df["close_time"].iloc[-1])
        span = max(1, kc - ko)
        if fund_df is None or len(fund_df) == 0:
            return dict(res, code="FUNDING_COVERAGE_LOW", severity="WARN", n=0, coverage_pct=0.0)
        fo = int(fund_df["fundingTime"].iloc[0])
        fl = int(fund_df["fundingTime"].iloc[-1]) + 8 * 3600 * 1000
        cov = max(0.0, (min(kc, fl) - max(ko, fo)) / span)
        cov_pct = round(cov * 100, 1)
        if cov < 0.95:
            return dict(res, code="FUNDING_COVERAGE_LOW", severity="WARN", n=int(len(fund_df)), coverage_pct=cov_pct)
        return dict(res, code="FUNDING_COVERAGE_OK", severity="OK", n=int(len(fund_df)), coverage_pct=cov_pct)
    except Exception as e:
        return dict(res, code="COVERAGE_UNCOMPUTABLE", severity="WARN", n=0, detail=type(e).__name__)


def _safe_read(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        return e


def qa_kline_file(path, interval, now_ms=None):
    if not path or not os.path.exists(path):
        return dict(kind="klines", interval=interval, code="MISSING_FILE", severity="FAIL", n=0, path=path)
    d = _safe_read(path)
    if isinstance(d, Exception):
        return dict(kind="klines", interval=interval, code="CORRUPT", severity="FAIL", n=0,
                    path=path, detail=type(d).__name__)
    return dict(check_klines(d, interval, now_ms), path=os.path.basename(path))


def qa_funding_file(path, now_ms=None):
    if not path or not os.path.exists(path):
        return dict(kind="funding", code="MISSING_FILE", severity="FAIL", n=0, path=path)
    d = _safe_read(path)
    if isinstance(d, Exception):
        return dict(kind="funding", code="CORRUPT", severity="FAIL", n=0, path=path, detail=type(d).__name__)
    return dict(check_funding(d, now_ms), path=os.path.basename(path))


def scan_cache(cache_dir, now_ms=None):
    out = []
    for p in sorted(glob.glob(os.path.join(cache_dir, "kl_*.csv"))):
        m = _KL_RE.match(os.path.basename(p))
        if not m:
            continue
        out.append(dict(qa_kline_file(p, m.group(2), now_ms), symbol=m.group(1)))
    for p in sorted(glob.glob(os.path.join(cache_dir, "fund_*.csv"))):
        m = _FUND_RE.match(os.path.basename(p))
        if not m:
            continue
        out.append(dict(qa_funding_file(p, now_ms), symbol=m.group(1)))
    return out


def qa_lanes(cache_dir, champ_path, now_ms=None):
    champ = json.load(open(champ_path, encoding="utf-8"))
    out = []
    for sp in champ.get("portfolio", []):
        sym, tf = sp["symbol"], sp["timeframe"]
        klp = find_kline_cache(cache_dir, sym, tf)
        out.append(dict(qa_kline_file(klp, tf, now_ms), lane=sp["id"], symbol=sym))
        if sp.get("family") in ("funding", "mean_reversion") or "funding" in sp.get("strategy", ""):
            fp = find_funding_cache(cache_dir, sym)
            out.append(dict(qa_funding_file(fp, now_ms), lane=sp["id"], symbol=sym))
        fp2 = find_funding_cache(cache_dir, sym)
        kld = _safe_read(klp) if (klp and os.path.exists(klp)) else None
        fdd = _safe_read(fp2) if (fp2 and os.path.exists(fp2)) else None
        kld_ok = (kld is not None) and (not isinstance(kld, Exception)) and ("open_time" in getattr(kld, "columns", []))
        if kld_ok:
            fdd_ok = (fdd is not None) and (not isinstance(fdd, Exception)) and ("fundingTime" in getattr(fdd, "columns", []))
            out.append(dict(check_funding_coverage(kld, fdd if fdd_ok else None), lane=sp["id"], symbol=sym))
    return out


def summarize(results):
    sev = {"OK": 0, "WARN": 0, "FAIL": 0}
    for r in results:
        sev[r.get("severity", "FAIL")] = sev.get(r.get("severity", "FAIL"), 0) + 1
    return sev


def main():
    ap = argparse.ArgumentParser(description="Data QA gate (offline, read-only).")
    ap.add_argument("--lanes", action="store_true", help="只檢查現役 lane 用到的快取")
    ap.add_argument("--cache-dir", default=None)
    a = ap.parse_args()
    base = os.path.dirname(os.path.abspath(__file__))
    cache_dir = a.cache_dir or os.path.join(base, "data_cache")
    champ_path = os.path.join(base, "research_out", "stock_portfolio.json")
    results = (qa_lanes(cache_dir, champ_path) if a.lanes else scan_cache(cache_dir))

    print("=" * 104)
    print(f"Data QA gate — {'champion lanes' if a.lanes else 'full cache scan'}  (offline, read-only; FAIL=>downgrade/skip)")
    print(f"cache_dir = {cache_dir}")
    print("=" * 104)
    hdr = f"{'file/lane':40s}{'kind':9s}{'n':>7}{'code':>20}{'sev':>6}  notes"
    print(hdr); print("-" * 104)
    for r in results:
        label = r.get("lane") or r.get("path") or r.get("symbol", "?")
        notes = []
        for k in ("n_dup", "n_ohlc_violations", "missing_bars", "n_gaps", "n_funding_gaps",
                  "n_rate_outliers", "last_bar_age_bars", "span_days", "coverage_pct"):
            if k in r and r[k]:
                notes.append(f"{k}={r[k]}")
        if r.get("detail"):
            notes.append(r["detail"])
        print(f"{str(label)[:40]:40s}{r.get('kind',''):9s}{r.get('n',0):7d}{r.get('code',''):>20}"
              f"{r.get('severity',''):>6}  {' '.join(notes)}")
    sev = summarize(results)
    print("-" * 104)
    print(f"summary: OK={sev['OK']}  WARN={sev['WARN']}  FAIL={sev['FAIL']}  (total {len(results)})")
    fails = [r for r in results if r.get("severity") == "FAIL"]
    if fails:
        print("\nFAIL (should be downgraded/skipped before research/monitoring):")
        for r in fails:
            print(f"  - {r.get('lane') or r.get('path') or r.get('symbol')}: {r.get('code')} {r.get('detail','')}")
    outp = os.path.join(base, "research_out", "data_qa_latest.json")
    try:
        _tmp = outp + ".tmp.%d" % os.getpid()
        with open(_tmp, "w") as _f:
            json.dump(dict(generated_utc=pd.Timestamp.utcnow().isoformat(), mode=("lanes" if a.lanes else "full"),
                           cache_dir=cache_dir, summary=sev, results=results),
                      _f, ensure_ascii=False, indent=1, default=float)
            _f.flush(); os.fsync(_f.fileno())
        os.replace(_tmp, outp)
        print(f"\nWrote {outp}")
    except Exception as e:
        print(f"\n[warn] could not write json: {type(e).__name__}")


if __name__ == "__main__":
    main()
