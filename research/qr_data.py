# -*- coding: utf-8 -*-
import os
import time
import threading
import uuid
import numpy as np
import pandas as pd

CONFIG = dict(
    symbols=["XAUUSDT", "XAGUSDT", "CLUSDT", "BZUSDT",
             "SNDKUSDT", "MUUSDT", "MSTRUSDT", "CRCLUSDT", "QQQUSDT", "NVDAUSDT", "INTCUSDT"],
    intervals=["15m", "1h"],
    lookback_days=720,
    taker_fee=0.0005,
    slippage=0.0002,
    use_funding=True,
    maker_fee=0.0002,
    fill_model="taker",
    mr_funding_veto_thr=0.0005,
    funding_fallback=0.0000,
    max_hold_bars=48,
    max_hold_bars_by_interval={"15m": 192, "1h": 48},
    universe_mode="static",
    min_history_days=150,
    min_hourly_usdt_vol=50_000,
    thin_liquidity_usdt=1_000_000,
    exit_trail=True,
    trail_be=1.0,
    trail_k=3.0,
    optimize_exit=True,
    train_frac=0.6,
    min_trades_train=25,
    min_trades_oos=20,
    wf_mode="anchored",
    wf_folds=4,
    wf_min_test_bars=300,
    monitor_btc_beta=True,
    conservative_select=True,
    lcb_z=1.0,
    cache_dir="data_cache",
    fetch_workers=6,
    fetch_rate_per_sec=20.0,
    fetch_burst=40.0,
    cache_fresh_hours=36,
    out_dir="research_out",
)

STATIC_SYMBOLS = tuple(CONFIG["symbols"])

BINANCE_FAPI = "https://fapi.binance.com"
INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
    "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000,
}
OI_PERIOD = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "2h": "2h", "4h": "4h", "1d": "1d"}


class _RateGate:
    def __init__(self, rate, burst, clock=None):
        self.rate = float(rate)
        self.cap = float(burst)
        self.tokens = float(burst)
        self.ts = None
        self.clock = clock or time.time
        self.lock = threading.Lock()

    def _try(self, now, weight):
        if self.ts is None:
            self.ts = now
        self.tokens = min(self.cap, self.tokens + (now - self.ts) * self.rate)
        self.ts = now
        if self.tokens >= weight:
            self.tokens -= weight
            return True, 0.0
        deficit = weight - self.tokens
        return False, (deficit / self.rate if self.rate > 0 else 0.05)

    def acquire(self, weight):
        weight = float(weight)
        while True:
            with self.lock:
                granted, wait = self._try(self.clock(), weight)
            if granted:
                return
            time.sleep(min(wait, 1.0))


_RATEGATE = None
_RATEGATE_INSTALL_LOCK = threading.Lock()


def set_rate_gate(rate, burst):
    global _RATEGATE
    with _RATEGATE_INSTALL_LOCK:
        _RATEGATE = _RateGate(rate, burst) if (rate and float(rate) > 0) else None


def _req_weight(url, params):
    if url.endswith("/klines"):
        lim = int((params or {}).get("limit", 500) or 500)
        return 10 if lim >= 1000 else 5 if lim >= 500 else 2 if lim >= 100 else 1
    return 1


def _get(url, params, retries=5, pause=1.2):
    import requests
    _g = _RATEGATE
    if _g is not None:
        _g.acquire(_req_weight(url, params))
    last = None
    for a in range(retries):
        try:
            r = requests.get(url, params=params, timeout=20)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (418, 429, 500, 502, 503):
                time.sleep(pause * (a + 1) * 2)
                last = f"HTTP{r.status_code}"
                continue
            r.raise_for_status()
        except Exception as e:
            last = type(e).__name__
            time.sleep(pause * (a + 1))
    raise RuntimeError(f"請求失敗 {url} ({last})")


def fetch_tradfi_symbols(cache_dir=None, max_age_h=24):
    import json
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, "tradfi_symbols.json")
        if os.path.exists(cache_path):
            try:
                with open(cache_path, encoding="utf-8") as f:
                    cached = json.load(f)
                if time.time() - cached.get("ts", 0) < max_age_h * 3600:
                    return cached["symbols"]
            except Exception:
                pass
    try:
        resp = _get(f"{BINANCE_FAPI}/fapi/v1/exchangeInfo", params=None)
        syms = []
        for s in resp.get("symbols", []):
            if (s.get("status") == "TRADING"
                    and s.get("quoteAsset") == "USDT"
                    and (s.get("contractType") == "TRADIFI_PERPETUAL"
                         or "TradFi" in (s.get("underlyingSubType") or []))):
                syms.append(s["symbol"])
        syms.sort()
        if cache_path and syms:
            tmp = "%s.tmp.%d.%s" % (cache_path, os.getpid(), uuid.uuid4().hex)
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump({"ts": time.time(), "symbols": syms}, f, ensure_ascii=False, indent=2)
                os.replace(tmp, cache_path)
            finally:
                if os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
        return syms or None
    except Exception as e:
        print(f"[fetch_tradfi_symbols] 失敗({type(e).__name__}: {e}) → 沿用靜態清單", flush=True)
        return None


def _atomic_to_csv(df, path):
    tmp = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex)
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


_KL_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time"]


def _rows_to_kl_df(rows):
    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume",
                                     "close_time", "qv", "n", "tb", "tq", "ig"])
    return _coerce_kl(df)


def _coerce_kl(df):
    df = df[_KL_COLS].copy()
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    return df


_OVERLAP_BARS = 5


def _gap_fetch_start(old_df, cold_start, ts_col, step_ms=0, min_rows=50):
    try:
        if old_df is not None and len(old_df) > min_rows and ts_col in getattr(old_df, "columns", []):
            last = int(old_df[ts_col].iloc[-1])
            if step_ms > 0 and len(old_df) > _OVERLAP_BARS:
                return last - _OVERLAP_BARS * step_ms
            return last
    except Exception:
        pass
    return cold_start


def _merge_kl_window(old_df, new_rows, now, days):
    parts = []
    if old_df is not None and len(old_df):
        parts.append(_coerce_kl(old_df))
    if new_rows:
        parts.append(_rows_to_kl_df(new_rows))
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates("open_time", keep="last").sort_values("open_time").reset_index(drop=True)
    df = df[df["close_time"] <= now].reset_index(drop=True)
    cutoff = now - days * 86_400_000
    df = df[df["open_time"] >= cutoff].reset_index(drop=True)
    return df


def fetch_klines(symbol, interval, days, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"kl_{symbol}_{interval}_{days}d.csv")
    step = INTERVAL_MS[interval]
    now = int(time.time() * 1000)
    old = None
    if os.path.exists(path):
        try:
            old = pd.read_csv(path)
            fresh_ms = max(step * 3, int(CONFIG.get("cache_fresh_hours", 12) * 3_600_000))
            if len(old) >= 2 and (now - int(old["open_time"].iloc[-1])) < fresh_ms:
                return old[old["close_time"] <= now].reset_index(drop=True)
        except Exception:
            old = None
    cold_start = now - days * 86_400_000
    start = _gap_fetch_start(old, cold_start, "open_time", step_ms=step, min_rows=2)
    url = f"{BINANCE_FAPI}/fapi/v1/klines"
    rows = _fetch_kl_rows(url, symbol, interval, start, now, step)
    incremental = start != cold_start
    if incremental and old is not None and rows:
        restated = _detect_restatement(old, _rows_to_kl_df(rows))
        if restated:
            print(f"\r\n  [RESTATED] {symbol} {interval} {restated} → 舊快取不可信,全量重抓+記 provenance", flush=True)
            _log_restatement(cache_dir, symbol, interval, restated, now)
            rows = _fetch_kl_rows(url, symbol, interval, cold_start, now, step)
            incremental = False
    df = _merge_kl_window(old if incremental else None, rows, now, days)
    if df is None or not len(df):
        raise RuntimeError(f"{symbol} {interval} 抓不到 K 線")
    _atomic_to_csv(df, path)
    return df


def _fetch_kl_rows(url, symbol, interval, start, now, step):
    rows, cur = [], start
    while cur < now:
        d = _get(url, {"symbol": symbol, "interval": interval, "startTime": cur, "limit": 1500})
        if not d:
            break
        rows += d
        cur = d[-1][0] + step
        if len(d) < 1500:
            break
        time.sleep(0.12)
    return rows


def _detect_restatement(old_df, new_df):
    out = {}
    try:
        overlap = old_df.merge(new_df, on="open_time", suffixes=("_old", "_new"))
        if not len(overlap):
            return out
        overlap = overlap[overlap["open_time"] < overlap["open_time"].max()]
        if not len(overlap):
            return out
        for col in ("open", "high", "low", "close"):
            old_v = overlap[f"{col}_old"].astype(float).values
            new_v = overlap[f"{col}_new"].astype(float).values
            n = int((np.abs(old_v - new_v) > 1e-8).sum())
            if n:
                out[col] = n
    except Exception:
        return {}
    return out


def _log_restatement(cache_dir, symbol, interval, restated, now):
    try:
        p = os.path.join(cache_dir, "restatements.csv")
        row = pd.DataFrame([{"ts_ms": now, "symbol": symbol, "interval": interval,
                             "cols": ";".join(f"{k}={v}" for k, v in sorted(restated.items()))}])
        if os.path.exists(p):
            row = pd.concat([pd.read_csv(p), row], ignore_index=True)
        _atomic_to_csv(row, p)
    except Exception as e:
        print(f"\r\n  [RESTATED] provenance 落盤失敗({type(e).__name__})——偵測結果僅存於 console", flush=True)


_FUND_COLS = ["fundingTime", "fundingRate"]


def _coerce_fund(df):
    df = df[_FUND_COLS].copy()
    df["fundingTime"] = df["fundingTime"].astype("int64")
    df["fundingRate"] = df["fundingRate"].astype(float)
    return df


def _merge_fund_window(old_df, new_rows, now, days):
    parts = []
    if old_df is not None and len(old_df):
        parts.append(_coerce_fund(old_df))
    if new_rows:
        parts.append(_coerce_fund(pd.DataFrame(new_rows)))
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates("fundingTime", keep="last").sort_values("fundingTime").reset_index(drop=True)
    cutoff = now - days * 86_400_000
    df = df[df["fundingTime"] >= cutoff].reset_index(drop=True)
    return df


def fetch_funding(symbol, days, cache_dir, getter=None, fresh_hours=None):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"fund_{symbol}_{days}d.csv")
    now = int(time.time() * 1000)
    old = None
    if os.path.exists(path):
        try:
            old = pd.read_csv(path)
            fund_fresh_ms = (int(float(fresh_hours) * 3_600_000) if fresh_hours else
                             max(8 * 3600 * 1000 * 2, int(CONFIG.get("cache_fresh_hours", 12) * 3_600_000)))
            if len(old) > 5 and (now - int(old["fundingTime"].iloc[-1])) < fund_fresh_ms:
                return old["fundingTime"].values.astype("int64"), old["fundingRate"].values.astype(float)
        except Exception:
            old = None
    cold_start = now - days * 86_400_000
    start = _gap_fetch_start(old, cold_start, "fundingTime", step_ms=8*3600*1000, min_rows=5)
    url = f"{BINANCE_FAPI}/fapi/v1/fundingRate"
    _http = getter or _get
    rows, cur = [], start
    for _ in range(400):
        d = _http(url, {"symbol": symbol, "startTime": cur, "limit": 1000})
        if not d:
            break
        rows += d
        cur = d[-1]["fundingTime"] + 1
        if len(d) < 1000:
            break
        time.sleep(0.12)
    incremental = start != cold_start
    f = _merge_fund_window(old if incremental else None, rows, now, days)
    if f is None or not len(f):
        raise RuntimeError(f"{symbol} 資金費抓取結果為空(fail-loud;空=不可信)")
    _atomic_to_csv(f[_FUND_COLS], path)
    return f["fundingTime"].values, f["fundingRate"].values


_OI_COLS = ["open_time", "oi"]


def _oi_rows_to_df(rows):
    o = pd.DataFrame(rows)
    o["open_time"] = o["timestamp"].astype("int64")
    o["oi"] = o["sumOpenInterest"].astype(float)
    return o[_OI_COLS].copy()


def _coerce_oi(df):
    df = df[_OI_COLS].copy()
    df["open_time"] = df["open_time"].astype("int64")
    df["oi"] = df["oi"].astype(float)
    return df


def _merge_oi_window(old_df, new_df, now, days):
    parts = []
    if old_df is not None and len(old_df):
        parts.append(_coerce_oi(old_df))
    if new_df is not None and len(new_df):
        parts.append(_coerce_oi(new_df))
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates("open_time", keep="last").sort_values("open_time").reset_index(drop=True)
    cutoff = now - min(days, 30) * 86_400_000
    df = df[df["open_time"] >= cutoff].reset_index(drop=True)
    return df


def fetch_oi(symbol, interval, days, cache_dir):
    period = OI_PERIOD.get(interval)
    if period is None:
        return None
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"oi_{symbol}_{period}.csv")
    now = int(time.time() * 1000)
    step = INTERVAL_MS.get(interval, 3_600_000)
    old = None
    if os.path.exists(path):
        try:
            old = pd.read_csv(path)
            oi_fresh_ms = max(step * 3, int(CONFIG.get("cache_fresh_hours", 12) * 3_600_000))
            if len(old) >= 2 and (now - int(old["open_time"].iloc[-1])) < oi_fresh_ms:
                return old
        except Exception:
            old = None
    cold_start = now - min(days, 30) * 86_400_000
    start = _gap_fetch_start(old, cold_start, "open_time", min_rows=2)
    url = f"{BINANCE_FAPI}/futures/data/openInterestHist"
    rows, cur = [], start
    for _ in range(60):
        try:
            d = _get(url, {"symbol": symbol, "period": period, "startTime": cur, "limit": 500})
        except Exception:
            break
        if not d:
            break
        rows += d
        cur = d[-1]["timestamp"] + 1
        if len(d) < 500:
            break
        time.sleep(0.12)
    incremental = start != cold_start
    new_df = _oi_rows_to_df(rows) if rows else None
    o = _merge_oi_window(old if incremental else None, new_df, now, days)
    if o is None or not len(o):
        return None
    _atomic_to_csv(o, path)
    return o


def attach_funding_oi(df, fund_times, fund_rates, oi_df):
    df = df.copy()
    if fund_times is not None and len(fund_times):
        fs = pd.DataFrame({"open_time": fund_times, "funding": fund_rates}).sort_values("open_time")
        df = pd.merge_asof(df.sort_values("open_time"), fs, on="open_time", direction="backward")
    else:
        df["funding"] = np.nan
    if oi_df is not None and len(oi_df):
        df = pd.merge_asof(df.sort_values("open_time"), oi_df.sort_values("open_time"),
                           on="open_time", direction="backward")
    else:
        df["oi"] = np.nan
    return df.reset_index(drop=True)


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0)
    dn = -d.clip(upper=0)
    rs = up.ewm(alpha=1 / n, adjust=False).mean() / dn.ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + rs)


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def sma(s, n):
    return s.rolling(n, min_periods=max(2, n // 2)).mean()


def atr(df, n=14):
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def roc(s, n):
    return s / s.shift(n) - 1.0


def supertrend_dir(df, n, mult):
    a = atr(df, n)
    hl2 = (df["high"] + df["low"]) / 2
    upper = (hl2 + mult * a).values
    lower = (hl2 - mult * a).values
    c = df["close"].values
    fu = np.full(len(df), np.nan)
    fl = np.full(len(df), np.nan)
    dirn = np.ones(len(df))
    for i in range(len(df)):
        if i == 0 or np.isnan(upper[i]) or np.isnan(lower[i]):
            fu[i], fl[i], dirn[i] = upper[i], lower[i], 1
            continue
        fu[i] = upper[i] if (upper[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lower[i] if (lower[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        if c[i] > fu[i - 1]:
            dirn[i] = 1
        elif c[i] < fl[i - 1]:
            dirn[i] = -1
        else:
            dirn[i] = dirn[i - 1]
    return pd.Series(dirn, index=df.index)


def cross_up(a, b):
    return (a > b) & (a.shift(1) <= b.shift(1))


def cross_dn(a, b):
    return (a < b) & (a.shift(1) >= b.shift(1))


def _apply_universe_mode(cfg, fetch=None, log=None):
    log = log or (lambda s: print(s, flush=True))
    mode = cfg.get("universe_mode", "dynamic")
    if mode == "static":
        return "static", False
    if mode != "dynamic":
        log(f"[qr_data] [WARN] universe_mode={mode!r} 不合法(static|dynamic)→ 視為 static,不覆寫 symbols")
        return "static", False
    if fetch is None:
        fetch = lambda: fetch_tradfi_symbols(cache_dir=cfg.get("cache_dir", "data_cache"), max_age_h=24)
    syms = fetch()
    if syms:
        cfg["symbols"] = list(syms)
        log(f"[qr_data] TradFi 清單已更新(universe_mode=dynamic):{len(syms)} 個標的")
        return "dynamic", True
    return "dynamic", False


try:
    _apply_universe_mode(CONFIG)
except Exception:
    pass
