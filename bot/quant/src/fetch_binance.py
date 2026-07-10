
from __future__ import annotations

import time
import os
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
import requests

BASE_URL    = "https://api.binance.com"
KLINE_EP    = "/api/v3/klines"
LIMIT       = 1000
SLEEP_SEC   = 0.25
MAX_RETRIES = 5

CACHE_DIR   = os.path.join(os.path.dirname(__file__), "..", "..", "data_cache")


def _ms_to_dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


def _dt_to_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def fetch_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    start_dt: Optional[datetime] = None,
    end_dt: Optional[datetime] = None,
    n_bars: Optional[int] = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)

    if end_dt is None:
        end_dt = datetime.now(tz=timezone.utc)

    if n_bars is not None and start_dt is None:
        bar_minutes = _interval_to_minutes(interval)
        start_dt = datetime.fromtimestamp(
            end_dt.timestamp() - n_bars * bar_minutes * 60, tz=timezone.utc
        )

    if start_dt is None:
        raise ValueError("Provide either start_dt or n_bars")

    cache_path = os.path.join(
        CACHE_DIR,
        f"{symbol}_{interval}_{start_dt.strftime('%Y%m%d')}_{end_dt.strftime('%Y%m%d')}.csv"
    )
    if use_cache and os.path.exists(cache_path):
        print(f"  [cache] Loading {cache_path}")
        df = pd.read_csv(cache_path, index_col="timestamp", parse_dates=True)
        df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index
        return df

    print(f"  [fetch] {symbol} {interval}  {start_dt.date()} -> {end_dt.date()}")

    rows = []
    current_start = _dt_to_ms(start_dt)
    end_ms        = _dt_to_ms(end_dt)

    page = 0
    while current_start < end_ms:
        for attempt in range(MAX_RETRIES):
            try:
                resp = requests.get(
                    BASE_URL + KLINE_EP,
                    params={
                        "symbol":    symbol,
                        "interval":  interval,
                        "startTime": current_start,
                        "endTime":   end_ms,
                        "limit":     LIMIT,
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                data = resp.json()
                break
            except Exception as e:
                wait = 2 ** attempt
                print(f"    Retry {attempt+1}/{MAX_RETRIES} after {wait}s: {e}")
                time.sleep(wait)
        else:
            raise RuntimeError(f"Failed after {MAX_RETRIES} retries")

        if not data:
            break

        rows.extend(data)
        last_ts = data[-1][0]
        current_start = last_ts + _interval_to_ms(interval)
        page += 1

        if page % 10 == 0:
            print(f"    page {page}, fetched {len(rows)} bars, "
                  f"up to {_ms_to_dt(last_ts).date()}")
        time.sleep(SLEEP_SEC)

    if not rows:
        raise ValueError(f"No data returned for {symbol} {interval}")

    df = _rows_to_df(rows)
    df = df[df.index < pd.Timestamp(end_dt)]

    if use_cache:
        df.to_csv(cache_path)
        print(f"  [cache] Saved {len(df)} bars -> {cache_path}")

    return df


def _rows_to_df(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "n_trades", "taker_base", "taker_quote", "_"
    ])
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.set_index("timestamp")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df[["open", "high", "low", "close", "volume"]]


def _interval_to_minutes(interval: str) -> int:
    unit = interval[-1]
    n    = int(interval[:-1])
    return {"m": n, "h": n * 60, "d": n * 1440}[unit]


def _interval_to_ms(interval: str) -> int:
    return _interval_to_minutes(interval) * 60 * 1000


def fetch_all_timeframes(
    symbol: str = "BTCUSDT",
    use_cache: bool = True,
) -> dict[str, pd.DataFrame]:
    from datetime import timedelta
    now = datetime.now(tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    configs = {
        "1h":  dict(start_dt=now - timedelta(days=730),  end_dt=now),
        "15m": dict(start_dt=now - timedelta(days=365),  end_dt=now),
        "1m":  dict(start_dt=now - timedelta(days=92),   end_dt=now),
    }

    result = {}
    for tf, kwargs in configs.items():
        print(f"\n[{tf}] Fetching {symbol} ...")
        try:
            result[tf] = fetch_klines(
                symbol=symbol, interval=tf, use_cache=use_cache, **kwargs
            )
            print(f"  OK: {len(result[tf])} bars  "
                  f"{result[tf].index[0].date()} -> {result[tf].index[-1].date()}")
        except Exception as e:
            print(f"  ERROR: {e}")

    return result


FUTURES_BASE = "https://fapi.binance.com"


def fetch_funding_rates(
    symbol: str = "BTCUSDT",
    start_dt: Optional[datetime] = None,
    end_dt: Optional[datetime] = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)

    if end_dt is None:
        end_dt = datetime.now(tz=timezone.utc)
    if start_dt is None:
        from datetime import timedelta
        start_dt = end_dt - timedelta(days=365)

    cache_path = os.path.join(
        CACHE_DIR,
        f"{symbol}_funding_{start_dt.strftime('%Y%m%d')}_{end_dt.strftime('%Y%m%d')}.csv"
    )
    if use_cache and os.path.exists(cache_path):
        print(f"  [cache] Loading funding rates: {cache_path}")
        df = pd.read_csv(cache_path, index_col="timestamp", parse_dates=True)
        df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index
        return df

    print(f"  [fetch] {symbol} funding rates {start_dt.date()} -> {end_dt.date()}")

    rows = []
    current_start = _dt_to_ms(start_dt)
    end_ms        = _dt_to_ms(end_dt)

    while current_start < end_ms:
        for attempt in range(MAX_RETRIES):
            try:
                resp = requests.get(
                    FUTURES_BASE + "/fapi/v1/fundingRate",
                    params={
                        "symbol":    symbol,
                        "startTime": current_start,
                        "endTime":   end_ms,
                        "limit":     1000,
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                data = resp.json()
                break
            except Exception as e:
                wait = 2 ** attempt
                print(f"    Retry {attempt+1}/{MAX_RETRIES}: {e}")
                time.sleep(wait)
        else:
            raise RuntimeError("Failed to fetch funding rates")

        if not data:
            break
        rows.extend(data)
        current_start = int(data[-1]["fundingTime"]) + 1
        time.sleep(SLEEP_SEC)

    if not rows:
        raise ValueError(f"No funding rate data for {symbol}")

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["fundingTime"].astype(int), unit="ms", utc=True)
    df = df.set_index("timestamp")
    df["funding_rate"] = df["fundingRate"].astype(float)
    df = df[["funding_rate"]].sort_index()
    df = df[df.index < pd.Timestamp(end_dt)]

    if use_cache:
        df.to_csv(cache_path)
        print(f"  [cache] Saved {len(df)} funding records -> {cache_path}")

    return df


def merge_funding_to_ohlcv(ohlcv: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    df = ohlcv.copy()
    combined = df.join(funding.reindex(df.index, method="ffill"), how="left")
    combined["funding_rate"] = combined["funding_rate"].fillna(0.0001)
    return combined


if __name__ == "__main__":
    data = fetch_all_timeframes()
    for tf, df in data.items():
        print(f"\n{tf}: shape={df.shape}")
        print(df.tail(3))
