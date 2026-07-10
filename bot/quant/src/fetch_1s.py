import os
import time
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from typing import Iterator

BASE_URL   = "https://api.binance.com"
CACHE_DIR  = os.path.join(os.path.dirname(__file__), "..", "..", "data_cache", "1s")
MAX_LIMIT  = 1000
SLEEP_SEC  = 0.25
MAX_RETRY  = 3

os.makedirs(CACHE_DIR, exist_ok=True)


def _dt_to_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def _month_key(dt: datetime) -> str:
    return dt.strftime("%Y%m")


def _month_cache_path(symbol: str, ym: str) -> str:
    return os.path.join(CACHE_DIR, f"{symbol}_1s_{ym}.csv")


def fetch_1s_month(
    symbol: str,
    year: int,
    month: int,
    use_cache: bool = True,
) -> pd.DataFrame:
    ym     = f"{year:04d}{month:02d}"
    fpath  = _month_cache_path(symbol, ym)

    if use_cache and os.path.exists(fpath):
        df = pd.read_csv(fpath, index_col="timestamp", parse_dates=True)
        df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index
        return df

    start_dt = datetime(year, month, 1, tzinfo=timezone.utc)
    if month == 12:
        end_dt = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        end_dt = datetime(year, month + 1, 1, tzinfo=timezone.utc)

    now = datetime.now(tz=timezone.utc)
    end_dt = min(end_dt, now)

    print(f"  [{symbol} 1s] {year}-{month:02d}  "
          f"{start_dt.date()} -> {end_dt.date()}")

    rows = []
    cur_ms    = _dt_to_ms(start_dt)
    end_ms    = _dt_to_ms(end_dt)
    page      = 0

    while cur_ms < end_ms:
        for attempt in range(MAX_RETRY):
            try:
                resp = requests.get(
                    BASE_URL + "/api/v3/klines",
                    params={
                        "symbol":    symbol,
                        "interval":  "1s",
                        "startTime": cur_ms,
                        "endTime":   end_ms - 1,
                        "limit":     MAX_LIMIT,
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                data = resp.json()
                break
            except Exception as e:
                print(f"    retry {attempt+1}: {e}")
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"Failed to fetch {symbol} 1s {year}-{month}")

        if not data:
            break

        rows.extend(data)
        cur_ms = int(data[-1][0]) + 1
        page  += 1
        if page % 100 == 0:
            ts = datetime.fromtimestamp(int(data[-1][0])/1000, tz=timezone.utc)
            pct = (cur_ms - _dt_to_ms(start_dt)) / (end_ms - _dt_to_ms(start_dt)) * 100
            print(f"    page {page:4d}  up to {ts.strftime('%m-%d %H:%M')}  {pct:.0f}%")
        time.sleep(SLEEP_SEC)

    if not rows:
        raise ValueError(f"No 1s data for {symbol} {year}-{month}")

    df = pd.DataFrame(rows, columns=[
        "open_time","open","high","low","close","volume",
        "close_time","qav","n_trades","taker_buy_base","taker_buy_quote","ignore"
    ])
    df["timestamp"] = pd.to_datetime(df["open_time"].astype(int), unit="ms", utc=True)
    df = df.set_index("timestamp")
    df = df[["open","high","low","close","volume","n_trades","taker_buy_base"]].astype(float)
    df.sort_index(inplace=True)

    df.to_csv(fpath)
    print(f"    Saved {len(df):,} bars -> {fpath}")
    return df


def fetch_6m_months(
    symbol: str = "BTCUSDT",
    n_months: int = 6,
    use_cache: bool = True,
) -> list[tuple[str, pd.DataFrame]]:
    now = datetime.now(tz=timezone.utc)
    cur_year, cur_month = now.year, now.month

    months = []
    for i in range(n_months - 1, -1, -1):
        total_months = cur_year * 12 + cur_month - 1 - i
        year  = total_months // 12
        month = total_months % 12 + 1
        months.append((year, month))

    result = []
    for year, month in months:
        df = fetch_1s_month(symbol, year, month, use_cache=use_cache)
        result.append((f"{year}{month:02d}", df))

    return result


def load_1s_months(
    symbol: str = "BTCUSDT",
    n_months: int = 6,
) -> Iterator[tuple[str, pd.DataFrame]]:
    now = datetime.now(tz=timezone.utc)
    cur_year, cur_month = now.year, now.month
    for i in range(n_months - 1, -1, -1):
        total_months = cur_year * 12 + cur_month - 1 - i
        year  = total_months // 12
        month = total_months % 12 + 1
        ym = f"{year:04d}{month:02d}"
        fpath = _month_cache_path(symbol, ym)
        if not os.path.exists(fpath):
            print(f"  [WARNING] Cache missing: {fpath} — skipping month {ym}")
            continue
        df = pd.read_csv(fpath, index_col="timestamp", parse_dates=True)
        df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index
        yield ym, df


if __name__ == "__main__":
    print("Fetching 6 months of BTCUSDT 1s klines...")
    months = fetch_6m_months("BTCUSDT", n_months=6)
    total = sum(len(df) for _, df in months)
    print(f"\nDone. Total bars: {total:,}")
    for ym, df in months:
        mb = os.path.getsize(_month_cache_path("BTCUSDT", ym)) / 1_000_000
        print(f"  {ym}: {len(df):,} bars, {mb:.1f} MB")
