import os
import sys
import time

import pandas as pd
import requests

import qr_data

OUT = os.path.join("spot_cache", "soxl")
YF = "https://query1.finance.yahoo.com/v8/finance/chart/%s"


def yahoo(ticker, interval, **params):
    p = {"interval": interval, "events": "div,splits", "includePrePost": "false", **params}
    for k in range(4):
        r = requests.get(YF % ticker, params=p, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        if r.status_code == 200:
            break
        time.sleep(3 * (k + 1))
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({"ts": res["timestamp"], **{c: q[c] for c in ("open", "high", "low", "close", "volume")}})
    if interval == "1d":
        df["adjclose"] = res["indicators"]["adjclose"][0]["adjclose"]
    df["dt_ny"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert("America/New_York")
    return df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    now = int(time.time())
    jobs = [(t, "1d", dict(period1=0, period2=now)) for t in ("SOXL", "SOXX", "SOXS")]
    jobs += [(t, "1h", dict(range="730d")) for t in ("SOXL", "SOXX")]
    jobs += [("SOXL", "15m", dict(range="60d"))]
    for t, iv, p in jobs:
        d = yahoo(t, iv, **p)
        d.to_csv(os.path.join(OUT, f"yf_{t}_{iv}.csv"), index=False)
        print(f"yf {t} {iv}: {len(d)} {d.dt_ny.iloc[0]} -> {d.dt_ny.iloc[-1]}")
    d = yahoo("SOXL", "1h", range="730d", includePrePost="true")
    d.to_csv(os.path.join(OUT, "yf_SOXL_1h_ext.csv"), index=False)
    print(f"yf SOXL 1h ext: {len(d)} {d.dt_ny.iloc[0]} -> {d.dt_ny.iloc[-1]}")
    for s in ("SOXLUSDT", "SOXSUSDT"):
        for iv in ("1h", "15m"):
            d = qr_data.fetch_klines(s, iv, 720, OUT)
            t = pd.to_datetime(d.open_time, unit="ms", utc=True)
            gaps = int((d.open_time.diff().dropna() != qr_data.INTERVAL_MS[iv]).sum())
            print(f"perp {s} {iv}: {len(d)} {t.iloc[0]} -> {t.iloc[-1]} gaps={gaps}")
        f = qr_data.fetch_funding(s, 720, OUT)
        print(f"funding {s}:", type(f), [len(x) for x in f] if isinstance(f, tuple) else len(f))


if __name__ == "__main__":
    sys.exit(main())
