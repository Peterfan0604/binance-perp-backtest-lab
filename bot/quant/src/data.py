
import numpy as np
import pandas as pd


_TF_PARAMS = {
    "1h": dict(
        bars_per_year=365 * 24,
        omega=5e-7,
        alpha=0.05,
        beta=0.88,
        ar1_coef=-0.015,
        jump_per_year=5,
        jump_sigma=0.04,
    ),
    "15min": dict(
        bars_per_year=365 * 24 * 4,
        omega=1.3e-7,
        alpha=0.05,
        beta=0.88,
        ar1_coef=-0.017,
        jump_per_year=20,
        jump_sigma=0.025,
    ),
    "5min": dict(
        bars_per_year=365 * 24 * 12,
        omega=4.5e-8,
        alpha=0.05,
        beta=0.88,
        ar1_coef=-0.012,
        jump_per_year=40,
        jump_sigma=0.018,
    ),
    "1min": dict(
        bars_per_year=365 * 24 * 60,
        omega=9e-9,
        alpha=0.05,
        beta=0.87,
        ar1_coef=-0.008,
        jump_per_year=80,
        jump_sigma=0.010,
    ),
}

_FREQ_ALIAS = {
    "1H": "1h", "1h": "1h", "60min": "1h",
    "15T": "15min", "15min": "15min", "15m": "15min",
    "5T": "5min", "5min": "5min", "5m": "5min",
    "1T": "1min", "1min": "1min", "1m": "1min",
}


def generate_synthetic_perp(
    n_bars: int = 17_520,
    freq: str = "1h",
    start_date: str = "2023-01-01",
    start_price: float = 30_000.0,
    annual_drift: float = 0.20,
    seed: int = 42,
) -> pd.DataFrame:
    canonical = _FREQ_ALIAS.get(freq, freq)
    if canonical not in _TF_PARAMS:
        raise ValueError(f"Unsupported freq '{freq}'. Choose from: {list(_TF_PARAMS.keys())}")

    p = _TF_PARAMS[canonical]
    bars_per_year = p["bars_per_year"]
    omega = p["omega"]
    alpha = p["alpha"]
    beta = p["beta"]
    ar1_coef = p["ar1_coef"]
    jump_per_year = p["jump_per_year"]
    jump_sigma = p["jump_sigma"]

    rng = np.random.default_rng(seed)
    drift_per_bar = annual_drift / bars_per_year

    sigma2 = np.empty(n_bars)
    sigma2[0] = omega / max(1 - alpha - beta, 1e-8)

    persist = min(0.999, 0.997 + 0.001 * np.log(bars_per_year / (365 * 24)))
    transition = np.array([
        [persist,        (1 - persist) / 2, (1 - persist) / 2],
        [(1 - persist),   persist,            0.0             ],
        [(1 - persist),   0.0,                persist         ],
    ])
    regimes = np.empty(n_bars, dtype=np.int8)
    regimes[0] = 0
    for t in range(1, n_bars):
        regimes[t] = rng.choice(3, p=transition[regimes[t - 1]])

    df_t = 5
    z = rng.standard_t(df_t, size=n_bars)
    z = z * np.sqrt((df_t - 2) / df_t)

    log_ret = np.empty(n_bars)
    log_ret[0] = 0.0
    for t in range(1, n_bars):
        sigma2[t] = omega + alpha * log_ret[t - 1] ** 2 + beta * sigma2[t - 1]
        if regimes[t] == 1:
            mu = drift_per_bar * 1.5
        elif regimes[t] == 2:
            mu = -drift_per_bar
        else:
            mu = 0.0
        log_ret[t] = mu + ar1_coef * log_ret[t - 1] + np.sqrt(sigma2[t]) * z[t]

    jump_prob = jump_per_year / bars_per_year
    jumps = rng.uniform(size=n_bars) < jump_prob
    jump_size = rng.normal(0, jump_sigma, size=n_bars) * jumps
    log_ret += jump_size

    log_close = np.log(start_price) + np.cumsum(log_ret)
    close = np.exp(log_close)

    gap = rng.normal(0, 0.0003, size=n_bars)
    open_ = np.concatenate([[start_price], close[:-1]]) * np.exp(gap)

    intra_vol = np.sqrt(sigma2) * 0.6
    up_wick = np.abs(rng.normal(0, intra_vol))
    dn_wick = np.abs(rng.normal(0, intra_vol))

    base_high = np.maximum(open_, close)
    base_low = np.minimum(open_, close)
    high = base_high * np.exp(up_wick)
    low = base_low * np.exp(-dn_wick)
    high = np.maximum.reduce([high, open_, close])
    low = np.minimum.reduce([low, open_, close])

    vol_factor = 1 + 5 * (sigma2 / sigma2.mean())
    volume = 80 * vol_factor * rng.lognormal(0, 0.4, size=n_bars)

    pd_freq_map = {"1h": "1h", "15min": "15min", "5min": "5min", "1min": "1min"}
    pd_freq = pd_freq_map[canonical]

    idx = pd.date_range(start=start_date, periods=n_bars, freq=pd_freq)
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )
    df.index.name = "timestamp"
    return df


def describe_data(df: pd.DataFrame) -> dict:
    log_ret = np.log(df["close"] / df["close"].shift(1)).dropna()

    if len(df) >= 2:
        bar_seconds = (df.index[1] - df.index[0]).total_seconds()
        bars_per_year = int(365 * 24 * 3600 / bar_seconds)
    else:
        bars_per_year = 365 * 24

    stats = {
        "n_bars": len(df),
        "freq": str(df.index.freq) if df.index.freq else "inferred",
        "start": str(df.index[0]),
        "end": str(df.index[-1]),
        "start_price": float(df["close"].iloc[0]),
        "end_price": float(df["close"].iloc[-1]),
        "total_return_pct": float((df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100),
        "annualized_vol_pct": float(log_ret.std() * np.sqrt(bars_per_year) * 100),
        "skewness": float(log_ret.skew()),
        "kurtosis": float(log_ret.kurtosis()),
        "ar1_returns": float(log_ret.autocorr(lag=1)),
        "abs_return_lag1_autocorr": float(log_ret.abs().autocorr(lag=1)),
        "max_bar_pct": float(log_ret.max() * 100),
        "min_bar_pct": float(log_ret.min() * 100),
    }
    return stats


if __name__ == "__main__":
    for tf, nb in [("1h", 17520), ("15min", 35040)]:
        print(f"\n{'='*50}\n  Timeframe: {tf}  ({nb} bars)\n{'='*50}")
        df = generate_synthetic_perp(n_bars=nb, freq=tf)
        for k, v in describe_data(df).items():
            print(f"  {k:<28}: {v}")
