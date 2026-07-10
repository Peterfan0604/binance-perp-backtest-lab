import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class MicroParams:
    hawkes_mu:    float = 4.0
    hawkes_alpha: float = 0.25
    hawkes_beta:  float = 3.0

    tick_size:    float = 0.10
    start_price:  float = 85_000.0
    annual_vol:   float = 0.65

    garch_alpha:  float = 0.05
    garch_beta:   float = 0.88

    min_spread_ticks:  int   = 1
    base_spread_ticks: float = 1.5
    vol_spread_coef:   float = 8.0

    kyle_lambda:   float = 0.15
    ofi_momentum:  float = 0.10

    jump_prob_per_s:  float = 0.0001
    jump_sigma_ticks: float = 20.0


def generate_micro_1s(
    n_bars:  int        = 86_400,
    params:  MicroParams = None,
    seed:    int        = 42,
) -> pd.DataFrame:
    if params is None:
        params = MicroParams()
    p   = params
    rng = np.random.default_rng(seed)
    n   = n_bars

    bars_per_year = 365 * 24 * 3600
    base_vol_s    = p.annual_vol / np.sqrt(bars_per_year)
    omega         = base_vol_s ** 2 * (1 - p.garch_alpha - p.garch_beta)

    z_poisson = rng.standard_normal(n)
    z_price   = rng.standard_normal(n)
    p_noise   = rng.standard_normal(n) * 0.05
    size_mult = np.exp(rng.normal(np.log(0.01), 0.8, n))
    jump_mask = rng.random(n) < p.jump_prob_per_s
    jump_dir  = rng.choice([-1, 1], n)
    jump_size = np.abs(rng.normal(0, p.jump_sigma_ticks, n)).astype(int)

    mid        = np.empty(n + 1)
    mid[0]     = p.start_price

    n_trades   = np.empty(n, dtype=np.int32)
    buy_vol    = np.empty(n)
    sell_vol   = np.empty(n)
    sigma_arr  = np.empty(n)

    h_t        = base_vol_s ** 2
    intensity  = p.hawkes_mu
    cur_ofi    = 0.0

    sqrt2 = np.sqrt(2.0)

    for t in range(n):
        intensity = (intensity - p.hawkes_mu) * np.exp(-p.hawkes_beta) + p.hawkes_mu

        lam   = max(0.2, intensity)
        n_t   = max(0, int(lam + np.sqrt(lam) * z_poisson[t]))
        n_trades[t] = n_t

        intensity += p.hawkes_alpha * n_t

        buy_p = 0.5 + p.kyle_lambda * cur_ofi + p_noise[t]
        buy_p = max(0.1, min(0.9, buy_p))
        buy_n = int(n_t * buy_p + 0.5)
        sell_n = n_t - buy_n

        bv = size_mult[t] * buy_n
        sv = size_mult[t] * sell_n
        buy_vol[t]  = bv
        sell_vol[t] = sv
        tot         = bv + sv
        ofi_t = (bv - sv) / tot if tot > 0 else 0.0
        cur_ofi = p.ofi_momentum * cur_ofi + (1 - p.ofi_momentum) * ofi_t

        last_ret = (mid[t] - mid[t - 1]) / mid[t - 1] if t > 0 else 0.0
        h_t = omega + p.garch_alpha * last_ret * last_ret + p.garch_beta * h_t
        h_t = max(1e-14, min(h_t, (base_vol_s * 20) ** 2))
        sigma_t = h_t ** 0.5
        sigma_arr[t] = sigma_t

        tick_std    = sigma_t * mid[t] / p.tick_size
        delta_ticks = int(ofi_t * n_t * 0.05 + tick_std * z_price[t])
        if jump_mask[t]:
            delta_ticks += jump_dir[t] * jump_size[t]
        mid[t + 1] = max(1.0, mid[t] + delta_ticks * p.tick_size)

    tot_vol = buy_vol + sell_vol
    ofi_arr = np.where(tot_vol > 0,
                       (buy_vol - sell_vol) / np.where(tot_vol > 0, tot_vol, 1.0), 0.0)

    vol_ratio   = np.clip(sigma_arr / base_vol_s, 0, None)
    spread_ticks = np.maximum(
        p.min_spread_ticks,
        p.base_spread_ticks * (1 + p.vol_spread_coef * np.maximum(0, vol_ratio - 1))
    )
    spread_arr = spread_ticks * p.tick_size

    open_arr  = mid[:n].copy()
    close_arr = mid[1:].copy()
    half_sp   = spread_arr / 2

    tick_range_abs = (np.abs(close_arr - open_arr) +
                      rng.exponential(sigma_arr * mid[:n] * 0.5))
    high_arr  = np.maximum(open_arr, close_arr) + half_sp + tick_range_abs * 0.4
    low_arr   = np.minimum(open_arr, close_arr) - half_sp - tick_range_abs * 0.4

    volume_arr = buy_vol + sell_vol
    volume_arr = np.where(volume_arr == 0, rng.exponential(0.01, n), volume_arr)

    idx = pd.date_range("2026-01-01", periods=n, freq="1s", tz="UTC")
    df  = pd.DataFrame({
        "open":      open_arr,
        "high":      high_arr,
        "low":       low_arr,
        "close":     close_arr,
        "volume":    volume_arr,
        "n_trades":  n_trades.astype(float),
        "buy_vol":   buy_vol,
        "sell_vol":  sell_vol,
        "ofi":       ofi_arr,
        "spread":    spread_arr,
        "mid_price": mid[1:],
    }, index=idx)

    return df


def describe_micro(df: pd.DataFrame) -> None:
    ret = df["close"].pct_change().dropna()
    vol_annual = ret.std() * np.sqrt(365 * 24 * 3600) * 100
    print(f"  Bars:         {len(df):,}")
    print(f"  Price range:  {df['close'].min():.0f} - {df['close'].max():.0f}")
    print(f"  Annual vol:   {vol_annual:.1f}%")
    print(f"  Avg spread:   ${df['spread'].mean():.4f}  "
          f"({(df['spread']/df['close']).mean()*100:.5f}%)")
    print(f"  Avg trades/s: {df['n_trades'].mean():.2f}")
    print(f"  OFI mean:     {df['ofi'].mean():.4f}  std={df['ofi'].std():.4f}")
    print(f"  OFI AR(1):    {df['ofi'].autocorr(1):.4f}")
    print(f"  Ret AR(1):    {ret.autocorr(1):.4f}")


if __name__ == "__main__":
    import time
    t0 = time.time()
    df = generate_micro_1s(n_bars=86_400, seed=42)
    print(f"\n=== Microstructure Model — 1 Day ({len(df):,} bars) in {time.time()-t0:.2f}s ===")
    describe_micro(df)
    print("\nSample:")
    print(df[["open","high","low","close","volume","n_trades","ofi","spread"]].head())
