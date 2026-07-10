
from __future__ import annotations

from typing import Dict, Any

import numpy as np
import pandas as pd
from scipy import stats


SYNTHETIC_AR1 = {"1h": -0.04, "15min": -0.07, "1m": -0.12}


def compute_log_returns(df: pd.DataFrame) -> pd.Series:
    return np.log(df["close"] / df["close"].shift(1)).dropna()


def ar1_ols(ret: pd.Series) -> Dict[str, float]:
    y = ret.iloc[1:].values
    x = ret.iloc[:-1].values
    n = len(y)

    beta, alpha, r_val, p_val, se = stats.linregress(x, y)
    residuals = y - (alpha + beta * x)
    sigma2 = (residuals ** 2).sum() / (n - 2)
    se_beta = np.sqrt(sigma2 / ((x - x.mean()) ** 2).sum())
    t_stat = beta / se_beta

    return {
        "ar1_coef":    float(beta),
        "intercept":   float(alpha),
        "r_squared":   float(r_val ** 2),
        "p_value":     float(p_val),
        "se":          float(se_beta),
        "t_stat":      float(t_stat),
        "n_obs":       int(n),
    }


def bootstrap_ar1_ci(ret: pd.Series, n_boot: int = 1000, ci: float = 0.95,
                     seed: int = 0) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    arr = ret.values
    n = len(arr)
    block_size = max(10, int(np.sqrt(n)))
    boots = []

    for _ in range(n_boot):
        starts = rng.integers(0, n, size=n // block_size + 1)
        resampled = np.concatenate(
            [arr[s:s + block_size] if s + block_size <= n else
             np.concatenate([arr[s:], arr[:s + block_size - n]])
             for s in starts]
        )[:n]
        if len(resampled) < 2:
            continue
        b, *_ = stats.linregress(resampled[:-1], resampled[1:])
        boots.append(b)

    boots = np.array(boots)
    alpha = 1 - ci
    lo = float(np.percentile(boots, alpha / 2 * 100))
    hi = float(np.percentile(boots, (1 - alpha / 2) * 100))
    return {"ci_lo": lo, "ci_hi": hi, "ci_level": ci, "n_boot": n_boot}


def acf(ret: pd.Series, nlags: int = 20) -> np.ndarray:
    r = ret.values
    n = len(r)
    r_centered = r - r.mean()
    var = (r_centered ** 2).mean()
    acfs = []
    for lag in range(nlags + 1):
        cov = (r_centered[:n-lag] * r_centered[lag:]).mean() if lag < n else 0
        acfs.append(cov / var if var > 0 else 0.0)
    return np.array(acfs)


def ljung_box(ret: pd.Series, lags: int = 10) -> Dict[str, float]:
    n = len(ret)
    acfs = acf(ret, nlags=lags)[1:]
    lb_stat = n * (n + 2) * np.sum(
        acfs[:lags] ** 2 / (n - np.arange(1, lags + 1))
    )
    p = float(1 - stats.chi2.cdf(lb_stat, df=lags))
    return {"lb_stat": float(lb_stat), "p_value": p, "lags": lags,
            "reject_H0_alpha05": bool(p < 0.05)}


def adf_test(ret: pd.Series, maxlag: int = 12) -> Dict[str, Any]:
    y = ret.values
    dy = np.diff(y)
    y_lag = y[:-1]

    nobs = len(dy) - maxlag
    if nobs <= 0:
        return {"adf_stat": None, "p_value": None, "is_stationary": None}

    X = np.column_stack([
        y_lag[maxlag:],
        *[dy[maxlag - i - 1: len(dy) - i - 1] for i in range(maxlag)],
        np.ones(nobs)
    ])
    Y = dy[maxlag:]

    try:
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        resid = Y - X @ coef
        sigma2 = (resid ** 2).sum() / (nobs - X.shape[1])
        cov = sigma2 * np.linalg.pinv(X.T @ X)
        se_gamma = np.sqrt(cov[0, 0])
        adf_stat = float(coef[0] / se_gamma)
        cv = {"1%": -3.43, "5%": -2.86, "10%": -2.57}
        is_stationary = bool(adf_stat < cv["5%"])
        return {
            "adf_stat": adf_stat,
            "cv_5pct": cv["5%"],
            "is_stationary": is_stationary,
        }
    except Exception:
        return {"adf_stat": None, "p_value": None, "is_stationary": None}


def garch_persistence(ret: pd.Series) -> Dict[str, float]:
    r2 = ret.values ** 2
    x = r2[:-1]
    y = r2[1:]
    if len(x) < 10:
        return {"persistence_proxy": None}
    slope, intercept, *_ = stats.linregress(x, y)
    return {
        "alpha_plus_beta_proxy": float(slope),
        "persistence_comment": "vol cluster strength (0=none, 1=unit-root)",
    }


def full_analysis(df: pd.DataFrame, label: str = "") -> Dict[str, Any]:
    ret = compute_log_returns(df)
    n   = len(ret)

    bar_seconds = (df.index[1] - df.index[0]).total_seconds() if len(df) >= 2 else 3600
    bars_per_year = int(365 * 24 * 3600 / bar_seconds)
    ann_vol = float(ret.std() * np.sqrt(bars_per_year) * 100)

    base = {
        "label":         label,
        "n_bars":        len(df),
        "n_returns":     n,
        "start":         str(df.index[0].date()),
        "end":           str(df.index[-1].date()),
        "ann_vol_pct":   ann_vol,
        "skewness":      float(ret.skew()),
        "excess_kurt":   float(ret.kurtosis()),
        "max_pct":       float(ret.max() * 100),
        "min_pct":       float(ret.min() * 100),
    }

    ar1   = ar1_ols(ret)
    bsci  = bootstrap_ar1_ci(ret, n_boot=500)
    lb    = ljung_box(ret, lags=10)
    adf   = adf_test(ret)
    garch = garch_persistence(ret)
    acfs  = acf(ret, nlags=5)

    return {
        **base,
        "ar1":    ar1,
        "ci":     bsci,
        "lb":     lb,
        "adf":    adf,
        "garch":  garch,
        "acf_lags": [float(x) for x in acfs],
    }


def print_report(result: Dict[str, Any], synthetic_ar1: float = None):
    label = result["label"]
    ar1   = result["ar1"]
    ci    = result["ci"]
    lb    = result["lb"]

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Bars       : {result['n_returns']:,}  ({result['start']} -> {result['end']})")
    print(f"  Ann.Vol    : {result['ann_vol_pct']:.2f}%")
    print(f"  Skewness   : {result['skewness']:.3f}")
    print(f"  Kurtosis   : {result['excess_kurt']:.3f}")
    print()
    print(f"  AR(1) Coefficient")
    print(f"    Estimate : {ar1['ar1_coef']:>8.5f}  (t={ar1['t_stat']:.2f}, p={ar1['p_value']:.4f})")
    print(f"    Std Err  : {ar1['se']:>8.5f}")
    print(f"    {ci['ci_level']*100:.0f}% CI  : [{ci['ci_lo']:.5f}, {ci['ci_hi']:.5f}]")
    if synthetic_ar1 is not None:
        inside = ci["ci_lo"] <= synthetic_ar1 <= ci["ci_hi"]
        check  = "inside CI" if inside else "OUTSIDE CI"
        print(f"    Synthetic : {synthetic_ar1:.4f}  ({check})")
    print()
    print(f"  Ljung-Box (lag=10): stat={lb['lb_stat']:.2f}, p={lb['p_value']:.4f}  "
          f"{'Reject H0 (autocorr exists)' if lb['reject_H0_alpha05'] else 'Fail to reject H0'}")
    print(f"  ADF stationary    : {result['adf'].get('is_stationary')}")
    print(f"  GARCH persistence : {result['garch'].get('alpha_plus_beta_proxy', 'N/A')}")
    print(f"  ACF lag 1..5      : {['%.4f'%x for x in result['acf_lags'][1:6]]}")


def compare_tfs(results: Dict[str, Dict]) -> pd.DataFrame:
    rows = []
    for tf, r in results.items():
        synth = SYNTHETIC_AR1.get(tf, None)
        ar1   = r["ar1"]
        ci    = r["ci"]
        rows.append({
            "TF":             tf,
            "Bars":           r["n_returns"],
            "Ann.Vol%":       round(r["ann_vol_pct"], 1),
            "AR(1) real":     round(ar1["ar1_coef"], 5),
            "AR(1) t-stat":   round(ar1["t_stat"], 2),
            "AR(1) p-val":    round(ar1["p_value"], 4),
            "95% CI":         f"[{ci['ci_lo']:.4f}, {ci['ci_hi']:.4f}]",
            "AR(1) synth":    synth,
            "Synth in CI":    (ci["ci_lo"] <= synth <= ci["ci_hi"]) if synth is not None else None,
            "Kurtosis":       round(r["excess_kurt"], 1),
            "LB p-val":       round(r["lb"]["p_value"], 4),
            "Stationary":     r["adf"].get("is_stationary"),
        })
    return pd.DataFrame(rows).set_index("TF")
