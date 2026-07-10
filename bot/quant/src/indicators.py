
import numpy as np
import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(com=period - 1, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(com=period - 1, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)

    up_move = high.diff()
    dn_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0),
        index=high.index,
    )
    minus_dm = pd.Series(
        np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0),
        index=high.index,
    )

    atr_s = tr.ewm(span=period, adjust=False).mean()
    plus_di = 100.0 * plus_dm.ewm(span=period, adjust=False).mean() / atr_s.replace(0.0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(span=period, adjust=False).mean() / atr_s.replace(0.0, np.nan)

    denom = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / denom
    return dx.ewm(span=period, adjust=False).mean()


def donchian(high: pd.Series, low: pd.Series, period: int = 20):
    dc_high = high.rolling(period).max()
    dc_low = low.rolling(period).min()
    return dc_high, dc_low


def zscore(close: pd.Series, period: int = 20) -> pd.Series:
    m = close.rolling(period).mean()
    s = close.rolling(period).std(ddof=1)
    return (close - m) / s.replace(0.0, np.nan)


def realized_vol(close: pd.Series, period: int = 24) -> pd.Series:
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(period).std(ddof=1)


def vwap(
    close: pd.Series,
    volume: pd.Series,
    period: int = 3600,
) -> pd.Series:
    pv = close * volume
    return pv.rolling(period).sum() / volume.rolling(period).sum().replace(0.0, np.nan)


def vwap_zscore(
    close: pd.Series,
    volume: pd.Series,
    period: int = 3600,
    std_period: int = 60,
) -> pd.Series:
    vwap_s = vwap(close, volume, period)
    dev = close - vwap_s
    std = dev.rolling(std_period).std(ddof=1)
    return dev / std.replace(0.0, np.nan)


def ofi_proxy(
    open_: pd.Series,
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    volume: pd.Series,
) -> pd.Series:
    direction = np.sign(close - open_)
    bar_range = (high - low)
    price_chg = np.sign(close - close.shift(1))
    has_range  = bar_range > 0
    ofi        = pd.Series(0.0, index=close.index)
    ofi[has_range]  = direction[has_range]
    ofi[~has_range] = price_chg[~has_range].fillna(0.0)
    return ofi


def cumulative_ofi(
    open_: pd.Series,
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    volume: pd.Series,
    period: int = 60,
) -> pd.Series:
    raw = ofi_proxy(open_, close, high, low, volume)
    rolling_abs = raw.abs().rolling(period).mean().replace(0.0, np.nan)
    normalized  = raw / rolling_abs
    return normalized.rolling(period).mean()


def add_all(
    df: pd.DataFrame,
    z_period: int = 20,
    rv_period: int = 24,
    atr_period: int = 14,
    rsi_period: int = 14,
    adx_period: int = 14,
    donchian_period: int = 20,
    vwap_period: int = 0,
    vwap_std_period: int = 60,
    ofi_period: int = 0,
) -> pd.DataFrame:
    feat = df.copy()

    feat["atr14"] = atr(feat["high"], feat["low"], feat["close"], atr_period)
    feat["atr_pct"] = feat["atr14"] / feat["close"].replace(0.0, np.nan)

    feat["ema20"] = ema(feat["close"], 20)
    feat["ema50"] = ema(feat["close"], 50)
    feat["ema_spread"] = (feat["ema20"] - feat["ema50"]) / feat["atr14"].replace(0.0, np.nan)

    feat["rsi14"] = rsi(feat["close"], rsi_period)
    feat["adx14"] = adx(feat["high"], feat["low"], feat["close"], adx_period)

    feat["dc_high20"], feat["dc_low20"] = donchian(feat["high"], feat["low"], donchian_period)

    feat["zscore20"] = zscore(feat["close"], z_period)
    feat["rv_24h"] = realized_vol(feat["close"], rv_period)

    if vwap_period > 0:
        vol = feat["volume"] if "volume" in feat.columns else pd.Series(1.0, index=feat.index)
        feat["vwap"]   = vwap(feat["close"], vol, vwap_period)
        feat["vwap_z"] = vwap_zscore(feat["close"], vol, vwap_period, vwap_std_period)

    if ofi_period > 0:
        feat["ofi_raw"]   = ofi_proxy(feat["open"], feat["close"],
                                      feat["high"], feat["low"], feat.get("volume", pd.Series(1.0, index=feat.index)))
        feat["cum_ofi60"] = cumulative_ofi(feat["open"], feat["close"],
                                           feat["high"], feat["low"],
                                           feat.get("volume", pd.Series(1.0, index=feat.index)),
                                           ofi_period)

    return feat
