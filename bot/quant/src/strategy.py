
from dataclasses import dataclass, field
from typing import Dict, Any

import numpy as np
import pandas as pd

from . import indicators as ind


@dataclass
class StrategyParams:

    trend_strength_threshold: float = 1.0
    adx_threshold: float = 999.0
    mr_max_adx: float = 15.0

    z_threshold: float = 2.0
    rsi_long_threshold: float = 30.0
    rsi_short_threshold: float = 70.0

    min_atr_pct: float = 0.003
    max_atr_pct: float = 0.05

    mr_atr_stop_mult: float = 2.5
    mr_z_exit_threshold: float = 0.5
    mr_time_stop_bars: int = 24

    trend_atr_stop_mult: float = 2.0
    trend_chandelier_mult: float = 3.0
    trend_time_stop_bars: int = 96

    target_vol: float = 0.20
    max_leverage: float = 3.0
    min_leverage: float = 0.1

    cooldown_bars: int = 2

    z_period: int = 20
    rv_period: int = 24

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__.keys()}


class AVMRStrategy:
    def __init__(self, params: StrategyParams = None):
        self.params = params or StrategyParams()

    def compute_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        feat = ind.add_all(df, z_period=p.z_period, rv_period=p.rv_period)

        prev_dc_high = feat["dc_high20"].shift(1)
        prev_dc_low = feat["dc_low20"].shift(1)

        is_trending = (feat["ema_spread"].abs() > p.trend_strength_threshold) & (feat["adx14"] > p.adx_threshold)
        is_strongly_ranging = feat["adx14"] < p.mr_max_adx
        vol_ok = (feat["atr_pct"] >= p.min_atr_pct) & (feat["atr_pct"] <= p.max_atr_pct)

        long_trend = (
            is_trending & vol_ok
            & (feat["close"] > prev_dc_high)
            & (feat["ema20"] > feat["ema50"])
        )
        short_trend = (
            is_trending & vol_ok
            & (feat["close"] < prev_dc_low)
            & (feat["ema20"] < feat["ema50"])
        )
        long_mr = (
            is_strongly_ranging & vol_ok
            & (feat["zscore20"] < -p.z_threshold)
            & (feat["rsi14"] < p.rsi_long_threshold)
        )
        short_mr = (
            is_strongly_ranging & vol_ok
            & (feat["zscore20"] > p.z_threshold)
            & (feat["rsi14"] > p.rsi_short_threshold)
        )

        signal = pd.Series(0, index=feat.index, dtype=np.int8)
        signal[long_trend | long_mr] = 1
        signal[short_trend | short_mr] = -1

        signal_type = pd.Series("none", index=feat.index, dtype=object)
        signal_type[long_trend] = "long_trend"
        signal_type[short_trend] = "short_trend"
        signal_type[long_mr] = "long_mr"
        signal_type[short_mr] = "short_mr"

        feat["signal"] = signal
        feat["signal_type"] = signal_type
        feat["regime"] = np.where(is_trending, "trend",
                          np.where(is_strongly_ranging, "range", "neutral"))
        return feat
