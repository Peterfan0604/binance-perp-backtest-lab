
from dataclasses import dataclass
from typing import Dict, Any

import numpy as np
import pandas as pd

from . import indicators as ind


@dataclass
class V7Params1m:
    z_threshold: float = 1.8
    rsi_short_threshold: float = 70.0
    mr_max_adx: float = 30.0
    min_atr_pct: float = 0.00003
    max_atr_pct: float = 0.0025

    mr_z_exit_threshold: float = 0.4
    mr_atr_stop_mult: float = 1.5
    mr_time_stop_bars: int = 60

    target_vol: float = 0.20
    max_leverage: float = 3.0
    min_leverage: float = 0.1

    cooldown_bars: int = 10

    use_funding_filter: bool = False
    min_funding_rate: float = -0.0001

    z_period: int = 20
    rv_period: int = 480

    trend_strength_threshold: float = 1.0
    adx_threshold: float = 999.0
    trend_atr_stop_mult: float = 2.0
    trend_chandelier_mult: float = 3.0
    trend_time_stop_bars: int = 2880

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__.keys()}


class AVMRStrategyV7_1m:

    def __init__(self, params: V7Params1m = None):
        self.params = params or V7Params1m()

    def compute_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        feat = ind.add_all(df, z_period=p.z_period, rv_period=p.rv_period)

        is_ranging = feat["adx14"] < p.mr_max_adx
        vol_ok     = (feat["atr_pct"] >= p.min_atr_pct) & (feat["atr_pct"] <= p.max_atr_pct)

        if p.use_funding_filter and "funding_rate" in feat.columns:
            funding_ok = feat["funding_rate"] >= p.min_funding_rate
        else:
            funding_ok = pd.Series(True, index=feat.index)

        short_mr = (
            is_ranging
            & vol_ok
            & (feat["zscore20"] > p.z_threshold)
            & (feat["rsi14"] > p.rsi_short_threshold)
            & funding_ok
        )

        signal      = pd.Series(0, index=feat.index, dtype=np.int8)
        signal_type = pd.Series("none", index=feat.index, dtype=object)
        signal[short_mr]      = -1
        signal_type[short_mr] = "short_mr"

        feat["signal"]      = signal
        feat["signal_type"] = signal_type
        feat["regime"] = np.where(
            is_ranging, "range",
            np.where(feat["adx14"] < 40, "neutral", "trend")
        )
        return feat
