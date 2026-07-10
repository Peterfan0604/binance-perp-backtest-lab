
from dataclasses import dataclass
from typing import Dict, Any

import numpy as np
import pandas as pd

from . import indicators as ind


@dataclass
class V7Params:
    z_threshold: float = 1.8
    rsi_short_threshold: float = 70.0
    mr_max_adx: float = 30.0
    min_atr_pct: float = 0.0005
    max_atr_pct: float = 0.030

    mr_z_exit_threshold: float = 0.4
    mr_atr_stop_mult: float = 2.0
    mr_time_stop_bars: int = 180

    target_vol: float = 0.20
    max_leverage: float = 3.0
    min_leverage: float = 0.1

    cooldown_bars: int = 5

    z_period: int = 20
    rv_period: int = 96

    trend_strength_threshold: float = 1.0
    adx_threshold: float = 999.0
    trend_atr_stop_mult: float = 2.0
    trend_chandelier_mult: float = 3.0
    trend_time_stop_bars: int = 720

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__.keys()}


class AVMRStrategyV7:

    def __init__(self, params: V7Params = None):
        self.params = params or V7Params()

    def compute_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        feat = ind.add_all(df, z_period=p.z_period, rv_period=p.rv_period)

        is_strongly_ranging = feat["adx14"] < p.mr_max_adx

        vol_ok = (feat["atr_pct"] >= p.min_atr_pct) & (feat["atr_pct"] <= p.max_atr_pct)

        short_mr = (
            is_strongly_ranging
            & vol_ok
            & (feat["zscore20"] > p.z_threshold)
            & (feat["rsi14"] > p.rsi_short_threshold)
        )

        signal = pd.Series(0, index=feat.index, dtype=np.int8)
        signal[short_mr] = -1

        signal_type = pd.Series("none", index=feat.index, dtype=object)
        signal_type[short_mr] = "short_mr"

        feat["signal"] = signal
        feat["signal_type"] = signal_type
        feat["regime"] = np.where(
            is_strongly_ranging, "range",
            np.where(feat["adx14"] < 30, "neutral", "trend")
        )
        return feat


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.data import generate_synthetic_perp

    df = generate_synthetic_perp(n_bars=35_040, freq="15min")
    s = AVMRStrategyV7().compute_signals(df)
    print(f"Short MR signals : {(s['signal'] == -1).sum()}")
    print(f"Regime counts    : {s['regime'].value_counts().to_dict()}")
    print(f"ADX < 20 bars    : {(s['adx14'] < 20).sum()}")
