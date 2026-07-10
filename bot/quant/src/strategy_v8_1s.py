
import numpy as np
import pandas as pd
from dataclasses import dataclass
from src import indicators as ind


@dataclass
class V8Params1s:
    z_thresh:         float = 2.5
    ofi_short_thresh: float = -0.15

    min_atr_pct: float = 0.000001
    max_atr_pct: float = 0.000130

    max_spread_pct: float = 0.0010

    mr_z_exit_threshold: float = 0.5
    mr_atr_stop_mult:    float = 2.5
    mr_time_stop_bars:   int   = 60

    trend_time_stop_bars:    int   = 9999
    trend_atr_stop_mult:     float = 3.0
    trend_chandelier_mult:   float = 3.0

    cooldown_bars: int = 5

    target_vol:   float = 0.001
    min_leverage: float = 0.1
    max_leverage: float = 3.0

    z_period:    int = 60
    ofi_period:  int = 120
    vwap_period: int = 3600
    atr_period:  int = 14

    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)


class AVMRStrategyV8_1s:

    def __init__(self, params: V8Params1s = None):
        self.params = params or V8Params1s()

    def compute_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p    = self.params
        feat = ind.add_all(
            df,
            z_period=p.z_period,
            rv_period=600,
            atr_period=p.atr_period,
            rsi_period=14,
            adx_period=14,
            donchian_period=20,
            vwap_period=p.vwap_period,
            vwap_std_period=60,
            ofi_period=p.ofi_period,
        )

        if "spread" in feat.columns:
            spread_ok = (feat["spread"] / feat["close"]) < p.max_spread_pct
        else:
            spread_ok = pd.Series(True, index=feat.index)

        vol_ok  = (feat["atr_pct"] >= p.min_atr_pct) & (feat["atr_pct"] <= p.max_atr_pct)

        bb_ok   = feat["zscore20"] > p.z_thresh

        ofi_col = "cum_ofi60"
        if ofi_col in feat.columns:
            ofi_ok = feat[ofi_col] < p.ofi_short_thresh
        else:
            ofi_ok = pd.Series(True, index=feat.index)

        short_mr = vol_ok & bb_ok & ofi_ok & spread_ok

        signal      = pd.Series(0, index=feat.index, dtype=np.int8)
        signal_type = pd.Series("none", index=feat.index, dtype=object)
        signal[short_mr]      = -1
        signal_type[short_mr] = "short_mr"

        feat["signal"]      = signal
        feat["signal_type"] = signal_type


        feat["regime"] = np.where(
            feat["atr_pct"] > p.max_atr_pct, "spike",
            np.where(feat["atr_pct"] < p.min_atr_pct, "dead", "normal")
        )
        return feat
