
from dataclasses import dataclass
from typing import Dict, Any, Callable, Optional

import numpy as np
import pandas as pd

from . import indicators as ind


@dataclass
class HFParams1m:
    z_threshold: float = 1.35
    rsi_short_threshold: float = 63.0
    mr_max_adx: float = 35.0
    min_atr_pct: float = 0.00003
    max_atr_pct: float = 0.0025

    mr_z_exit_threshold: float = 0.25
    mr_atr_stop_mult: float = 1.2
    mr_time_stop_bars: int = 30
    cooldown_bars: int = 3

    target_vol: float = 0.20
    max_leverage: float = 3.0
    min_leverage: float = 0.1

    z_period: int = 20
    rv_period: int = 480

    trend_strength_threshold: float = 1.0
    adx_threshold: float = 999.0
    trend_atr_stop_mult: float = 2.0
    trend_chandelier_mult: float = 3.0
    trend_time_stop_bars: int = 2880

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__.keys()}


def _base_features(df: pd.DataFrame, p: HFParams1m) -> pd.DataFrame:
    return ind.add_all(df, z_period=p.z_period, rv_period=p.rv_period)


def _short_signal_base(feat: pd.DataFrame, p: HFParams1m) -> pd.Series:
    return (
        (feat["adx14"] < p.mr_max_adx)
        & (feat["atr_pct"] >= p.min_atr_pct)
        & (feat["atr_pct"] <= p.max_atr_pct)
        & (feat["zscore20"] > p.z_threshold)
        & (feat["rsi14"] > p.rsi_short_threshold)
    )


def _exhaustion_filter(feat: pd.DataFrame) -> pd.Series:
    ret1 = feat["close"].pct_change()
    mom3 = feat["close"] / feat["close"].shift(3) - 1.0
    vol_ma20 = feat["volume"].rolling(20).mean()
    return (mom3 > 0) & (ret1 < ret1.shift(1)) & (feat["volume"] < 1.5 * vol_ma20)


class HFRelaxedShortMR:

    def __init__(self, params: Optional[HFParams1m] = None):
        self.params = params or HFParams1m(
            z_threshold=1.4,
            rsi_short_threshold=65.0,
            mr_max_adx=35.0,
            mr_atr_stop_mult=1.2,
            mr_z_exit_threshold=0.25,
            mr_time_stop_bars=30,
            cooldown_bars=3,
        )

    def compute_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        feat = _base_features(df, p)
        sig = _short_signal_base(feat, p)

        feat["signal"] = np.int8(0)
        feat.loc[sig, "signal"] = np.int8(-1)
        feat["signal_type"] = "none"
        feat.loc[sig, "signal_type"] = "hf_relaxed_short_mr"
        return feat


class HFExecutionAlphaShortMR:

    def __init__(self, params: Optional[HFParams1m] = None):
        self.params = params or HFParams1m(
            z_threshold=1.35,
            rsi_short_threshold=63.0,
            mr_max_adx=35.0,
            mr_atr_stop_mult=1.2,
            mr_z_exit_threshold=0.25,
            mr_time_stop_bars=30,
            cooldown_bars=3,
        )

    def compute_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        feat = _base_features(df, p)
        sig = _short_signal_base(feat, p) & _exhaustion_filter(feat)

        feat["signal"] = np.int8(0)
        feat.loc[sig, "signal"] = np.int8(-1)
        feat["signal_type"] = "none"
        feat.loc[sig, "signal_type"] = "hf_exec_alpha_short_mr"
        return feat


class HFUltraScalpShortMR:

    def __init__(self, params: Optional[HFParams1m] = None):
        self.params = params or HFParams1m(
            z_threshold=1.1,
            rsi_short_threshold=60.0,
            mr_max_adx=40.0,
            mr_atr_stop_mult=0.9,
            mr_z_exit_threshold=0.10,
            mr_time_stop_bars=15,
            cooldown_bars=1,
        )

    def compute_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        feat = _base_features(df, p)
        sig = _short_signal_base(feat, p)

        feat["signal"] = np.int8(0)
        feat.loc[sig, "signal"] = np.int8(-1)
        feat["signal_type"] = "none"
        feat.loc[sig, "signal_type"] = "hf_ultra_scalp_short_mr"
        return feat
