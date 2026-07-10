# -*- coding: utf-8 -*-
import json
import os
import sys
import warnings

warnings.warn("spec_strategy.py 已退役(P2-11):從未接線且與 qr_core 平行實作=parity 地雷;"
              "請改用 live_trader 的 qr_core 委派路徑", DeprecationWarning, stacklevel=2)

import numpy as np
import pandas as pd

RESEARCH_DIR = r"C:\Users\peter\Documents\Claude\Projects\Financial Analysis\binanceTradeGUI\backtst"
if RESEARCH_DIR and RESEARCH_DIR not in sys.path:
    sys.path.insert(0, RESEARCH_DIR)

from qr_strategies import STRATEGIES
from qr_data import atr, INTERVAL_MS

_PANDAS_RULE = {"5m": "5min", "15m": "15min", "30m": "30min",
                "1h": "1h", "2h": "2h", "4h": "4h", "1d": "1D"}


class SpecStrategy:

    def __init__(self, spec: dict):
        self.spec = spec
        self.tf = spec["timeframe"]
        if spec["strategy"] not in STRATEGIES:
            raise ValueError(f"未知策略 {spec['strategy']}(qr_strategies 沒有)")
        self.fn = STRATEGIES[spec["strategy"]]["fn"]
        self.rule = _PANDAS_RULE[self.tf]
        self.period_ms = INTERVAL_MS[self.tf]

    def resample(self, df1m: pd.DataFrame) -> pd.DataFrame:
        idx = pd.to_datetime(df1m["open_time"].values, unit="ms")
        o = pd.DataFrame({
            "open": df1m["open"].values, "high": df1m["high"].values,
            "low": df1m["low"].values, "close": df1m["close"].values,
            "volume": df1m["volume"].values if "volume" in df1m else 1.0,
        }, index=idx)
        r = (o.resample(self.rule, label="left", closed="left")
               .agg({"open": "first", "high": "max", "low": "min",
                     "close": "last", "volume": "sum"}).dropna())
        if r.empty:
            return r
        r["open_time"] = (r.index.astype("int64") // 1_000_000).astype("int64")
        r["close_time"] = r["open_time"] + self.period_ms - 1
        last_known = int(df1m["close_time"].iloc[-1]) if "close_time" in df1m else int(df1m["open_time"].iloc[-1])
        r = r[r["close_time"] <= last_known].reset_index(drop=True)
        if "funding" not in r:
            r["funding"] = np.nan
        if "oi" not in r:
            r["oi"] = np.nan
        return r

    def compute_signals(self, df1m: pd.DataFrame) -> pd.DataFrame:
        bars = self.resample(df1m)
        if len(bars) < 60:
            bars = bars.copy()
            bars["signal"] = 0
            bars["atr"] = np.nan
            bars["bar_close_time"] = bars["close_time"] if "close_time" in bars else 0
            return bars
        entry_params = {k: v for k, v in self.spec.get("params", {}).items()}
        long_sig, short_sig = self.fn(bars, **entry_params)
        L = np.asarray(long_sig, dtype=bool)
        S = np.asarray(short_sig, dtype=bool)
        side = self.spec.get("side", "both")
        if side == "long":
            S = np.zeros_like(S)
        elif side == "short":
            L = np.zeros_like(L)
        sig = np.where(L & ~S, 1, np.where(S & ~L, -1, 0)).astype(int)
        sig = self._apply_regime_gate(bars, sig)
        bars = bars.copy()
        bars["atr"] = atr(bars, 14).values
        bars["signal"] = sig
        bars["bar_close_time"] = bars["close_time"]
        return bars

    def _apply_regime_gate(self, bars, sig):
        g = self.spec.get("regime_gate") or {}
        if not g:
            return sig
        a = atr(bars, 14).values / bars["close"].values
        keep = np.ones(len(bars), dtype=bool)
        if "min_atr_pct" in g:
            keep &= (a >= float(g["min_atr_pct"]))
        if "max_atr_pct" in g:
            keep &= (a <= float(g["max_atr_pct"]))
        for k in g:
            if k not in ("min_atr_pct", "max_atr_pct"):
                print(f"[spec_strategy] 注意:regime_gate 的 '{k}' 此 adapter 尚未實作,已忽略。")
        return np.where(keep, sig, 0)

    def stop_tp(self, entry: float, side: int, atr_value: float):
        m = float(self.spec["atr_mult"]); rr = float(self.spec["rr"])
        if side == 1:
            return entry - m * atr_value, entry + rr * m * atr_value
        return entry + m * atr_value, entry - rr * m * atr_value

    @staticmethod
    def risk_qty(equity: float, entry: float, stop_price: float, risk_pct: float) -> float:
        dist = abs(entry - stop_price)
        return 0.0 if dist <= 0 else (equity * risk_pct) / dist


def load_portfolio(path: str):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    specs = obj.get("portfolio", obj if isinstance(obj, list) else [])
    return [SpecStrategy(s) for s in specs]
