# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from qr_data import atr, ema, sma


def realized_vol(close, n):
    return close.pct_change().rolling(n, min_periods=max(2, n // 2)).std()


def vol_rank(close, n, look=200):
    rv = realized_vol(close, n)
    return rv.rolling(look, min_periods=max(20, look // 4)).rank(pct=True)


def zscore(close, n):
    m = sma(close, n)
    sd = close.rolling(n, min_periods=max(2, n // 2)).std()
    return (close - m) / sd


def _hh(df, n):
    return df["high"].rolling(n).max().shift(1)


def _ll(df, n):
    return df["low"].rolling(n).min().shift(1)


def o_straddle_breakout(df, vol_n=20, vol_max=0.35, dc_n=20):
    comp = vol_rank(df["close"], vol_n) <= vol_max
    hh, ll = _hh(df, dc_n), _ll(df, dc_n)
    long = (comp & (df["close"] > hh)).fillna(False)
    short = (comp & (df["close"] < ll)).fillna(False)
    return long, short


def o_vol_expansion(df, vol_n=14, expand_k=1.5, ema_len=50):
    rv = realized_vol(df["close"], vol_n)
    rv_avg = rv.rolling(vol_n * 3, min_periods=vol_n).mean()
    expand = rv > rv_avg * expand_k
    e = ema(df["close"], ema_len)
    long = (expand & (df["close"] > e)).fillna(False)
    short = (expand & (df["close"] < e)).fillna(False)
    return long, short


def o_premium_fade(df, vol_n=20, vol_min=0.6, z_n=20, z_thr=2.0):
    rich = vol_rank(df["close"], vol_n) >= vol_min
    z = zscore(df["close"], z_n)
    long = (rich & (z <= -z_thr)).fillna(False)
    short = (rich & (z >= z_thr)).fillna(False)
    return long, short


def o_condor_fade(df, bb_n=20, bb_k=2.0, calm_n=20, calm_max=0.5):
    calm = vol_rank(df["close"], calm_n) <= calm_max
    m = sma(df["close"], bb_n)
    sd = df["close"].rolling(bb_n, min_periods=max(2, bb_n // 2)).std()
    long = (calm & (df["close"] < m - bb_k * sd)).fillna(False)
    short = (calm & (df["close"] > m + bb_k * sd)).fillna(False)
    return long, short


STRATEGIES_OPT = {
    "straddle_breakout": dict(fn=o_straddle_breakout, family="多波動longγ",
                              grid=dict(vol_n=[14, 20], vol_max=[0.3, 0.4], dc_n=[15, 20, 30],
                                        atr_mult=[2.0, 3.0], rr=[1.5, 2.0, 3.0])),
    "vol_expansion":     dict(fn=o_vol_expansion, family="多波動longγ",
                              grid=dict(vol_n=[10, 14], expand_k=[1.3, 1.6], ema_len=[30, 50, 100],
                                        atr_mult=[2.0, 3.0], rr=[1.5, 2.0, 3.0])),
    "premium_fade":      dict(fn=o_premium_fade, family="空波動shortγ",
                              grid=dict(vol_n=[14, 20], vol_min=[0.6, 0.7], z_n=[20, 30],
                                        z_thr=[1.8, 2.2], atr_mult=[1.5, 2.5], rr=[1.0, 1.5, 2.0])),
    "condor_fade":       dict(fn=o_condor_fade, family="空波動shortγ",
                              grid=dict(bb_n=[20, 30], bb_k=[2.0, 2.5], calm_n=[20], calm_max=[0.5],
                                        atr_mult=[1.5, 2.5], rr=[1.0, 1.5, 2.0])),
}
