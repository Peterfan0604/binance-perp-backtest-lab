# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from qr_data import rsi, ema, sma, roc, supertrend_dir, cross_up, cross_dn


def EMPTY(df):
    return pd.Series(False, index=df.index)


def s_wick_rsi(df, wick_min=0.5, rsi_max=30):
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    lw = (np.minimum(df["open"], df["close"]) - df["low"]) / rng
    r = rsi(df["close"])
    long = (lw >= wick_min) & (r < rsi_max)
    return long.fillna(False), EMPTY(df)


def s_rsi2(df, rsi_buy=10, trend_len=200):
    r = rsi(df["close"], 2)
    m = sma(df["close"], trend_len)
    long = (df["close"] > m) & (r < rsi_buy)
    short = (df["close"] < m) & (r > 100 - rsi_buy)
    return long.fillna(False), short.fillna(False)


def s_bbands(df, bb_n=20, bb_k=2.0):
    m = sma(df["close"], bb_n)
    sd = df["close"].rolling(bb_n, min_periods=max(2, bb_n // 2)).std()
    long = df["close"] < (m - bb_k * sd)
    short = df["close"] > (m + bb_k * sd)
    return long.fillna(False), short.fillna(False)


def s_ema_cross(df, fast=20, slow=60):
    ef, es = ema(df["close"], fast), ema(df["close"], slow)
    return cross_up(ef, es).fillna(False), cross_dn(ef, es).fillna(False)


def s_donchian(df, dc_n=20):
    hh = df["high"].rolling(dc_n).max().shift(1)
    ll = df["low"].rolling(dc_n).min().shift(1)
    long = df["close"] > hh
    short = df["close"] < ll
    return long.fillna(False), short.fillna(False)


def s_supertrend(df, st_n=10, st_mult=3.0):
    d = supertrend_dir(df, st_n, st_mult)
    long = (d > 0) & (d.shift(1) <= 0)
    short = (d < 0) & (d.shift(1) >= 0)
    return long.fillna(False), short.fillna(False)


def s_roc_mom(df, roc_n=12, roc_thr=0.03):
    r = roc(df["close"], roc_n)
    return (r > roc_thr).fillna(False), (r < -roc_thr).fillna(False)


def s_squeeze(df, bb_n=20, bb_k=2.0, sq_look=50):
    m = sma(df["close"], bb_n)
    sd = df["close"].rolling(bb_n, min_periods=max(2, bb_n // 2)).std()
    upper, lower = m + bb_k * sd, m - bb_k * sd
    bw = (upper - lower) / m
    squeeze_prev = (bw.shift(1) <= bw.rolling(sq_look).min().shift(1) * 1.05)
    long = squeeze_prev & (df["close"] > upper)
    short = squeeze_prev & (df["close"] < lower)
    return long.fillna(False), short.fillna(False)


def s_funding_fade(df, fund_thr=0.0003):
    if "funding" not in df or df["funding"].isna().all():
        return EMPTY(df), EMPTY(df)
    f = df["funding"]
    return (f <= -fund_thr).fillna(False), (f >= fund_thr).fillna(False)


def s_funding_trend(df, fund_thr=0.0002, ema_len=100):
    if "funding" not in df or df["funding"].isna().all():
        return EMPTY(df), EMPTY(df)
    e = ema(df["close"], ema_len)
    f = df["funding"]
    long = (f <= -fund_thr) & (df["close"] > e)
    short = (f >= fund_thr) & (df["close"] < e)
    return long.fillna(False), short.fillna(False)


STRATEGIES = {
    "wick_rsi":      dict(fn=s_wick_rsi,      family="均值回歸",
                          grid=dict(wick_min=[0.4, 0.5, 0.6], rsi_max=[25, 30, 35],
                                    atr_mult=[1.5, 2.5], rr=[1.0, 1.5, 2.0])),
    "rsi2":          dict(fn=s_rsi2,          family="均值回歸",
                          grid=dict(rsi_buy=[5, 10, 15], trend_len=[100, 200],
                                    atr_mult=[1.5, 2.5], rr=[1.0, 1.5, 2.0])),
    "bbands":        dict(fn=s_bbands,        family="均值回歸",
                          grid=dict(bb_n=[20, 30], bb_k=[2.0, 2.5, 3.0],
                                    atr_mult=[1.5, 2.5], rr=[1.0, 1.5, 2.0])),
    "ema_cross":     dict(fn=s_ema_cross,     family="趨勢",
                          grid=dict(fast=[10, 20], slow=[50, 100, 200],
                                    atr_mult=[2.0, 3.0], rr=[1.5, 2.0, 3.0])),
    "donchian":      dict(fn=s_donchian,      family="趨勢",
                          grid=dict(dc_n=[20, 40, 55],
                                    atr_mult=[2.0, 3.0], rr=[1.5, 2.0, 3.0])),
    "supertrend":    dict(fn=s_supertrend,    family="趨勢",
                          grid=dict(st_n=[10, 14], st_mult=[2.0, 3.0],
                                    atr_mult=[2.0, 3.0], rr=[1.5, 2.0, 3.0])),
    "roc_mom":       dict(fn=s_roc_mom,       family="動能",
                          grid=dict(roc_n=[6, 12, 24], roc_thr=[0.02, 0.04, 0.06],
                                    atr_mult=[2.0, 3.0], rr=[1.5, 2.0])),
    "squeeze":       dict(fn=s_squeeze,       family="波動率",
                          grid=dict(bb_n=[20], bb_k=[2.0], sq_look=[40, 60],
                                    atr_mult=[2.0, 3.0], rr=[1.5, 2.0, 3.0])),
    "funding_fade":  dict(fn=s_funding_fade,  family="資金費",
                          grid=dict(fund_thr=[0.0002, 0.0004, 0.0007],
                                    atr_mult=[1.5, 2.5], rr=[1.0, 1.5, 2.0])),
    "funding_trend": dict(fn=s_funding_trend, family="資金費",
                          grid=dict(fund_thr=[0.0001, 0.0003], ema_len=[50, 100],
                                    atr_mult=[2.0, 3.0], rr=[1.5, 2.0])),
}
