
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np
import pandas as pd

from .strategy import StrategyParams


@dataclass
class CostModel:
    fee_taker: float = 0.0004
    fee_maker: float = -0.0001
    slippage: float = 0.0002
    funding_rate_8h: float = 0.0001

    maker_mode: bool = False
    fill_rate: float = 1.0

    stop_fee_override: float = 0.0004


@dataclass
class Trade:
    entry_idx: int
    exit_idx: int
    entry_time: Any
    exit_time: Any
    side: int
    entry_price: float
    exit_price: float
    qty: float
    notional: float
    leverage: float
    fees_paid: float
    funding_paid: float
    pnl_gross: float
    pnl_net: float
    pnl_pct_equity: float
    reason: str
    bars_held: int
    signal_type: str


def run_backtest(
    feat: pd.DataFrame,
    params,
    costs: CostModel = None,
    initial_capital: float = 10_000.0,
    rng_seed: int = 0,
    funding_period_bars: int = 8,
) -> Dict[str, Any]:
    if costs is None:
        costs = CostModel()

    rng_fill = np.random.default_rng(rng_seed)

    n = len(feat)
    idx = feat.index

    open_  = feat["open"].to_numpy()
    high   = feat["high"].to_numpy()
    low    = feat["low"].to_numpy()
    close  = feat["close"].to_numpy()
    signal = feat["signal"].to_numpy()
    sig_type = feat["signal_type"].to_numpy()
    atr14  = feat["atr14"].to_numpy()
    rv_24h = feat["rv_24h"].to_numpy()
    zscore = feat["zscore20"].to_numpy()

    equity_arr   = np.full(n, initial_capital, dtype=float)
    position_arr = np.zeros(n, dtype=float)

    cash              = initial_capital
    qty               = 0.0
    side              = 0
    entry_px          = 0.0
    stop_px           = 0.0
    entry_atr         = 0.0
    hh_since_entry    = 0.0
    ll_since_entry    = 0.0
    entry_idx         = -1
    bars_held         = 0
    cooldown          = 0
    fees_in_trade     = 0.0
    funding_in_trade  = 0.0
    entry_equity      = initial_capital
    entry_signal_type = "none"
    is_trend_trade    = False

    trades: List[Trade] = []

    def _entry_fee(position_qty: float, px: float) -> float:
        fee_rate = costs.fee_maker if costs.maker_mode else costs.fee_taker
        return abs(position_qty) * px * fee_rate

    def _exit_fee(qty_abs: float, px: float, is_stop: bool) -> float:
        if is_stop:
            fee_rate = costs.stop_fee_override
        else:
            fee_rate = costs.fee_maker if costs.maker_mode else costs.fee_taker
        return qty_abs * px * fee_rate

    def realize(t: int, exit_price: float, reason: str, is_stop: bool = False):
        nonlocal qty, side, entry_px, stop_px, entry_atr
        nonlocal hh_since_entry, ll_since_entry, entry_idx, bars_held
        nonlocal cash, fees_in_trade, funding_in_trade, cooldown, is_trend_trade

        e_fee = _exit_fee(abs(qty), exit_price, is_stop=is_stop)
        pnl_gross = qty * (exit_price - entry_px)
        cash += pnl_gross - e_fee
        total_fees = fees_in_trade + e_fee
        pnl_net = pnl_gross - total_fees - funding_in_trade

        trades.append(Trade(
            entry_idx=entry_idx,
            exit_idx=t,
            entry_time=idx[entry_idx],
            exit_time=idx[t],
            side=side,
            entry_price=entry_px,
            exit_price=exit_price,
            qty=abs(qty),
            notional=abs(qty) * entry_px,
            leverage=abs(qty) * entry_px / max(entry_equity, 1.0),
            fees_paid=total_fees,
            funding_paid=funding_in_trade,
            pnl_gross=pnl_gross,
            pnl_net=pnl_net,
            pnl_pct_equity=pnl_net / max(entry_equity, 1.0) * 100,
            reason=reason,
            bars_held=bars_held,
            signal_type=entry_signal_type,
        ))

        qty = 0.0; side = 0; entry_px = 0.0; stop_px = 0.0; entry_atr = 0.0
        hh_since_entry = 0.0; ll_since_entry = 0.0; entry_idx = -1; bars_held = 0
        fees_in_trade = 0.0; funding_in_trade = 0.0; is_trend_trade = False
        cooldown = params.cooldown_bars

    for t in range(1, n):

        if side != 0:
            bars_held += 1

            if is_trend_trade:
                if side > 0:
                    if high[t] > hh_since_entry:
                        hh_since_entry = high[t]
                    new_trail = hh_since_entry - params.trend_chandelier_mult * entry_atr
                    if new_trail > stop_px:
                        stop_px = new_trail
                else:
                    if low[t] < ll_since_entry:
                        ll_since_entry = low[t]
                    new_trail = ll_since_entry + params.trend_chandelier_mult * entry_atr
                    if new_trail < stop_px:
                        stop_px = new_trail

            stop_hit = (side > 0 and low[t] <= stop_px) or (side < 0 and high[t] >= stop_px)

            if stop_hit:
                fill = stop_px * (1 - costs.slippage * side)
                realize(t, fill, "stop", is_stop=True)
            else:
                time_stop_bars = (
                    params.trend_time_stop_bars if is_trend_trade else params.mr_time_stop_bars
                )

                if (not is_trend_trade) and not np.isnan(zscore[t]):
                    z = zscore[t]
                    mr_revert = (
                        (side > 0 and z >= -params.mr_z_exit_threshold)
                        or (side < 0 and z <= params.mr_z_exit_threshold)
                    )
                    if mr_revert:
                        fill = close[t]
                        realize(t, fill, "mr_revert", is_stop=False)

                if side != 0 and bars_held >= time_stop_bars:
                    fill = close[t]
                    realize(t, fill, "time", is_stop=False)

            if side != 0 and (t % funding_period_bars == 0):
                funding_flow = abs(qty) * close[t] * costs.funding_rate_8h
                if side > 0:
                    cash -= funding_flow
                    funding_in_trade += funding_flow
                else:
                    cash += funding_flow
                    funding_in_trade -= funding_flow

        if cooldown > 0:
            cooldown -= 1

        if side == 0 and cooldown == 0:
            sig = signal[t - 1]
            if (sig != 0
                    and not np.isnan(rv_24h[t - 1])
                    and rv_24h[t - 1] > 0
                    and not np.isnan(atr14[t - 1])):

                if costs.maker_mode and costs.fill_rate < 1.0:
                    if rng_fill.random() > costs.fill_rate:
                        continue

                rv   = rv_24h[t - 1]
                lev  = float(np.clip(params.target_vol / rv, params.min_leverage, params.max_leverage))

                if costs.maker_mode:
                    fill_open = open_[t]
                else:
                    fill_open = open_[t] * (1 + costs.slippage * sig)

                equity_now = cash
                notional   = equity_now * lev
                pos_qty    = sig * notional / fill_open
                e_fee      = _entry_fee(pos_qty, fill_open)

                this_sig_type = sig_type[t - 1]
                is_trend      = this_sig_type in ("long_trend", "short_trend")
                atr_ref       = atr14[t - 1]
                stop_mult     = params.trend_atr_stop_mult if is_trend else params.mr_atr_stop_mult
                stop          = fill_open - sig * stop_mult * atr_ref

                cash              -= e_fee
                qty               = pos_qty
                side              = sig
                entry_px          = fill_open
                stop_px           = stop
                entry_atr         = atr_ref
                hh_since_entry    = high[t]
                ll_since_entry    = low[t]
                entry_idx         = t
                bars_held         = 0
                fees_in_trade     = e_fee
                funding_in_trade  = 0.0
                entry_equity      = equity_now
                entry_signal_type = this_sig_type
                is_trend_trade    = is_trend

        unrealized = qty * (close[t] - entry_px) if side != 0 else 0.0
        equity_arr[t] = cash + unrealized
        position_arr[t] = qty

        if equity_arr[t] <= 0 and side != 0:
            fill = close[t] * (1 - costs.slippage * side)
            realize(t, fill, "liquidation", is_stop=True)
            equity_arr[t] = max(cash, 0.0)

    if side != 0:
        fill = close[-1]
        realize(n - 1, fill, "eod", is_stop=False)
        equity_arr[-1] = cash

    return {
        "equity":         pd.Series(equity_arr, index=idx, name="equity"),
        "position":       pd.Series(position_arr, index=idx, name="position"),
        "trades":         trades,
        "features":       feat,
        "initial_capital": initial_capital,
        "params":         params.to_dict(),
        "costs":          costs.__dict__,
    }


def trades_to_df(trades: List[Trade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    return pd.DataFrame([t.__dict__ for t in trades])
