
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def compute_metrics(bt: Dict[str, Any]) -> Dict[str, Any]:
    equity: pd.Series = bt["equity"]
    trades = bt["trades"]
    initial_cap: float = bt["initial_capital"]

    if len(equity) >= 2:
        total_seconds = (equity.index[-1] - equity.index[0]).total_seconds()
        years = max(total_seconds / (365.25 * 24 * 3600), 1e-6)
    else:
        years = 1.0

    daily_eq = equity.resample("D").last().ffill()
    daily_ret = daily_eq.pct_change().dropna()

    total_return = (equity.iloc[-1] / initial_cap - 1) * 100
    cagr = ((equity.iloc[-1] / initial_cap) ** (1.0 / years) - 1) * 100

    ann_vol = float(daily_ret.std() * np.sqrt(252) * 100) if len(daily_ret) > 1 else 0.0

    if len(daily_ret) > 1 and daily_ret.std() > 0:
        sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(252))
    else:
        sharpe = None

    neg_ret = daily_ret[daily_ret < 0]
    downside_std = float(neg_ret.std() * np.sqrt(252)) if len(neg_ret) > 1 else 0.0
    sortino = float(daily_ret.mean() * 252 / downside_std) if downside_std > 0 else None

    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max.replace(0.0, np.nan) * 100
    max_dd = float(drawdown.min())

    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else None

    var_95 = float(np.percentile(daily_ret * 100, 5)) if len(daily_ret) > 5 else 0.0
    tail_ret = daily_ret[daily_ret <= np.percentile(daily_ret, 5)] if len(daily_ret) > 5 else pd.Series(dtype=float)
    cvar_95 = float(tail_ret.mean() * 100) if len(tail_ret) > 0 else 0.0

    summary = {
        "initial_capital": initial_cap,
        "final_equity": float(equity.iloc[-1]),
        "total_return_pct": float(total_return),
        "cagr_pct": float(cagr),
        "annualized_vol_pct": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown_pct": max_dd,
        "calmar_ratio": calmar,
        "var_95_daily_pct": var_95,
        "cvar_95_daily_pct": cvar_95,
        "return_skew": float(daily_ret.skew()) if len(daily_ret) > 3 else 0.0,
        "return_kurt": float(daily_ret.kurtosis()) if len(daily_ret) > 3 else 0.0,
    }

    if trades:
        tdf = _trades_to_df(trades)
        wins = tdf[tdf["pnl_net"] > 0]
        losses = tdf[tdf["pnl_net"] <= 0]

        hit_rate = len(wins) / len(tdf) * 100
        avg_win = float(wins["pnl_net"].mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses["pnl_net"].mean()) if len(losses) > 0 else 0.0

        total_profit = float(wins["pnl_net"].sum())
        total_loss = float(abs(losses["pnl_net"].sum()))
        pf = float(total_profit / total_loss) if total_loss > 0 else None

        trade_metrics = {
            "n_trades": len(tdf),
            "hit_rate_pct": float(hit_rate),
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": pf,
            "expectancy_per_trade": float(tdf["pnl_net"].mean()),
            "avg_bars_held": float(tdf["bars_held"].mean()),
            "total_fees_paid": float(tdf["fees_paid"].sum()),
            "total_funding_paid": float(tdf["funding_paid"].sum()),
        }

        by_reason = {}
        for reason, grp in tdf.groupby("reason"):
            by_reason[str(reason)] = {
                "count": int(len(grp)),
                "avg_pnl": round(float(grp["pnl_net"].mean()), 2),
                "win_rate": round(float((grp["pnl_net"] > 0).mean() * 100), 2),
            }

        by_side = {}
        for side_val, side_name in [(-1, "short"), (1, "long")]:
            grp = tdf[tdf["side"] == side_val]
            if len(grp) > 0:
                by_side[side_name] = {
                    "count": int(len(grp)),
                    "total_pnl": round(float(grp["pnl_net"].sum()), 2),
                    "avg_pnl": round(float(grp["pnl_net"].mean()), 2),
                    "win_rate": round(float((grp["pnl_net"] > 0).mean() * 100), 2),
                }

        by_signal = {}
        for st, grp in tdf.groupby("signal_type"):
            by_signal[str(st)] = {
                "count": int(len(grp)),
                "total_pnl": round(float(grp["pnl_net"].sum()), 2),
                "avg_pnl": round(float(grp["pnl_net"].mean()), 2),
                "win_rate": round(float((grp["pnl_net"] > 0).mean() * 100), 2),
            }
    else:
        trade_metrics = {"n_trades": 0, "hit_rate_pct": 0.0, "profit_factor": None,
                         "expectancy_per_trade": 0.0, "avg_bars_held": 0.0,
                         "total_fees_paid": 0.0, "total_funding_paid": 0.0}
        by_reason = {}
        by_side = {}
        by_signal = {}

    return {
        "summary": summary,
        "trades": trade_metrics,
        "by_reason": by_reason,
        "by_side": by_side,
        "by_signal": by_signal,
    }


def _trades_to_df(trades) -> pd.DataFrame:
    return pd.DataFrame([t.__dict__ for t in trades])


def format_summary(metrics: Dict[str, Any]) -> str:
    s = metrics["summary"]
    t = metrics["trades"]
    pf = t.get("profit_factor")
    pf_str = f"{pf:.3f}" if pf is not None else "  inf / N/A"
    sharpe_str = f"{s['sharpe_ratio']:.3f}" if s["sharpe_ratio"] is not None else "    N/A"
    calmar_str = f"{s['calmar_ratio']:.3f}" if s["calmar_ratio"] is not None else "    N/A"
    lines = [
        f"  Total Return  : {s['total_return_pct']:>8.2f}%",
        f"  CAGR          : {s['cagr_pct']:>8.2f}%",
        f"  Ann. Vol      : {s['annualized_vol_pct']:>8.2f}%",
        f"  Sharpe        : {sharpe_str:>8}",
        f"  Max DD        : {s['max_drawdown_pct']:>8.2f}%",
        f"  Calmar        : {calmar_str:>8}",
        f"  Trades        : {t.get('n_trades', 0):>8}",
        f"  Hit Rate      : {t.get('hit_rate_pct', 0):>8.1f}%",
        f"  Profit Factor : {pf_str:>8}",
        f"  Expectancy/$  : {t.get('expectancy_per_trade', 0):>8.2f}",
        f"  Avg Hold(bars): {t.get('avg_bars_held', 0):>8.1f}",
        f"  Fees Paid     : {t.get('total_fees_paid', 0):>8.2f}",
        f"  Funding Net   : {t.get('total_funding_paid', 0):>8.2f}",
    ]
    return "\n".join(lines)
