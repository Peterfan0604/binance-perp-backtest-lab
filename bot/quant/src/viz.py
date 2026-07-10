
from __future__ import annotations

import os
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd


_STYLE = {
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#1a1d27",
    "axes.edgecolor": "#333344",
    "axes.labelcolor": "#ccccdd",
    "axes.titlecolor": "#eeeeff",
    "xtick.color": "#888899",
    "ytick.color": "#888899",
    "text.color": "#ccccdd",
    "grid.color": "#252538",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.2,
    "font.size": 9,
}


def _apply_style():
    for k, v in _STYLE.items():
        plt.rcParams[k] = v


def plot_equity(metrics: Dict[str, Any], bt: Dict[str, Any], path: str):
    _apply_style()
    equity: pd.Series = bt["equity"]
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max * 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1]})
    fig.subplots_adjust(hspace=0.05)

    s = metrics["summary"]
    title = (
        f"Equity | TR={s['total_return_pct']:.1f}%  "
        f"Sharpe={s['sharpe_ratio']:.2f}" if s["sharpe_ratio"] is not None
        else f"Equity | TR={s['total_return_pct']:.1f}%  Sharpe=N/A"
    )
    ax1.set_title(title, pad=6)
    ax1.plot(equity.index, equity.values, color="#5b9bd5", lw=1.2)
    ax1.set_ylabel("Equity ($)")
    ax1.grid(True, alpha=0.4)

    ax2.fill_between(drawdown.index, drawdown.values, 0, color="#c0392b", alpha=0.6)
    ax2.set_ylabel("DD (%)")
    ax2.set_xlabel("")
    ax2.grid(True, alpha=0.4)

    plt.savefig(path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_monthly_heatmap(metrics: Dict[str, Any], bt: Dict[str, Any], path: str):
    _apply_style()
    equity: pd.Series = bt["equity"]
    monthly = equity.resample("ME").last()
    monthly_ret = monthly.pct_change().dropna() * 100

    if len(monthly_ret) == 0:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "Insufficient data for heatmap", ha="center", va="center")
        plt.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return

    df_pivot = pd.DataFrame({
        "year": monthly_ret.index.year,
        "month": monthly_ret.index.month,
        "ret": monthly_ret.values,
    })
    pivot = df_pivot.pivot(index="year", columns="month", values="ret")

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, ax = plt.subplots(figsize=(12, max(3, len(pivot) * 0.8)))
    vmax = max(abs(pivot.values[~np.isnan(pivot.values)]).max(), 1)
    cmap = plt.cm.RdYlGn
    im = ax.imshow(pivot.values, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([month_names[m - 1] for m in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Monthly Returns (%)")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                        fontsize=7, color="black" if abs(v) < vmax * 0.6 else "white")

    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_trade_distribution(bt: Dict[str, Any], path: str):
    _apply_style()
    trades = bt["trades"]
    if not trades:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No trades", ha="center", va="center")
        plt.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return

    tdf = pd.DataFrame([t.__dict__ for t in trades])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle(f"Trade Analysis  (n={len(tdf)})", fontsize=10)

    ax = axes[0]
    wins = tdf[tdf["pnl_net"] > 0]["pnl_net"]
    losses = tdf[tdf["pnl_net"] <= 0]["pnl_net"]
    bins = np.linspace(tdf["pnl_net"].min(), tdf["pnl_net"].max(), 30)
    ax.hist(wins, bins=bins, color="#27ae60", alpha=0.7, label=f"Win ({len(wins)})")
    ax.hist(losses, bins=bins, color="#c0392b", alpha=0.7, label=f"Loss ({len(losses)})")
    ax.axvline(0, color="#888899", lw=1)
    ax.set_title("PnL Distribution ($)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)

    ax = axes[1]
    ax.hist(tdf["bars_held"], bins=30, color="#5b9bd5", alpha=0.8)
    ax.set_title("Hold Time (bars)")
    ax.axvline(tdf["bars_held"].mean(), color="#f39c12", lw=1.5, linestyle="--",
               label=f"Avg={tdf['bars_held'].mean():.1f}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)

    ax = axes[2]
    reason_pnl = tdf.groupby("reason")["pnl_net"].agg(["sum", "count"])
    colors_map = {"mr_revert": "#27ae60", "stop": "#c0392b", "time": "#f39c12",
                  "eod": "#8e44ad", "liquidation": "#e74c3c"}
    bar_colors = [colors_map.get(r, "#5b9bd5") for r in reason_pnl.index]
    ax.bar(reason_pnl.index, reason_pnl["sum"], color=bar_colors, alpha=0.85)
    ax.set_title("PnL by Exit Reason ($)")
    for i, (r, row) in enumerate(reason_pnl.iterrows()):
        ax.text(i, row["sum"] + (abs(row["sum"]) * 0.02),
                f"n={int(row['count'])}", ha="center", fontsize=7)
    ax.axhline(0, color="#888899", lw=0.8)
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_price_with_trades(bt: Dict[str, Any], path: str, max_bars: int = 3000):
    _apply_style()
    feat: pd.DataFrame = bt["features"]
    trades = bt["trades"]

    display = feat.tail(max_bars)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(display.index, display["close"].values, color="#5b9bd5", lw=0.8, label="Close")

    if trades:
        tdf = pd.DataFrame([t.__dict__ for t in trades])
        for _, row in tdf.iterrows():
            if row["entry_time"] in display.index or row["exit_time"] in display.index:
                color = "#27ae60" if row["side"] == 1 else "#e74c3c"
                marker = "^" if row["side"] == 1 else "v"
                try:
                    ax.scatter(row["entry_time"], row["entry_price"],
                               color=color, marker=marker, s=40, zorder=5)
                    ax.scatter(row["exit_time"], row["exit_price"],
                               color="#f39c12", marker="x", s=30, zorder=5)
                except Exception:
                    pass

    ax.set_title(f"Price + Trades (last {max_bars} bars)")
    ax.set_ylabel("Price")
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
