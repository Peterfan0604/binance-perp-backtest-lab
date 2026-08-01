
import argparse
import json
import os
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)

DEFAULT_SOURCE = os.path.join(
    os.path.expanduser("~"),
    "Documents", "Claude", "Projects", "Financial Analysis",
    "binanceTradeGUI", "backtst", "research_out", "results.json",
)
DEFAULT_OUTPUT = os.path.join(REPO_ROOT, "paper_trade", "research_lanes.json")

FAMILY_MAP = {
    "supertrend":    "trend",
    "donchian":      "trend",
    "ema_cross":     "trend",
    "roc_mom":       "momentum",
    "squeeze":       "volatility",
    "rsi2":          "mean_reversion",
    "rsi":           "mean_reversion",
    "wick_rsi":      "mean_reversion",
    "bbands":        "mean_reversion",
    "funding_trend": "funding",
}

_TOP_LEVEL_PARAM_KEYS = {"atr_mult", "rr"}

SORT_FIELDS = {
    "total":  lambda oos: oos.get("total", 0.0),
    "tstat":  lambda oos: oos.get("tstat", 0.0),
    "ev":     lambda oos: oos.get("ev", 0.0),
    "ev_lcb": lambda oos: oos.get("ev_lcb", 0.0),
    "sharpe": lambda oos: oos.get("trade_sharpe", oos.get("sharpe", 0.0)),
}


def split_params(raw: dict) -> tuple[dict, float, float]:
    atr_mult = float(raw.get("atr_mult", 2.0))
    rr       = float(raw.get("rr", 2.0))
    strat_p  = {k: v for k, v in raw.items() if k not in _TOP_LEVEL_PARAM_KEYS}
    return strat_p, atr_mult, rr


def make_lane_id(symbol: str, timeframe: str, strategy: str, suffix: str = "") -> str:
    tf_upper = timeframe.upper().replace("M", "m")
    suf = f"_{suffix.upper()}" if suffix else ""
    return f"{strategy.upper()}_{symbol}_{tf_upper}{suf}"


def result_to_lane(r: dict, rank: int, risk_pct: float, suffix: str = "") -> dict:
    symbol   = r["symbol"]
    tf       = r["interval"]
    strategy = r["strategy"]
    oos      = r["oos"]
    exit_    = r.get("exit", {})
    raw_p    = r.get("params", {})

    strat_params, atr_mult, rr = split_params(raw_p)
    family = FAMILY_MAP.get(strategy, strategy)

    total_pct = oos.get("total", 0.0) * 100
    sign = "+" if total_pct >= 0 else ""
    source = (
        f"results.json rank={rank} | oos_total={sign}{total_pct:.1f}% "
        f"n={oos.get('n')} tstat={oos.get('tstat', 0):.2f} robust={r.get('robust', 0):.3f} "
        f"| generated {datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    )

    lane = {
        "id":            make_lane_id(symbol, tf, strategy, suffix),
        "symbol":        symbol,
        "timeframe":     tf,
        "strategy":      strategy,
        "family":        family,
        "side":          "both",
        "params":        strat_params,
        "atr_mult":      atr_mult,
        "rr":            rr,
        "exit_mode":     exit_.get("exit_mode", "fixed"),
        "be_trigger":    float(exit_.get("be_trigger", 0.0)),
        "trail_k":       float(exit_.get("trail_k", 0.0)),
        "max_hold_bars": 48,
        "risk_pct":      risk_pct,
        "regime_gate":   {},
        "oos": {
            "n":       oos.get("n"),
            "wr":      round(oos.get("wr", 0.0), 4),
            "ev":      round(oos.get("ev", 0.0), 6),
            "tstat":   round(oos.get("tstat", 0.0), 3),
            "robust":  round(r.get("robust", 0.0), 4),
            "total":   round(oos.get("total", 0.0), 4),
            "maxdd":   round(oos.get("maxdd", 0.0), 4),
        },
        "source": source,
    }
    return lane


def filter_and_sort(
    data: list[dict],
    *,
    min_oos_n: int,
    min_tstat: float,
    min_robust: float,
    min_wr: float,
    max_mdd: float,
    sort_by: str,
) -> list[dict]:
    sort_fn = SORT_FIELDS.get(sort_by, SORT_FIELDS["total"])
    valid = []
    for r in data:
        oos = r.get("oos")
        if not oos or not isinstance(oos, dict):
            continue
        if oos.get("n", 0) < min_oos_n:
            continue
        if oos.get("tstat", 0.0) < min_tstat:
            continue
        if r.get("robust", 0.0) < min_robust:
            continue
        if oos.get("wr", 0.0) < min_wr:
            continue
        if oos.get("maxdd", 1.0) > max_mdd:
            continue
        valid.append(r)
    valid.sort(key=lambda r: sort_fn(r["oos"]), reverse=True)
    return valid


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="從 research results.json 生成 paper_trade/research_lanes.json",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--source",    default=DEFAULT_SOURCE, help="results.json 路徑")
    p.add_argument("--output",    default=DEFAULT_OUTPUT, help="輸出 JSON 路徑")
    p.add_argument("--top",       type=int,   default=10,    metavar="N",   help="取前 N 名 (預設 10)")
    p.add_argument("--risk-pct",  type=float, default=0.0025, metavar="F",  help="每筆風險比例 (預設 0.0025)")
    p.add_argument("--min-oos-n", type=int,   default=10,    metavar="N",   help="最少 OOS 筆數 (預設 10)")
    p.add_argument("--min-tstat", type=float, default=0.0,   metavar="F",   help="最低 t-stat (預設 0)")
    p.add_argument("--min-robust",type=float, default=0.0,   metavar="F",   help="最低 robust (預設 0)")
    p.add_argument("--min-wr",    type=float, default=0.0,   metavar="F",   help="最低勝率 (預設 0)")
    p.add_argument("--max-mdd",   type=float, default=1.0,   metavar="F",   help="最大 MDD 上限 (預設 1.0=無限制)")
    p.add_argument("--sort-by",   choices=list(SORT_FIELDS), default="total", help="排序欄位 (預設 total)")
    p.add_argument("--id-suffix", default="",              metavar="S",   help="lane id 後綴 (如 RES)")
    p.add_argument("--dry-run",   action="store_true",                    help="只印、不寫檔")
    return p


def main():
    args = build_parser().parse_args()

    if not os.path.exists(args.source):
        print(f"[ERROR] 找不到 source: {args.source}", file=sys.stderr)
        sys.exit(1)

    print(f"[gen] 讀取 {args.source}")
    data = json.load(open(args.source, encoding="utf-8", errors="replace"))
    print(f"[gen] 共 {len(data)} 筆")

    filtered = filter_and_sort(
        data,
        min_oos_n=args.min_oos_n,
        min_tstat=args.min_tstat,
        min_robust=args.min_robust,
        min_wr=args.min_wr,
        max_mdd=args.max_mdd,
        sort_by=args.sort_by,
    )
    print(f"[gen] 篩後 {len(filtered)} 筆 (min_oos_n={args.min_oos_n}, min_tstat={args.min_tstat})")

    top = filtered[: args.top]
    lanes = []
    for rank, r in enumerate(top, 1):
        lane = result_to_lane(r, rank, args.risk_pct, args.id_suffix)
        lanes.append(lane)
        oos = r["oos"]
        total_pct = oos.get("total", 0) * 100
        sign = "+" if total_pct >= 0 else ""
        print(
            f"  [{rank:2d}] {lane['id']:<40s} "
            f"OOS={sign}{total_pct:.1f}% n={oos.get('n')} "
            f"tstat={oos.get('tstat', 0):.2f} robust={r.get('robust', 0):.2f}"
        )

    output_obj = {
        "_readme": (
            f"研究 lane({datetime.now(timezone.utc).strftime('%Y-%m-%d')},由 tmp/gen_research_lanes.py 生成)。"
            "獨立 additive 來源,**絕不寫入 Champion stock_portfolio.json**。"
            "僅在 guards.json `research_lanes: true` 時載入。"
            f"risk_pct={args.risk_pct}(低於 Champion 0.01,定位為觀察期)。"
        ),
        "_generated": {
            "source":    args.source,
            "top_n":     args.top,
            "sort_by":   args.sort_by,
            "min_oos_n": args.min_oos_n,
            "min_tstat": args.min_tstat,
            "risk_pct":  args.risk_pct,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        "portfolio": lanes,
    }

    if args.dry_run:
        print("\n[dry-run] 不寫檔,以下為預覽:")
        print(json.dumps(output_obj, indent=2, ensure_ascii=False))
        return

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_obj, f, indent=2, ensure_ascii=False)
    print(f"\n[gen] 已寫入 {args.output} ({len(lanes)} 條 lane)")
    print("[gen] 啟用方式: guards.json 設 \"research_lanes\": true → 重啟 bot")


if __name__ == "__main__":
    main()
