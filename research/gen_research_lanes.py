
import argparse
import json
import os
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_SOURCE = os.path.join(HERE, "research_out", "results.json")
DEFAULT_OUTPUT = os.path.join(
    os.path.expanduser("~"),
    "source", "repos", "CryptoTrade", "CryptoTrade_papertrade",
    "paper_trade", "research_lanes.json",
)

def _ansi(code, text):
    return f"\033[{code}m{text}\033[0m"

GREEN  = lambda t: _ansi("32", t)
YELLOW = lambda t: _ansi("33", t)
CYAN   = lambda t: _ansi("36", t)
GRAY   = lambda t: _ansi("90", t)
BOLD   = lambda t: _ansi("1",  t)
RED    = lambda t: _ansi("31", t)

def _enable_ansi_windows():
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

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

PRESETS = {
    "strict": dict(
        min_oos_n=20, min_tstat=1.6, min_robust=0.3,
        ev_lcb_positive=True, min_wr=0.0, max_mdd=1.0,
    ),
    "moderate": dict(
        min_oos_n=10, min_tstat=1.0, min_robust=0.1,
        ev_lcb_positive=False, min_wr=0.0, max_mdd=1.0,
    ),
    "loose": dict(
        min_oos_n=5, min_tstat=0.0, min_robust=0.0,
        ev_lcb_positive=False, min_wr=0.0, max_mdd=1.0,
    ),
}

SORT_FIELDS = {
    "total":  lambda oos: oos.get("total", 0.0),
    "tstat":  lambda oos: oos.get("tstat", 0.0),
    "ev":     lambda oos: oos.get("ev", 0.0),
    "ev_lcb": lambda oos: oos.get("ev_lcb", 0.0),
    "sharpe": lambda oos: oos.get("trade_sharpe", oos.get("sharpe", 0.0)),
}


def filter_and_sort(data, *, min_oos_n, min_tstat, min_robust,
                    ev_lcb_positive, min_wr, max_mdd, sort_by):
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
        if ev_lcb_positive and oos.get("ev_lcb", 0.0) <= 0:
            continue
        valid.append(r)
    valid.sort(key=lambda r: sort_fn(r["oos"]), reverse=True)
    return valid


def split_params(raw):
    atr_mult = float(raw.get("atr_mult", 2.0))
    rr       = float(raw.get("rr", 2.0))
    strat_p  = {k: v for k, v in raw.items() if k not in _TOP_LEVEL_PARAM_KEYS}
    return strat_p, atr_mult, rr


def make_lane_id(symbol, timeframe, strategy, suffix=""):
    tf_upper = timeframe.upper().replace("M", "m")
    suf = f"_{suffix.upper()}" if suffix else ""
    return f"{strategy.upper()}_{symbol}_{tf_upper}{suf}"


def result_to_lane(r, rank, risk_pct, suffix=""):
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

    return {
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
            "n":      oos.get("n"),
            "wr":     round(oos.get("wr", 0.0), 4),
            "ev":     round(oos.get("ev", 0.0), 6),
            "tstat":  round(oos.get("tstat", 0.0), 3),
            "robust": round(r.get("robust", 0.0), 4),
            "total":  round(oos.get("total", 0.0), 4),
            "maxdd":  round(oos.get("maxdd", 0.0), 4),
        },
        "source": source,
    }


def _mdd_color(v):
    return RED if v >= 25 else YELLOW if v >= 15 else None


def print_table(candidates, existing_ids, show_n):
    header = (f"  {'#':>3}  {'Lane ID':<38}  {'OOS%':>7}  {'n':>4}  "
              f"{'tstat':>6}  {'robust':>6}  {'ev_lcb':>8}  {'MDD%':>6}  CI  note")
    print()
    print(BOLD(header))
    print("  " + "─" * (len(header) - 2))

    for rank, r in candidates[:show_n]:
        oos      = r["oos"]
        lane_id  = make_lane_id(r["symbol"], r["interval"], r["strategy"])
        already  = lane_id in existing_ids

        total_pct = oos.get("total", 0.0) * 100
        n         = oos.get("n", 0)
        tstat     = oos.get("tstat", 0.0)
        robust    = r.get("robust", 0.0)
        ev_lcb    = oos.get("ev_lcb", 0.0)
        mdd_pct   = oos.get("maxdd", 0.0) * 100
        ci        = "✓" if oos.get("ci_excludes_zero") else "·"

        cols = {
            "rank":   f"{rank:>3}",
            "id":     f"{lane_id:<38}",
            "total":  f"{'+' if total_pct >= 0 else ''}{total_pct:.1f}%".rjust(7),
            "n":      f"{n:>4}",
            "tstat":  f"{tstat:>6.2f}",
            "robust": f"{robust:>6.2f}",
            "ev_lcb": f"{ev_lcb:>+8.4f}",
            "mdd":    f"{mdd_pct:.1f}%".rjust(6),
            "ci":     ci,
        }

        if already:
            line = "  " + "  ".join(cols[k] for k in
                                    ("rank", "id", "total", "n", "tstat", "robust", "ev_lcb", "mdd", "ci"))
            print(GRAY(line + "  [已有]"))
            continue
        n_c      = YELLOW(cols["n"]) if n < 15 else cols["n"]
        tstat_c  = (RED if tstat < 1.0 else YELLOW if tstat < 1.6 else GREEN)(cols["tstat"])
        robust_c = (RED if robust < 0.1 else YELLOW if robust < 0.3 else str)(cols["robust"])
        ev_lcb_c = (GREEN if ev_lcb > 0 else GRAY)(cols["ev_lcb"])
        _mc      = _mdd_color(mdd_pct)
        mdd_c    = _mc(cols["mdd"]) if _mc else cols["mdd"]
        ci_c     = GREEN(ci) if ci == "✓" else GRAY(ci)
        print(f"  {cols['rank']}  {cols['id']}  {cols['total']}  {n_c}  "
              f"{tstat_c}  {robust_c}  {ev_lcb_c}  {mdd_c}  {ci_c}")

    if len(candidates) > show_n:
        print(GRAY(f"\n  … 另有 {len(candidates) - show_n} 筆未顯示（用 --show all 展開）"))
    print()


def parse_selection(s, max_rank):
    s = s.strip()
    if s.lower() == "q":
        return None
    if s.lower() == "all":
        return set(range(1, max_rank + 1))
    selected = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            selected.update(range(int(lo), int(hi) + 1))
        else:
            selected.add(int(part))
    return selected


_CHECKLIST_FALLBACK = "_fallback_"


def _checklist_select(visible, existing_ids):
    if not visible:
        return _CHECKLIST_FALLBACK

    _cleanup = None
    try:
        import msvcrt as _m
        def _read_key():
            ch = _m.getwch()
            if ch in ('\xe0', '\x00'):
                ch2 = _m.getwch()
                if ch2 == 'H': return 'up'
                if ch2 == 'P': return 'down'
                return None
            return ch
    except ImportError:
        try:
            import tty as _tty, termios as _termios
            _fd = sys.stdin.fileno()
            _old = _termios.tcgetattr(_fd)
            _tty.setraw(_fd)
            _cleanup = lambda: _termios.tcsetattr(_fd, _termios.TCSADRAIN, _old)
            def _read_key():
                ch = sys.stdin.read(1)
                if ch == '\x1b':
                    ch2 = sys.stdin.read(1)
                    if ch2 == '[':
                        ch3 = sys.stdin.read(1)
                        if ch3 == 'A': return 'up'
                        if ch3 == 'B': return 'down'
                return ch
        except Exception:
            return _CHECKLIST_FALLBACK

    def _render(cursor, checked):
        lines = []
        lines.append(BOLD("  選擇要加入的 Lane（↑↓ 移動，Space 勾選，Enter 確認，A 全選，N 清除，Q 取消）"))
        lines.append("")
        for i, (rank, r) in enumerate(visible):
            lane_id = make_lane_id(r["symbol"], r["interval"], r["strategy"])
            already = lane_id in existing_ids
            oos_pct = r["oos"].get("total", 0.0) * 100
            ptr = "►" if i == cursor else " "
            box = "[x]" if rank in checked else "[ ]"
            pct_str = f"{'+' if oos_pct >= 0 else ''}{oos_pct:.1f}%"
            line = f"  {ptr} {box}  #{rank:>2}  {lane_id:<40}  {pct_str:>7}"
            if already:
                line = GRAY(line + "  [已有]")
            lines.append(line)
        lines.append("")
        lines.append(GRAY(f"  已選 {len(checked)} / {len(visible)} 筆"))
        return lines

    cursor, checked = 0, set()
    init = _render(cursor, checked)
    n = len(init)
    print("\n".join(init), flush=True)

    try:
        while True:
            key = _read_key()
            if key == 'up':
                cursor = (cursor - 1) % len(visible)
            elif key == 'down':
                cursor = (cursor + 1) % len(visible)
            elif key == ' ':
                rank = visible[cursor][0]
                checked.discard(rank) if rank in checked else checked.add(rank)
            elif key in ('a', 'A'):
                checked = {rank for rank, _ in visible}
            elif key in ('n', 'N', 'c', 'C'):
                checked = set()
            elif key in ('\r', '\n'):
                return checked
            elif key in ('q', 'Q', '\x1b'):
                return None
            else:
                continue
            sys.stdout.write(f"\x1b[{n}A" + "\n".join(_render(cursor, checked)) + "\n")
            sys.stdout.flush()
    finally:
        if _cleanup:
            _cleanup()


def load_existing(output_path):
    if not os.path.exists(output_path):
        return [], set()
    try:
        obj = json.load(open(output_path, encoding="utf-8"))
        portfolio = obj.get("portfolio", []) if isinstance(obj, dict) else obj
        ids = {s.get("id") for s in portfolio if isinstance(s, dict)}
        return portfolio, ids
    except Exception:
        return [], set()


def write_output(output_path, lanes, args_meta, overwrite, existing_lanes):
    merged = [] if overwrite else list(existing_lanes)
    existing_ids = {s.get("id") for s in merged}
    added = []
    for lane in lanes:
        if lane["id"] not in existing_ids:
            merged.append(lane)
            added.append(lane["id"])

    obj = {
        "_readme": (
            f"研究 lane({datetime.now(timezone.utc).strftime('%Y-%m-%d')},"
            "由 backtst/gen_research_lanes.py 生成)。"
            "獨立 additive 來源,**絕不寫入 Champion stock_portfolio.json**。"
            f"僅在 guards.json `research_lanes: true` 時載入。"
            f"risk_pct={args_meta['risk_pct']}(低於 Champion 0.01,定位為觀察期)。"
        ),
        "_generated": {**args_meta, "timestamp": datetime.now(timezone.utc).isoformat()},
        "portfolio": merged,
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    return merged, added


def build_parser():
    p = argparse.ArgumentParser(
        description="互動式選取 research 結果，遷移進 paper_trade/research_lanes.json",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--source",    default=DEFAULT_SOURCE, metavar="PATH", help="results.json 路徑")
    p.add_argument("--output",    default=DEFAULT_OUTPUT, metavar="PATH", help="輸出 JSON 路徑")
    p.add_argument("--preset",    choices=["strict", "moderate", "loose"], default="moderate",
                   help="篩選門檻預設組合（預設 moderate）")
    p.add_argument("--min-oos-n",      type=int,   default=None, metavar="N")
    p.add_argument("--min-tstat",      type=float, default=None, metavar="F")
    p.add_argument("--min-robust",     type=float, default=None, metavar="F")
    p.add_argument("--min-wr",         type=float, default=None, metavar="F")
    p.add_argument("--max-mdd",        type=float, default=None, metavar="F")
    p.add_argument("--ev-lcb-positive", action="store_true", default=None,
                   help="只顯示 ev_lcb > 0 的候選（--preset strict 時自動啟用）")
    p.add_argument("--sort-by", choices=list(SORT_FIELDS), default="total")
    p.add_argument("--show",    default="30", metavar="N|all",
                   help="顯示前 N 名候選（預設 30，'all' 全部）")
    p.add_argument("--append",    dest="mode", action="store_const", const="append")
    p.add_argument("--overwrite", dest="mode", action="store_const", const="overwrite")
    p.set_defaults(mode="append")
    p.add_argument("--risk-pct",  type=float, default=0.0025, metavar="F")
    p.add_argument("--id-suffix", default="",               metavar="S")
    p.add_argument("--auto",      default=None,             metavar="SEL",
                   help="跳過互動，直接套用選取（如 '1-3,5' 或 'all'）")
    p.add_argument("--dry-run",   action="store_true",      help="只印預覽，不寫檔")
    return p


def resolve_filters(args):
    base = dict(PRESETS[args.preset])
    if args.min_oos_n      is not None: base["min_oos_n"]       = args.min_oos_n
    if args.min_tstat      is not None: base["min_tstat"]       = args.min_tstat
    if args.min_robust     is not None: base["min_robust"]      = args.min_robust
    if args.min_wr         is not None: base["min_wr"]          = args.min_wr
    if args.max_mdd        is not None: base["max_mdd"]         = args.max_mdd
    if args.ev_lcb_positive:            base["ev_lcb_positive"] = True
    return base


def main():
    _enable_ansi_windows()
    args = build_parser().parse_args()

    if not os.path.exists(args.source):
        print(RED(f"[錯誤] 找不到 source: {args.source}"), file=sys.stderr)
        sys.exit(1)
    data = json.load(open(args.source, encoding="utf-8", errors="replace"))

    filters = resolve_filters(args)
    filtered = filter_and_sort(data, sort_by=args.sort_by, **filters)

    show_n = len(filtered) if args.show.lower() == "all" else int(args.show)

    existing_lanes, existing_ids = load_existing(args.output)

    print()
    print(BOLD(f"[篩選] {len(data)} 筆 → {len(filtered)} 筆有效 OOS（preset={args.preset}，sort={args.sort_by}）"))
    if existing_lanes:
        print(GRAY(f"[現有] {args.output} 已有 {len(existing_lanes)} 條 lane"))
    filter_line = (
        f"  min_oos_n={filters['min_oos_n']}  min_tstat={filters['min_tstat']}"
        f"  min_robust={filters['min_robust']}  ev_lcb_positive={filters['ev_lcb_positive']}"
    )
    print(GRAY(filter_line))

    candidates = [(i + 1, r) for i, r in enumerate(filtered)]
    print_table(candidates, existing_ids, show_n)

    if not candidates:
        print(YELLOW("[提示] 沒有符合條件的候選，試試 --preset loose"))
        return

    if args.auto is not None:
        sel_str = args.auto
        print(f"[auto] 選取: {sel_str!r}")
        selected_ranks = parse_selection(sel_str, len(candidates))
    elif sys.stdin.isatty():
        result = _checklist_select(candidates[:show_n], existing_ids)
        if result == _CHECKLIST_FALLBACK:
            try:
                sel_str = input(
                    f"選擇要加入的策略 "
                    f"(範例: 1-3,5,8 | all | q 取消) [{len(candidates)} 筆可選]: "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[取消]")
                return
            selected_ranks = parse_selection(sel_str, len(candidates))
        elif result is None:
            print("[取消]")
            return
        else:
            selected_ranks = result
    else:
        try:
            sel_str = input(
                f"選擇要加入的策略 "
                f"(範例: 1-3,5,8 | all | q 取消) [{len(candidates)} 筆可選]: "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[取消]")
            return
        selected_ranks = parse_selection(sel_str, len(candidates))

    if selected_ranks is None:
        print("[取消]")
        return
    if not selected_ranks:
        print(YELLOW("[提示] 未選任何項目"))
        return

    chosen = [(rank, r) for rank, r in candidates if rank in selected_ranks]
    if not chosen:
        print(YELLOW("[提示] 選取範圍超出候選清單"))
        return

    lanes_to_add = [result_to_lane(r, rank, args.risk_pct, args.id_suffix) for rank, r in chosen]
    new_lanes    = [l for l in lanes_to_add if l["id"] not in existing_ids]
    dup_lanes    = [l for l in lanes_to_add if l["id"] in existing_ids]

    print(BOLD(f"\n[預覽] 選取 {len(lanes_to_add)} 條 lane（risk_pct={args.risk_pct}）："))
    for lane in new_lanes:
        oos = lane["oos"]
        total_pct = oos["total"] * 100
        print(f"  {GREEN('✓')} {lane['id']:<40} "
              f"OOS {'+' if total_pct >= 0 else ''}{total_pct:.1f}%  "
              f"tstat={oos['tstat']:.2f}  robust={oos['robust']:.2f}")
    for lane in dup_lanes:
        print(f"  {GRAY('–')} {GRAY(lane['id']+'  [已有，跳過]')}")

    if not new_lanes:
        print(YELLOW("[提示] 所選項目已全部存在於輸出檔，無需更新"))
        return

    mode_str = "覆寫（清空重寫）" if args.mode == "overwrite" else f"append（保留現有 {len(existing_lanes)} 條，再加 {len(new_lanes)} 條）"
    print(f"\n寫入模式：{mode_str}")
    print(f"輸出路徑：{args.output}")

    if args.dry_run:
        print(YELLOW("\n[dry-run] 不寫檔"))
        return

    if args.auto is None:
        try:
            confirm = input("確認? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n[取消]")
            return
        if confirm != "y":
            print("[取消]")
            return
    else:
        print("[auto] 直接寫入（--auto 模式跳過確認）")

    args_meta = {
        "source":    args.source,
        "preset":    args.preset,
        "sort_by":   args.sort_by,
        "risk_pct":  args.risk_pct,
        **{k: filters[k] for k in ("min_oos_n", "min_tstat", "min_robust", "ev_lcb_positive")},
    }
    merged, added = write_output(
        args.output, new_lanes, args_meta,
        overwrite=(args.mode == "overwrite"),
        existing_lanes=existing_lanes,
    )
    print(GREEN(f"\n[完成] {args.output} 現有 {len(merged)} 條 lane（本次新增 {len(added)} 條）"))
    print(GRAY("[提示] 啟用: guards.json 設 \"research_lanes\": true → 重啟 bot"))


if __name__ == "__main__":
    main()
