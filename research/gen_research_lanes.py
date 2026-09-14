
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
_BOT_ROOT = os.path.join(
    os.path.expanduser("~"),
    "source", "repos", "CryptoTrade", "CryptoTrade_papertrade",
)
DEFAULT_STATE_PATH  = os.path.join(_BOT_ROOT, "logs", "live_paper_state.json")
DEFAULT_LIVE_OUTPUT = os.path.join(HERE, "research_out", "stock_portfolio.json")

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
    s = s.lstrip("﻿").strip()
    if s.lower() == "q":
        return None
    if s.lower() == "all":
        return set(range(1, max_rank + 1))
    selected = set()
    try:
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-", 1)
                selected.update(range(int(lo), int(hi) + 1))
            else:
                selected.add(int(part))
    except ValueError:
        print(YELLOW(f"[?] 無法解析選取: {s!r}"))
        return None
    return selected


_CHECKLIST_FALLBACK = "_fallback_"


def _checklist_select(visible, existing_ids, _get_id=None, _fmt_score=None,
                      _title="選擇要加入的 Lane"):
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

    import shutil
    try:
        _term_rows = shutil.get_terminal_size().lines
    except Exception:
        _term_rows = 25
    view_h = max(3, min(_term_rows - 7, len(visible)))

    def _render(cursor, checked, offset):
        lines = []
        lines.append(BOLD(f"  {_title}（↑↓ 移動，Space 勾選，Enter 確認，A 全選，N 清除，Q 取消）"))
        above = offset
        below = max(0, len(visible) - (offset + view_h))
        lines.append(GRAY(f"  ▲ 上面還有 {above} 條") if above else "")
        for i in range(offset, min(offset + view_h, len(visible))):
            rank, r = visible[i]
            if _get_id:
                lane_id = _get_id(r)
            else:
                lane_id = make_lane_id(r["symbol"], r["interval"], r["strategy"])
            already = lane_id in existing_ids or lane_id.lower() in {e.lower() for e in existing_ids}
            if _fmt_score:
                score_str = _fmt_score(r).rjust(10)
            else:
                oos_pct = r["oos"].get("total", 0.0) * 100
                score_str = f"{'+' if oos_pct >= 0 else ''}{oos_pct:.1f}%".rjust(7)
            ptr = "►" if i == cursor else " "
            box = "[x]" if rank in checked else "[ ]"
            line = f"  {ptr} {box}  #{rank:>2}  {lane_id:<40}  {score_str}"
            if already:
                line = GRAY(line + "  [已有]")
            lines.append(line)
        for _ in range(view_h - (min(offset + view_h, len(visible)) - offset)):
            lines.append("")
        lines.append(GRAY(f"  ▼ 下面還有 {below} 條") if below else "")
        lines.append(GRAY(f"  已選 {len(checked)} / {len(visible)} 筆"))
        return lines

    def _draw(lines, first=False):
        prefix = "" if first else f"\x1b[{len(lines)}A"
        sys.stdout.write(prefix + "".join(l + "\x1b[K\n" for l in lines))
        sys.stdout.flush()

    cursor, checked, offset = 0, set(), 0
    _draw(_render(cursor, checked, offset), first=True)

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
            if cursor < offset:
                offset = cursor
            elif cursor >= offset + view_h:
                offset = cursor - view_h + 1
            _draw(_render(cursor, checked, offset))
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


def load_paper_state(path):
    obj = json.load(open(path, encoding="utf-8"))
    return obj.get("stats", obj.get("scoreboard", {}))


def load_research_lane_specs(path):
    obj = json.load(open(path, encoding="utf-8"))
    portfolio = obj.get("portfolio", []) if isinstance(obj, dict) else obj
    return {s["id"].lower(): s for s in portfolio if isinstance(s, dict) and "id" in s}


def filter_paper_candidates(scoreboard, specs_by_id, min_trades, min_wr, min_realized):
    out = []
    for lane_id, sb in scoreboard.items():
        spec = specs_by_id.get(lane_id.lower())
        if spec is None:
            continue
        closed   = sb.get("closed", 0)
        wins     = sb.get("wins", 0)
        losses   = sb.get("losses", 0)
        wr       = sb.get("win_rate", wins / closed if closed else 0.0)
        realized = sb.get("realized", 0.0)
        ev       = sb.get("ev_per_trade", realized / closed if closed else 0.0)
        if closed < min_trades or wr < min_wr or realized < min_realized:
            continue
        out.append({"id": lane_id, "spec": spec, "closed": closed,
                    "wins": wins, "losses": losses, "win_rate": wr,
                    "realized": realized, "ev_per_trade": ev})
    out.sort(key=lambda c: c["realized"], reverse=True)
    return [(i + 1, c) for i, c in enumerate(out)]


def print_paper_table(candidates, existing_live_ids, show_n):
    header = (f"  {'#':>3}  {'Lane ID':<40}  {'Closed':>6}  {'W':>3}  {'L':>3}  "
              f"{'WR%':>5}  {'Realized':>10}  {'EV/trade':>9}")
    print()
    print(BOLD(header))
    print("  " + "─" * (len(header) - 2))
    _existing_lower = {e.lower() for e in existing_live_ids}
    for rank, c in candidates[:show_n]:
        lane_id  = c["id"]
        already  = lane_id in existing_live_ids or lane_id.lower() in _existing_lower
        cols = {
            "rank":     f"{rank:>3}",
            "id":       f"{lane_id:<40}",
            "closed":   f"{c['closed']:>6}",
            "wins":     f"{c['wins']:>3}",
            "losses":   f"{c['losses']:>3}",
            "wr":       f"{c['win_rate']*100:.0f}%".rjust(5),
            "realized": f"{'+' if c['realized'] >= 0 else ''}{c['realized']:.2f}".rjust(10),
            "ev":       f"{'+' if c['ev_per_trade'] >= 0 else ''}{c['ev_per_trade']:.2f}".rjust(9),
        }
        if already:
            line = "  " + "  ".join(cols[k] for k in ("rank","id","closed","wins","losses","wr","realized","ev"))
            print(GRAY(line + "  [已有]"))
            continue
        wr_pct = c["win_rate"] * 100
        wr_c   = (GREEN if wr_pct >= 60 else YELLOW if wr_pct >= 40 else RED)(cols["wr"])
        rea_c  = (GREEN if c["realized"] > 0 else RED)(cols["realized"])
        ev_c   = (GREEN if c["ev_per_trade"] > 0 else RED)(cols["ev"])
        print(f"  {cols['rank']}  {cols['id']}  {cols['closed']}  {cols['wins']}  "
              f"{cols['losses']}  {wr_c}  {rea_c}  {ev_c}")
    if len(candidates) > show_n:
        print(GRAY(f"\n  … 另有 {len(candidates) - show_n} 筆未顯示（用 --show all 展開）"))
    print()


def load_live_portfolio(path):
    if not os.path.exists(path):
        return [], set(), {}
    try:
        obj = json.load(open(path, encoding="utf-8"))
        if isinstance(obj, list):
            return obj, {s.get("id") for s in obj if isinstance(s, dict)}, {}
        portfolio = obj.get("portfolio", [])
        other = {k: v for k, v in obj.items() if k not in ("portfolio", "_generated")}
        ids = {s.get("id") for s in portfolio if isinstance(s, dict)}
        return portfolio, ids, other
    except Exception:
        return [], set(), {}


def promote_lane(spec, risk_pct):
    promoted = dict(spec)
    promoted["risk_pct"] = risk_pct
    promoted["source"] = (
        f"paper2live_{datetime.now(timezone.utc).strftime('%Y-%m-%d')} "
        f"| orig: {spec.get('source', '?')}"
    )
    return promoted


def write_live_output(output_path, lanes, overwrite, existing_lanes, extra_keys):
    merged = [] if overwrite else list(existing_lanes)
    existing_ids_lower = {s.get("id", "").lower() for s in merged}
    added = []
    for lane in lanes:
        if lane["id"].lower() not in existing_ids_lower:
            merged.append(lane)
            added.append(lane["id"])
    obj = dict(extra_keys)
    obj["_generated"] = {
        "tool": "gen_research_lanes.py --to live",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    obj["portfolio"] = merged
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    return merged, added


def _run_paper2live(args):
    if not os.path.exists(args.state):
        print(RED(f"[錯誤] 找不到 state: {args.state}"), file=sys.stderr); sys.exit(1)
    if not os.path.exists(args.lanes):
        print(RED(f"[錯誤] 找不到 lanes: {args.lanes}"), file=sys.stderr); sys.exit(1)

    scoreboard   = load_paper_state(args.state)
    specs_by_id  = load_research_lane_specs(args.lanes)
    min_trades   = args.min_trades
    min_wr       = args.min_wr or 0.0
    min_realized = args.min_realized if args.min_realized is not None else float("-inf")
    candidates   = filter_paper_candidates(scoreboard, specs_by_id, min_trades, min_wr, min_realized)
    show_n       = len(candidates) if args.show.lower() == "all" else int(args.show)

    existing_lanes, existing_live_ids, extra_keys = load_live_portfolio(args.live_output)

    print()
    print(BOLD(f"[paper2live] scoreboard {len(scoreboard)} 條 → 符合條件 {len(candidates)} 條"))
    mr_str = f"{min_realized:+.2f}" if args.min_realized is not None else "不限（虧損 lane 也全列）"
    print(GRAY(f"  篩選條件: min_trades={min_trades}  min_wr={min_wr*100:.0f}%  min_realized={mr_str}"))
    no_spec = sorted(lid for lid in scoreboard if lid.lower() not in specs_by_id)
    if no_spec:
        print(GRAY(f"  [略過] {len(no_spec)} 條已無 spec（已從 research_lanes.json 移除，無法晉升）: {', '.join(no_spec)}"))
    if existing_lanes:
        print(GRAY(f"  [現有 live] {args.live_output} 已有 {len(existing_lanes)} 條"))
    if args.risk_pct == 0.0025:
        print(YELLOW("  [提示] risk_pct=0.0025（paper 觀察期值），live 通常 0.01+，請加 --risk-pct 0.01"))

    print_paper_table(candidates, existing_live_ids, show_n)

    if not candidates:
        print(YELLOW("[提示] 沒有符合條件的候選")); return

    def _get_id(r):    return r["id"]
    def _fmt_score(r):
        v = r["realized"]
        return f"{'+' if v >= 0 else ''}{v:.2f}"

    if args.auto is not None:
        sel_str = args.auto
        print(f"[auto] 選取: {sel_str!r}")
        selected_ranks = parse_selection(sel_str, len(candidates))
    elif sys.stdin.isatty():
        result = _checklist_select(candidates[:show_n], existing_live_ids,
                                   _get_id=_get_id, _fmt_score=_fmt_score)
        if result == _CHECKLIST_FALLBACK:
            try:
                sel_str = input(f"選取排名 (1-3,5 | all | q): ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[取消]"); return
            selected_ranks = parse_selection(sel_str, len(candidates))
        elif result is None:
            print("[取消]"); return
        else:
            selected_ranks = result
    else:
        try:
            sel_str = input(f"選取排名 (1-3,5 | all | q): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[取消]"); return
        selected_ranks = parse_selection(sel_str, len(candidates))

    if selected_ranks is None:
        print("[取消]"); return
    if not selected_ranks:
        print(YELLOW("[提示] 未選任何項目")); return

    chosen = [(rank, c) for rank, c in candidates if rank in selected_ranks]
    if not chosen:
        print(YELLOW("[提示] 選取範圍超出候選清單")); return

    live_risk = args.risk_pct
    lanes_to_add = [promote_lane(c["spec"], live_risk) for _, c in chosen]
    _existing_lower = {e.lower() for e in existing_live_ids}
    new_lanes, dup_lanes = [], []
    for l in lanes_to_add:
        (dup_lanes if l["id"].lower() in _existing_lower else new_lanes).append(l)

    print(BOLD(f"\n[預覽] 選取 {len(lanes_to_add)} 條 lane（risk_pct={live_risk}）："))
    for lane in new_lanes:
        print(f"  {GREEN('✓')} {lane['id']:<42}  risk_pct={lane['risk_pct']}")
    for lane in dup_lanes:
        print(f"  {GRAY('–')} {GRAY(lane['id']+'  [已有，跳過]')}")

    if not new_lanes:
        print(YELLOW("[提示] 所選項目已全部存在於 live portfolio")); return

    mode_str = "覆寫" if args.mode == "overwrite" else f"append（保留 {len(existing_lanes)} 條，再加 {len(new_lanes)} 條）"
    print(f"\n寫入模式：{mode_str}\n輸出路徑：{args.live_output}")

    if args.dry_run:
        print(YELLOW("\n[dry-run] 不寫檔")); return

    if args.auto is None:
        try:
            confirm = input("確認? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n[取消]"); return
        if confirm != "y":
            print("[取消]"); return
    else:
        print("[auto] 直接寫入")

    merged, added = write_live_output(
        args.live_output, new_lanes,
        overwrite=(args.mode == "overwrite"),
        existing_lanes=existing_lanes,
        extra_keys=extra_keys,
    )
    print(GREEN(f"\n[完成] {args.live_output} 現有 {len(merged)} 條 lane（本次新增 {len(added)} 條）"))
    print(GRAY("[提示] 重啟 bot 生效（--portfolio 指向此檔或確認預設路徑）"))


def _run_remove(args):
    target = args.live_output if args.to == "live" else args.output
    if not os.path.exists(target):
        print(RED(f"[錯誤] 找不到目標檔: {target}"), file=sys.stderr)
        sys.exit(1)

    obj = json.load(open(target, encoding="utf-8"))
    portfolio = obj if isinstance(obj, list) else obj.get("portfolio", [])
    lanes = [s for s in portfolio if isinstance(s, dict) and s.get("id")]
    if not lanes:
        print(YELLOW(f"[提示] {target} 沒有任何 lane"))
        return

    candidates = [(i + 1, s) for i, s in enumerate(lanes)]
    show_n = len(candidates) if args.show.lower() == "all" else max(int(args.show), len(candidates))

    print()
    print(BOLD(f"[移除模式] {target}"))
    print(GRAY(f"  現有 {len(lanes)} 條 lane，勾選/輸入要**移除**的項目"))
    header = f"  {'#':>3}  {'Lane ID':<42}  {'risk_pct':>8}  {'tf':>4}"
    print()
    print(BOLD(header))
    print("  " + "─" * (len(header) - 2))
    for rank, s in candidates:
        print(f"  {rank:>3}  {s['id']:<42}  {str(s.get('risk_pct', '?')):>8}  {str(s.get('timeframe', '?')):>4}")
    print()

    def _get_id(r):
        return r["id"]

    def _fmt_score(r):
        return f"rp={r.get('risk_pct', '?')}"

    if args.auto is not None:
        sel_str = args.auto
        print(f"[auto] 選取: {sel_str!r}")
        selected_ranks = parse_selection(sel_str, len(candidates))
    elif sys.stdin.isatty():
        result = _checklist_select(candidates[:show_n], set(),
                                   _get_id=_get_id, _fmt_score=_fmt_score,
                                   _title="選擇要移除的 Lane")
        if result == _CHECKLIST_FALLBACK:
            try:
                sel_str = input("選取要移除的項目 (1-3,5 | all | q): ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[取消]"); return
            selected_ranks = parse_selection(sel_str, len(candidates))
        elif result is None:
            print("[取消]"); return
        else:
            selected_ranks = result
    else:
        try:
            sel_str = input("選取要移除的項目 (1-3,5 | all | q): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[取消]"); return
        selected_ranks = parse_selection(sel_str, len(candidates))

    if selected_ranks is None:
        print("[取消]"); return
    if not selected_ranks:
        print(YELLOW("[提示] 未選任何項目")); return

    chosen = [(rank, s) for rank, s in candidates if rank in selected_ranks]
    if not chosen:
        print(YELLOW("[提示] 選取範圍超出清單")); return

    remove_ids = {s["id"] for _, s in chosen}
    print(BOLD(f"\n[預覽] 將移除 {len(chosen)} 條 lane："))
    for _, s in chosen:
        print(f"  {RED('✗')} {s['id']}")
    remaining = [s for s in portfolio
                 if not (isinstance(s, dict) and s.get("id") in remove_ids)]
    print(f"\n目標檔：{target}\n移除後剩 {len(remaining)} 條")

    if args.dry_run:
        print(YELLOW("\n[dry-run] 不寫檔")); return

    if args.auto is None:
        try:
            confirm = input("確認移除? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n[取消]"); return
        if confirm != "y":
            print("[取消]"); return
    else:
        print("[auto] 直接寫入")

    bak = f"{target}.bak-remove-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    import shutil
    shutil.copy2(target, bak)

    if isinstance(obj, list):
        out_obj = remaining
    else:
        out_obj = obj
        out_obj["portfolio"] = remaining
    with open(target, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2, ensure_ascii=False)

    print(GREEN(f"\n[完成] 移除 {len(remove_ids)} 條，{target} 現有 {len(remaining)} 條 lane"))
    print(GRAY(f"[備份] {bak}"))
    print(GRAY("[提示] 重啟 bot 生效"))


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
    p.add_argument("--remove",    action="store_true",
                   help="移除模式：從輸出檔挑掉 lane（--to 決定目標檔；寫檔前自動備份）")
    p.add_argument("--dry-run",   action="store_true",      help="只印預覽，不寫檔")
    p.add_argument("--to", choices=["paper", "live"], default="paper",
                   help="目標：paper=research_lanes.json（預設）；live=stock_portfolio.json（paper 畢業）")
    p.add_argument("--state",        default=DEFAULT_STATE_PATH,  metavar="PATH",
                   help="live_paper_state.json 路徑（--to live）")
    p.add_argument("--lanes",        default=DEFAULT_OUTPUT,       metavar="PATH",
                   help="research_lanes.json 路徑，提供 lane spec（--to live）")
    p.add_argument("--live-output",  default=DEFAULT_LIVE_OUTPUT,  metavar="PATH",
                   help="stock_portfolio.json 路徑（--to live）")
    p.add_argument("--min-trades",   type=int,   default=1,   metavar="N",
                   help="最少平倉筆數篩選（--to live，預設 1）")
    p.add_argument("--min-realized", type=float, default=None, metavar="F",
                   help="最低已實現 P&L 篩選（--to live，預設不過濾、虧損 lane 也全列）")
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

    if args.remove:
        _run_remove(args)
        return

    if args.to == "live":
        _run_paper2live(args)
        return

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
