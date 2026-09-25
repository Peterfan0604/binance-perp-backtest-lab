
import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime, timezone

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))

BOT_DIR = os.environ.get("QR_BOT_DIR") or os.path.join(
    os.path.expanduser("~"),
    "source", "repos", "CryptoTrade", "CryptoTrade_papertrade",
)
_BOT_ROOT = BOT_DIR
DEFAULT_SOURCE      = os.path.join(HERE, "research_out", "results.json")
DEFAULT_OUTPUT      = os.path.join(BOT_DIR, "paper_trade", "research_lanes.json")
DEFAULT_STATE_PATH  = os.path.join(BOT_DIR, "logs", "live_paper_state.json")
DEFAULT_LIVE_OUTPUT = os.path.join(HERE, "research_out", "stock_portfolio.json")

PAPER_RISK_PCT   = 0.0025
LIVE_RISK_PCT    = 0.01
RISK_JUMP_WARN_X = 4.0
LCB_Z            = 1.0

HARD_REJECT = {"FULL_SAMPLE_FIT", "INSUFFICIENT_OOS_TRADES", "NEGATIVE_OOS_TOTAL"}
OVERRIDABLE_REJECT = {"INSUFFICIENT_OOS_TRADES", "NEGATIVE_OOS_TOTAL"}
ENGINE_MIN_TRADES_OOS = 20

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
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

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
    "funding_fade":  "funding",
}

FAMILY_HYPOTHESIS = {
    "trend": dict(
        hypothesis="[auto] 趨勢跟隨：價格突破或翻轉後動能延續，順勢持有吃趨勢段，靠 ATR 停損限制反向損失",
        expected_regime="trend / 單邊趨勢、波動擴張",
        failure_regime="range / 震盪盤整、假突破反覆洗停損"),
    "momentum": dict(
        hypothesis="[auto] 動能延續：近 N 根漲跌幅超門檻後短期續行，追進場吃慣性，時間停損防動能衰竭",
        expected_regime="trend / 動能延續、成交量放大",
        failure_regime="range / 均值回歸、V 型反轉頻繁"),
    "mean_reversion": dict(
        hypothesis="[auto] 均值回歸：短線超買超賣後回到均值，逆勢進場吃回歸段，固定 RR 停利",
        expected_regime="range / 區間震盪、波動平穩",
        failure_regime="trend / 單邊趨勢持續、超賣後續跌不回歸"),
    "volatility": dict(
        hypothesis="[auto] 波動率擠壓：布林帶寬收到極窄後波動擴張，跟進突破方向吃擴張段",
        expected_regime="low-vol → high-vol 波動擴張轉換",
        failure_regime="持續低波動或假突破、無方向性擴張"),
    "funding": dict(
        hypothesis="[auto] 資金費極端：費率極端反映擁擠部位，反向進場收資金費並吃擁擠平倉",
        expected_regime="資金費極端、擁擠單邊部位",
        failure_regime="資金費中性、或極端費率下趨勢仍延續（逼空/逼多）"),
}
_DEFAULT_HYPOTHESIS = dict(
    hypothesis="[auto] 未歸類家族：依回測 OOS 正 EV 晉升，經濟理由待人工補寫",
    expected_regime="unknown / 待人工填寫",
    failure_regime="unknown / 待人工填寫",
)

_TOP_LEVEL_PARAM_KEYS = {"atr_mult", "rr"}

PRESETS = {
    "strict": dict(
        min_oos_n=20, min_tstat=2.0, min_robust=0.3,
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
DEFAULT_PRESET = "strict"
DEFAULT_SORT   = "ev_lcb"


def _num(v, default=0.0):
    return default if v is None else v


SORT_FIELDS = {
    "total":  lambda oos: _num(oos.get("total"), 0.0),
    "tstat":  lambda oos: _num(oos.get("tstat"), 0.0),
    "ev":     lambda oos: _num(oos.get("ev"), 0.0),
    "ev_lcb": lambda oos: _num(oos.get("ev_lcb"), 0.0),
    "sharpe": lambda oos: _num(oos.get("trade_sharpe", oos.get("sharpe")), 0.0),
}


def hard_reject_reason(r):
    if not isinstance(r, dict):
        return "NOT_A_DICT"
    if r.get("validation_status") == "INVALID":
        return "INVALID"
    hard = set(r.get("rejection_reasons") or []) & HARD_REJECT
    if hard:
        return "+".join(sorted(hard))
    oos = r.get("oos")
    if not oos or not isinstance(oos, dict):
        return "NO_OOS"
    return None


def hard_reject_overridable(r):
    if not isinstance(r, dict) or r.get("validation_status") == "INVALID":
        return False
    if not isinstance(r.get("oos"), dict) or not r.get("oos"):
        return False
    hard = set(r.get("rejection_reasons") or []) & HARD_REJECT
    return bool(hard) and hard <= OVERRIDABLE_REJECT


_REJECT_BUCKETS = ("INVALID", "FULL_SAMPLE_FIT", "INSUFFICIENT_OOS_TRADES",
                   "NEGATIVE_OOS_TOTAL", "NO_OOS", "NOT_A_DICT")


def reject_breakdown(data):
    counts = {}
    for r in data:
        reason = hard_reject_reason(r)
        if reason is None:
            continue
        parts = set(reason.split("+"))
        bucket = next((b for b in _REJECT_BUCKETS if b in parts), reason)
        counts[bucket] = counts.get(bucket, 0) + 1
    return counts


def filter_and_sort(data, *, min_oos_n, min_tstat, min_robust,
                    ev_lcb_positive, min_wr, max_mdd, sort_by, include_hard_rejected=False):
    sort_fn = SORT_FIELDS.get(sort_by, SORT_FIELDS[DEFAULT_SORT])
    valid = []
    for r in data:
        reason = hard_reject_reason(r)
        if reason is not None:
            if not (include_hard_rejected and hard_reject_overridable(r)):
                continue
            r = dict(r, hard_reject=reason)
        oos = r["oos"]
        if _num(oos.get("n"), 0) < min_oos_n:
            continue
        if _num(oos.get("tstat"), 0.0) < min_tstat:
            continue
        if _num(r.get("robust"), 0.0) < min_robust:
            continue
        if _num(oos.get("wr"), 0.0) < min_wr:
            continue
        if _num(oos.get("maxdd"), 1.0) > max_mdd:
            continue
        if ev_lcb_positive and _num(oos.get("ev_lcb"), 0.0) <= 0:
            continue
        valid.append(r)
    valid.sort(key=lambda r: sort_fn(r["oos"]), reverse=True)
    return valid


def fmt_params(p):
    return " ".join(f"{k}={v}" for k, v in p.items())


def _float_or_none(v):
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def load_mt_sidecar(csv_path):
    out = {}
    if not csv_path or not os.path.exists(csv_path):
        return out
    try:
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                key = (row.get("symbol"), row.get("interval"), row.get("strategy"))
                mp = row.get("mt_pass_universe")
                out[key] = {
                    "mt_pass": True if mp == "True" else False if mp == "False" else None,
                    "mt_t":    _float_or_none(row.get("mt_t_universe")),
                    "oos_n":   _float_or_none(row.get("oos_n")),
                    "params":  row.get("params"),
                }
    except Exception:
        return {}
    return out


def sidecar_matches(r, side):
    if not isinstance(r, dict) or not isinstance(side, dict):
        return False
    oos = r.get("oos") if isinstance(r.get("oos"), dict) else {}
    jn, cn = _float_or_none(oos.get("n")), side.get("oos_n")
    if jn is None or cn is None or jn != cn:
        return False
    cp = side.get("params")
    if cp is None or fmt_params(r.get("params") or {}) != cp:
        return False
    return True


def fill_mt_universe(rows, sidecar):
    filled = mismatched = 0
    for r in rows:
        oos = r.get("oos") if isinstance(r.get("oos"), dict) else {}
        if r.get("mt_pass_universe") is None and oos.get("mt_pass_universe") is not None:
            r["mt_pass_universe"] = oos.get("mt_pass_universe")
        if r.get("mt_t_universe") is None and oos.get("mt_t_universe") is not None:
            r["mt_t_universe"] = oos.get("mt_t_universe")
        if r.get("mt_pass_universe") is None and sidecar:
            side = sidecar.get((r.get("symbol"), r.get("interval"), r.get("strategy")))
            if side is None:
                continue
            if not sidecar_matches(r, side):
                mismatched += 1
                continue
            if side["mt_pass"] is not None:
                r["mt_pass_universe"] = side["mt_pass"]
                filled += 1
            if r.get("mt_t_universe") is None and side["mt_t"] is not None:
                r["mt_t_universe"] = side["mt_t"]
    return filled, mismatched


def mt_mark(r):
    v = r.get("mt_pass_universe")
    return "✓" if v is True else "✗" if v is False else "?"


def mt_summary(candidates):
    rows = [r for _, r in candidates]
    n_pass = sum(1 for r in rows if r.get("mt_pass_universe") is True)
    n_unk  = sum(1 for r in rows if r.get("mt_pass_universe") is None)
    thrs = sorted({round(float(r["mt_t_universe"]), 2) for r in rows
                   if isinstance(r.get("mt_t_universe"), (int, float))})
    if not thrs:
        thr = "?"
    elif len(thrs) == 1:
        thr = f"{thrs[0]:.2f}"
    else:
        thr = f"{thrs[0]:.2f}~{thrs[-1]:.2f}"
    return n_pass, len(rows), n_unk, thr


def param_stability(r):
    wf = r.get("wf")
    if isinstance(wf, dict) and wf.get("param_stability") is not None:
        return wf["param_stability"]
    return None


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

    total_pct = _num(oos.get("total"), 0.0) * 100
    sign = "+" if total_pct >= 0 else ""
    hard = r.get("hard_reject")
    source = (
        f"results.json rank={rank} | oos_total={sign}{total_pct:.1f}% "
        f"n={oos.get('n')} tstat={_num(oos.get('tstat'), 0):.2f} robust={_num(r.get('robust'), 0):.3f} "
        f"mtU={mt_mark(r)} "
        + (f"hard_reject_override={hard} " if hard else "")
        + f"| generated {datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    )
    oos_out = {
        "n":      oos.get("n"),
        "wr":     round(_num(oos.get("wr"), 0.0), 4),
        "ev":     round(_num(oos.get("ev"), 0.0), 6),
        "tstat":  round(_num(oos.get("tstat"), 0.0), 3),
        "robust": round(_num(r.get("robust"), 0.0), 4),
        "total":  round(_num(oos.get("total"), 0.0), 4),
        "maxdd":  round(_num(oos.get("maxdd"), 0.0), 4),
        "mt_pass_universe": r.get("mt_pass_universe"),
    }
    if hard:
        oos_out["hard_reject_override"] = hard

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
        "oos":           oos_out,
        "source":        source,
    }


def _mdd_color(v):
    return RED if v >= 25 else YELLOW if v >= 15 else None


def print_table(candidates, existing_ids, show_n):
    header = (f"  {'#':>3}  {'Lane ID':<38}  {'OOS%':>7}  {'n':>4}  "
              f"{'tstat':>6}  {'robust':>6}  {'ev_lcb':>8}  {'MDD%':>6}  CI  mtU  {'pstab':>5}  note")
    print()
    print(BOLD(header))
    print("  " + "─" * (len(header) - 2))

    for rank, r in candidates[:show_n]:
        oos      = r["oos"]
        lane_id  = make_lane_id(r["symbol"], r["interval"], r["strategy"])
        already  = lane_id in existing_ids

        total_pct = _num(oos.get("total"), 0.0) * 100
        n         = _num(oos.get("n"), 0)
        tstat     = _num(oos.get("tstat"), 0.0)
        robust    = _num(r.get("robust"), 0.0)
        ev_lcb    = _num(oos.get("ev_lcb"), 0.0)
        mdd_pct   = _num(oos.get("maxdd"), 0.0) * 100
        ci        = "✓" if oos.get("ci_excludes_zero") else "·"
        mtu       = mt_mark(r)
        ps        = param_stability(r)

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
            "mtu":    f" {mtu} ",
            "pstab":  (f"{float(ps):>5.2f}" if isinstance(ps, (int, float)) else f"{'-':>5}"),
        }
        order = ("rank", "id", "total", "n", "tstat", "robust", "ev_lcb", "mdd", "ci", "mtu", "pstab")

        if already:
            line = "  " + "  ".join(cols[k] for k in order)
            print(GRAY(line + "  [已有]"))
            continue
        if r.get("hard_reject"):
            line = "  " + "  ".join(cols[k] for k in order)
            print(RED(line + f"  HARD:{r['hard_reject']}"))
            continue
        n_c      = YELLOW(cols["n"]) if n < 20 else cols["n"]
        tstat_c  = (RED if tstat < 1.0 else YELLOW if tstat < 2.0 else GREEN)(cols["tstat"])
        robust_c = (RED if robust < 0.1 else YELLOW if robust < 0.3 else str)(cols["robust"])
        ev_lcb_c = (GREEN if ev_lcb > 0 else GRAY)(cols["ev_lcb"])
        _mc      = _mdd_color(mdd_pct)
        mdd_c    = _mc(cols["mdd"]) if _mc else cols["mdd"]
        ci_c     = GREEN(ci) if ci == "✓" else GRAY(ci)
        mtu_c    = (GREEN if mtu == "✓" else GRAY)(cols["mtu"])
        print(f"  {cols['rank']}  {cols['id']}  {cols['total']}  {n_c}  "
              f"{tstat_c}  {robust_c}  {ev_lcb_c}  {mdd_c}  {ci_c}  {mtu_c}  {cols['pstab']}")

    if len(candidates) > show_n:
        print(GRAY(f"\n  … 另有 {len(candidates) - show_n} 筆未顯示（用 --show all 展開）"))
    n_pass, n_tot, n_unk, thr = mt_summary(candidates)
    tail = f"  {n_pass}/{n_tot} 過 universe 級多重檢定門檻（t_thr≈{thr}；alert-only，不擋選取）"
    if n_unk:
        tail += f"，{n_unk} 筆無 mtU 資料（?）"
    print((GREEN if n_pass else YELLOW)(tail))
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
                oos_pct = _num(r["oos"].get("total"), 0.0) * 100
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


def _atomic_write_text(path, text):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _atomic_write_json(path, obj):
    _atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False))


def _backup(path, tag):
    import shutil
    base = f"{path}.bak-{tag}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    bak, i = base, 1
    while os.path.exists(bak):
        bak = f"{base}-{i}"; i += 1
    shutil.copy2(path, bak)
    return bak


class PortfolioFileError(ValueError):
    pass


def _load_json_file(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        raise PortfolioFileError(f"{path} 解析失敗（{type(e).__name__}: {e}）") from e


def _portfolio_of(obj, path):
    portfolio = obj.get("portfolio", []) if isinstance(obj, dict) else obj
    if not isinstance(portfolio, list):
        raise PortfolioFileError(f"{path} 結構不對（portfolio 非陣列：{type(portfolio).__name__}）")
    return portfolio


def load_existing(output_path):
    if not os.path.exists(output_path):
        return [], set()
    portfolio = _portfolio_of(_load_json_file(output_path), output_path)
    ids = {s.get("id") for s in portfolio if isinstance(s, dict)}
    return portfolio, ids


def load_target_or_exit(loader, path, mode):
    try:
        return loader(path)
    except PortfolioFileError as e:
        if mode == "overwrite":
            bak = _backup(path, "corrupt")
            print(YELLOW(f"[警告] {e}\n        --overwrite 顯式清空重寫（使用者裁決）；原檔備份 {bak}"))
            return None
        print(RED(f"[錯誤] {e}\n        拒絕以空集合覆寫既有檔（append 會變成整檔覆蓋、既有 lane 全丟）。"
                  f"請先修檔；確定要清空重寫時顯式加 --overwrite（會先留 .bak-corrupt）。"), file=sys.stderr)
        sys.exit(1)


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
    _atomic_write_json(output_path, obj)
    return merged, added


def load_paper_state(path):
    obj = json.load(open(path, encoding="utf-8"))
    return obj.get("stats", obj.get("scoreboard", {}))


def load_research_lane_specs(path):
    obj = json.load(open(path, encoding="utf-8"))
    portfolio = obj.get("portfolio", []) if isinstance(obj, dict) else obj
    return {s["id"].lower(): s for s in portfolio if isinstance(s, dict) and "id" in s}


def _parse_ts(ts):
    if not ts or not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def load_paper_log(path):
    if not path or not os.path.exists(path):
        return None
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if not isinstance(ev, dict):
                continue
            lane, typ = ev.get("lane"), ev.get("type")
            if not lane or typ not in ("open", "close"):
                continue
            d = out.setdefault(lane, {"opens": [], "closes": []})
            if typ == "open":
                d["opens"].append(ev.get("ts", ""))
                continue
            if ev.get("pnl_actual") and ev.get("pnl") is not None:
                pnl = ev["pnl"]
            elif ev.get("pnl_est") is not None:
                pnl = ev["pnl_est"]
            elif ev.get("pnl") is not None:
                pnl = ev["pnl"]
            else:
                pnl = 0.0
            try:
                pnl = float(pnl)
            except (TypeError, ValueError):
                pnl = 0.0
            d["closes"].append({"ts": ev.get("ts", ""), "pnl": pnl,
                                "fund": float(ev.get("funding", 0.0) or 0.0),
                                "reason": ev.get("reason"), "notional": ev.get("notional")})
    return out


def pnl_stats(pnls, z=LCB_Z):
    n = len(pnls)
    if n == 0:
        return 0, None, None, None
    mean = sum(pnls) / n
    if n < 2:
        return n, mean, None, None
    var = sum((p - mean) ** 2 for p in pnls) / (n - 1)
    sd = math.sqrt(var)
    return n, mean, sd, mean - z * sd / math.sqrt(n)


def span_days(first_ts, last_ts):
    a, b = _parse_ts(first_ts), _parse_ts(last_ts)
    if a is None or b is None:
        return None
    return max(0.0, (b - a).total_seconds() / 86400.0)


def build_paper_candidates(scoreboard, specs_by_id, log_by_lane=None):
    groups = {}
    for lid in list(scoreboard) + (list(log_by_lane) if log_by_lane else []):
        key = str(lid).lower()
        if key not in specs_by_id:
            continue
        groups.setdefault(key, set()).add(lid)
    out = []
    for key, members in groups.items():
        spec = specs_by_id[key]
        members = sorted(members)
        closed = wins = losses = 0
        realized = funding = 0.0
        for m in members:
            sb = scoreboard.get(m) or {}
            closed   += int(sb.get("closed", 0) or 0)
            wins     += int(sb.get("wins", 0) or 0)
            losses   += int(sb.get("losses", 0) or 0)
            realized += float(sb.get("realized", 0.0) or 0.0)
            funding  += float(sb.get("funding", 0.0) or 0.0)
        c = {"id": spec.get("id", key), "spec": spec, "members": members,
             "closed": closed, "wins": wins, "losses": losses,
             "win_rate": (wins / closed) if closed else 0.0,
             "realized": realized, "funding": funding,
             "ev_per_trade": (realized / closed) if closed else 0.0,
             "log_available": log_by_lane is not None,
             "n_log": None, "days": None, "ev_lcb": None, "pnl_mean": None, "pnl_sd": None,
             "first_ts": None, "last_ts": None}
        if log_by_lane is not None:
            closes, opens = [], []
            for m in members:
                d = log_by_lane.get(m) or {}
                closes += d.get("closes", [])
                opens  += [t for t in d.get("opens", []) if t]
            closes.sort(key=lambda e: e["ts"])
            n, mean, sd, lcb = pnl_stats([e["pnl"] for e in closes])
            first = min(opens) if opens else (closes[0]["ts"] if closes else None)
            last  = closes[-1]["ts"] if closes else None
            c.update(n_log=n, pnl_mean=mean, pnl_sd=sd, ev_lcb=lcb, first_ts=first, last_ts=last,
                     days=(span_days(first, last) if (first and last) else (0.0 if n else None)))
        out.append(c)
    return out


def paper_gate(c, min_trades, min_days, min_realized=None, min_wr=0.0):
    reasons = []
    n = c["n_log"] if c.get("log_available") else c["closed"]
    if (n or 0) < min_trades:
        reasons.append(f"n<{min_trades}")
    if not c.get("log_available"):
        reasons.append("log n/a")
    else:
        if c["days"] is None or c["days"] < min_days:
            reasons.append(f"days<{min_days:g}")
        if c["ev_lcb"] is None or c["ev_lcb"] <= 0:
            reasons.append("lcb≤0")
    if min_realized is not None and c["realized"] < min_realized:
        reasons.append(f"realized<{min_realized:g}")
    if min_wr and c["win_rate"] < min_wr:
        reasons.append(f"wr<{min_wr * 100:.0f}%")
    return (not reasons), reasons


def filter_paper_candidates(scoreboard, specs_by_id, min_trades, min_wr=0.0, min_realized=None,
                            log_by_lane=None, min_days=14.0):
    cands = build_paper_candidates(scoreboard, specs_by_id, log_by_lane)
    for c in cands:
        ok, reasons = paper_gate(c, min_trades, min_days, min_realized, min_wr)
        c["pass"], c["reasons"] = ok, reasons
    cands.sort(key=lambda c: ((c["ev_lcb"] if c["ev_lcb"] is not None else float("-inf")),
                              c["realized"]), reverse=True)
    return [(i + 1, c) for i, c in enumerate(cands)]


def select_candidates(candidates, selected_ranks, allow_fail):
    chosen, rejected = [], []
    for rank, c in candidates:
        if rank not in selected_ranks:
            continue
        if c.get("pass", False) or allow_fail:
            chosen.append((rank, c))
        else:
            rejected.append((rank, c))
    return chosen, rejected


def concentration_warnings(chosen_specs, existing_lanes):
    by_sym = {}
    for s in existing_lanes:
        if isinstance(s, dict) and s.get("symbol"):
            by_sym.setdefault(str(s["symbol"]).lower(), []).append(s.get("id", "?"))
    out = []
    for spec in chosen_specs:
        sym = str(spec.get("symbol") or "").lower()
        if sym and sym in by_sym:
            out.append((spec.get("symbol"), sorted(by_sym[sym])))
    return out


def risk_jump_warning(live_risk, spec_risk, x=RISK_JUMP_WARN_X):
    try:
        lr, sr = float(live_risk), float(spec_risk)
    except (TypeError, ValueError):
        return None
    if sr > 0 and lr > x * sr:
        return f"risk_pct {lr:g} 為研究 lane {sr:g} 的 {lr / sr:.1f} 倍（>{x:g}×）"
    return None


def print_paper_table(candidates, existing_live_ids, show_n):
    header = (f"  {'#':>3}  {'Lane ID':<40}  {'Closed':>6}  {'W':>3}  {'L':>3}  {'WR%':>5}  "
              f"{'Realized':>10}  {'EV/tr':>8}  {'nLog':>5}  {'days':>6}  {'ev_lcb':>8}  gate  reason")
    print()
    print(BOLD(header))
    print("  " + "─" * (len(header) - 2))
    _existing_lower = {e.lower() for e in existing_live_ids}
    order = ("rank", "id", "closed", "wins", "losses", "wr", "realized", "ev", "nlog", "days", "lcb", "gate")
    for rank, c in candidates[:show_n]:
        lane_id  = c["id"]
        already  = lane_id in existing_live_ids or lane_id.lower() in _existing_lower
        cols = {
            "rank":     f"{rank:>3}",
            "id":       f"{lane_id:<40}",
            "closed":   f"{c['closed']:>6}",
            "wins":     f"{c['wins']:>3}",
            "losses":   f"{c['losses']:>3}",
            "wr":       f"{c['win_rate'] * 100:.0f}%".rjust(5),
            "realized": f"{'+' if c['realized'] >= 0 else ''}{c['realized']:.2f}".rjust(10),
            "ev":       f"{'+' if c['ev_per_trade'] >= 0 else ''}{c['ev_per_trade']:.2f}".rjust(8),
            "nlog":     (f"{c['n_log']:>5}" if c["n_log"] is not None else f"{'-':>5}"),
            "days":     (f"{c['days']:>6.1f}" if c["days"] is not None else f"{'n/a':>6}"),
            "lcb":      (f"{c['ev_lcb']:>+8.2f}" if c["ev_lcb"] is not None else f"{'n/a':>8}"),
            "gate":     "PASS" if c["pass"] else "FAIL",
        }
        note = " ".join(c["reasons"])
        if len(c["members"]) > 1:
            note += ("  " if note else "") + f"[merged: {'+'.join(c['members'])}]"
        plain = "  " + "  ".join(cols[k] for k in order) + (f"  {note}" if note else "")
        if already:
            print(GRAY(plain + "  [已有]"))
            continue
        if not c["pass"]:
            print(RED(plain))
            continue
        wr_pct = c["win_rate"] * 100
        wr_c   = (GREEN if wr_pct >= 60 else YELLOW if wr_pct >= 40 else RED)(cols["wr"])
        rea_c  = (GREEN if c["realized"] > 0 else RED)(cols["realized"])
        ev_c   = (GREEN if c["ev_per_trade"] > 0 else RED)(cols["ev"])
        lcb_c  = GREEN(cols["lcb"])
        print(f"  {cols['rank']}  {cols['id']}  {cols['closed']}  {cols['wins']}  {cols['losses']}  "
              f"{wr_c}  {rea_c}  {ev_c}  {cols['nlog']}  {cols['days']}  {lcb_c}  {GREEN(cols['gate'])}"
              + (f"  {note}" if note else ""))
    if len(candidates) > show_n:
        print(GRAY(f"\n  … 另有 {len(candidates) - show_n} 筆未顯示（用 --show all 展開）"))
    print()


def load_live_portfolio(path):
    if not os.path.exists(path):
        return [], set(), {}
    obj = _load_json_file(path)
    portfolio = _portfolio_of(obj, path)
    if isinstance(obj, list):
        return obj, {s.get("id") for s in obj if isinstance(s, dict)}, {}
    other = {k: v for k, v in obj.items() if k not in ("portfolio", "_generated")}
    ids = {s.get("id") for s in portfolio if isinstance(s, dict)}
    return portfolio, ids, other


def promote_lane(spec, risk_pct):
    promoted = dict(spec)
    promoted["risk_pct"] = risk_pct
    promoted["source"] = (
        f"paper2live_{datetime.now(timezone.utc).strftime('%Y-%m-%d')} "
        f"| orig: {spec.get('source', '?')}"
    )
    family = spec.get("family") or FAMILY_MAP.get(spec.get("strategy"), "")
    tmpl = FAMILY_HYPOTHESIS.get(family, _DEFAULT_HYPOTHESIS)
    for k in ("hypothesis", "expected_regime", "failure_regime"):
        v = promoted.get(k)
        if not (isinstance(v, str) and v.strip()):
            promoted[k] = tmpl[k]
    return promoted


def gate_advice(spec):
    try:
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import champion_promotion_gate as cpg
        verdict, _ready, missing = cpg.gate_check(spec)
        return verdict, list(missing)
    except Exception:
        return None


def refresh_meta(meta, portfolio):
    now = datetime.now(timezone.utc)
    new = dict(meta or {})
    lanes = [s for s in portfolio if isinstance(s, dict)]
    risks = [float(s.get("risk_pct", 0.0) or 0.0) for s in lanes]
    new["lanes"] = len(risks)
    new["risk_pct_per_lane"] = risks
    new["total_risk_pct_if_all_open"] = round(sum(risks), 6)
    new["updated"] = now.isoformat()
    if "lane_ids" in new:
        new["lane_ids"] = [s.get("id") for s in lanes]
    if "meta_updated" in new:
        new["meta_updated"] = now.strftime("%Y-%m-%d")
    return new


def write_live_output(output_path, lanes, overwrite, existing_lanes, extra_keys):
    if os.path.exists(output_path):
        print(GRAY(f"[備份] {_backup(output_path, 'promote')}"))
    merged = [] if overwrite else list(existing_lanes)
    existing_ids_lower = {s.get("id", "").lower() for s in merged}
    added = []
    for lane in lanes:
        if lane["id"].lower() not in existing_ids_lower:
            merged.append(lane)
            added.append(lane["id"])
    obj = dict(extra_keys)
    obj["meta"] = refresh_meta(extra_keys.get("meta"), merged)
    obj["_generated"] = {
        "tool": "gen_research_lanes.py --to live",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    obj["portfolio"] = merged
    _atomic_write_json(output_path, obj)
    return merged, added


def _spec_risk_of(chosen, lane_id):
    for _, c in chosen:
        if c["spec"].get("id") == lane_id:
            return c["spec"].get("risk_pct")
    return None


def _run_paper2live(args):
    if not os.path.exists(args.state):
        print(RED(f"[錯誤] 找不到 state: {args.state}"), file=sys.stderr); sys.exit(1)
    if not os.path.exists(args.lanes):
        print(RED(f"[錯誤] 找不到 lanes: {args.lanes}"), file=sys.stderr); sys.exit(1)

    scoreboard   = load_paper_state(args.state)
    specs_by_id  = load_research_lane_specs(args.lanes)
    paper_log    = args.paper_log or os.path.join(os.path.dirname(os.path.abspath(args.state)),
                                                  "live_paper_log.jsonl")
    log_by_lane  = load_paper_log(paper_log)
    min_trades   = args.min_trades
    min_days     = args.min_days
    min_wr       = args.min_wr or 0.0
    min_realized = args.min_realized
    live_risk    = args.risk_pct if args.risk_pct is not None else LIVE_RISK_PCT
    candidates   = filter_paper_candidates(scoreboard, specs_by_id, min_trades, min_wr, min_realized,
                                           log_by_lane, min_days)
    show_n       = len(candidates) if args.show.lower() == "all" else int(args.show)

    loaded = load_target_or_exit(load_live_portfolio, args.live_output, args.mode)
    existing_lanes, existing_live_ids, extra_keys = loaded if loaded is not None else ([], set(), {})

    n_pass = sum(1 for _, c in candidates if c["pass"])
    print()
    print(BOLD(f"[paper2live] scoreboard {len(scoreboard)} 條"
               + (f" + log {len(log_by_lane)} 條 lane" if log_by_lane is not None else "")
               + f" → 候選 {len(candidates)} 條（PASS {n_pass} / FAIL {len(candidates) - n_pass}）"))
    gate_line = f"  門檻: n≥{min_trades}  days≥{min_days:g}  ev_lcb>0 (z={LCB_Z:g})"
    if min_realized is not None:
        gate_line += f"  realized≥{min_realized:+.2f}"
    if min_wr:
        gate_line += f"  wr≥{min_wr * 100:.0f}%"
    gate_line += "  排序=ev_lcb desc"
    print(GRAY(gate_line))
    if log_by_lane is None:
        print(YELLOW(f"  [警告] 找不到 paper log: {paper_log} → days/ev_lcb 標 n/a，全部視為未過門檻"))
    else:
        print(GRAY(f"  paper log: {paper_log}"))
    if args.allow_fail:
        print(YELLOW("  --allow-fail: 未過門檻者亦可選（使用者裁決；選到時會印 ⚠）"))
    no_spec = sorted(lid for lid in scoreboard if lid.lower() not in specs_by_id)
    if no_spec:
        print(GRAY(f"  [略過] {len(no_spec)} 條已無 spec（已從 research_lanes.json 移除，無法晉升）: {', '.join(no_spec)}"))
    merged_groups = [c for _, c in candidates if len(c["members"]) > 1]
    if merged_groups:
        print(GRAY("  [合併] 大小寫變體以 .lower() 合併: "
                   + "; ".join("+".join(c["members"]) for c in merged_groups)))
    if existing_lanes:
        print(GRAY(f"  [現有 live] {args.live_output} 已有 {len(existing_lanes)} 條"))

    print_paper_table(candidates, existing_live_ids, show_n)

    if not candidates:
        print(YELLOW("[提示] 沒有候選（scoreboard/log 中無任何 lane 有對應 spec）")); return

    selectable = [(rank, c) for rank, c in candidates[:show_n] if (c["pass"] or args.allow_fail)]
    if not selectable:
        print(YELLOW("[提示] 沒有通過門檻的候選；要覆寫請加 --allow-fail（使用者裁決）"))
        if args.auto is None:
            return

    def _get_id(r):    return r["id"]
    def _fmt_score(r):
        s = f"lcb={r['ev_lcb']:+.1f}" if r["ev_lcb"] is not None else "lcb=n/a"
        return s if r["pass"] else s + " FAIL"

    if args.auto is not None:
        sel_str = args.auto
        print(f"[auto] 選取: {sel_str!r}")
        selected_ranks = parse_selection(sel_str, len(candidates))
    elif sys.stdin.isatty():
        result = _checklist_select(selectable, existing_live_ids,
                                   _get_id=_get_id, _fmt_score=_fmt_score)
        if result == _CHECKLIST_FALLBACK:
            try:
                sel_str = input("選取排名 (1-3,5 | all | q): ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[取消]"); return
            selected_ranks = parse_selection(sel_str, len(candidates))
        elif result is None:
            print("[取消]"); return
        else:
            selected_ranks = result
    else:
        try:
            sel_str = input("選取排名 (1-3,5 | all | q): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[取消]"); return
        selected_ranks = parse_selection(sel_str, len(candidates))

    if selected_ranks is None:
        print("[取消]"); return
    if not selected_ranks:
        print(YELLOW("[提示] 未選任何項目")); return

    chosen, rejected = select_candidates(candidates, selected_ranks, args.allow_fail)
    for rank, c in rejected:
        print(RED(f"  ✗ #{rank} {c['id']} 未過門檻（{', '.join(c['reasons'])}）→ 拒；要覆寫請加 --allow-fail"))
    if not chosen:
        print(YELLOW("[提示] 選取範圍內沒有可晉升的項目")); return
    overridden = [c for _, c in chosen if not c["pass"]]
    if overridden:
        print(YELLOW("⚠ 覆寫門檻（使用者裁決）: "
                     + ", ".join(f"{c['id']}[{' '.join(c['reasons'])}]" for c in overridden)))

    lanes_to_add = [promote_lane(c["spec"], live_risk) for _, c in chosen]
    _existing_lower = {e.lower() for e in existing_live_ids}
    new_lanes, dup_lanes = [], []
    for l in lanes_to_add:
        (dup_lanes if l["id"].lower() in _existing_lower else new_lanes).append(l)

    print(BOLD(f"\n[預覽] 選取 {len(lanes_to_add)} 條 lane（risk_pct={live_risk}）："))
    for lane in new_lanes:
        advice = gate_advice(lane)
        adv_str = ""
        if advice is not None:
            verdict, missing = advice
            adv_str = (GREEN(f"gate={verdict}") if verdict == "READY"
                       else YELLOW(f"gate={verdict} 缺:{','.join(missing)}"))
        auto_keys = [k for k in ("hypothesis", "expected_regime", "failure_regime")
                     if str(lane.get(k, "")).startswith("[auto] ")]
        print(f"  {GREEN('✓')} {lane['id']:<42}  risk_pct={lane['risk_pct']}  {adv_str}")
        if auto_keys:
            print(GRAY(f"      假設 metadata 自動填（{'/'.join(auto_keys)}，依 family={lane.get('family')}；請日後人工補寫）"))
        rw = risk_jump_warning(live_risk, _spec_risk_of(chosen, lane["id"]))
        if rw:
            print(YELLOW(f"      [警告] {rw}（不擋；--risk-pct 可調）"))
    for lane in dup_lanes:
        print(f"  {GRAY('–')} {GRAY(lane['id'] + '  [已有，跳過]')}")

    for sym, ids in concentration_warnings(new_lanes, existing_lanes):
        print(YELLOW(f"  [WARN] 同標的已在 Champion: {', '.join(ids)} → {sym} 集中度風險（不擋）"))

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
    total_risk = sum(float(s.get("risk_pct", 0) or 0) for s in merged)
    print(GREEN(f"\n[完成] {args.live_output} 現有 {len(merged)} 條 lane（本次新增 {len(added)} 條；"
                f"全開時總 risk {total_risk * 100:.2f}%）"))
    print(GRAY("[提示] 重啟 bot 生效（--portfolio 指向此檔或確認預設路徑）"))


def _run_remove(args):
    target = args.live_output if args.to == "live" else args.output
    if not os.path.exists(target):
        print(RED(f"[錯誤] 找不到目標檔: {target}"), file=sys.stderr)
        sys.exit(1)

    try:
        obj = _load_json_file(target)
        portfolio = _portfolio_of(obj, target)
    except PortfolioFileError as e:
        print(RED(f"[錯誤] {e}；移除模式不寫檔"), file=sys.stderr)
        sys.exit(1)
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

    bak = _backup(target, "remove")

    if isinstance(obj, list):
        out_obj = remaining
    else:
        out_obj = obj
        out_obj["portfolio"] = remaining
        if args.to == "live":
            out_obj["meta"] = refresh_meta(out_obj.get("meta"), remaining)
    _atomic_write_json(target, out_obj)

    print(GREEN(f"\n[完成] 移除 {len(remove_ids)} 條，{target} 現有 {len(remaining)} 條 lane"))
    print(GRAY(f"[備份] {bak}"))
    print(GRAY("[提示] 重啟 bot 生效"))


def build_parser():
    p = argparse.ArgumentParser(
        description="互動式選取 research 結果，遷移進 paper_trade/research_lanes.json；--to live 為 paper→live 晉升",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--source",    default=DEFAULT_SOURCE, metavar="PATH", help="results.json 路徑")
    p.add_argument("--output",    default=DEFAULT_OUTPUT, metavar="PATH", help="輸出 JSON 路徑")
    p.add_argument("--preset",    choices=["strict", "moderate", "loose"], default=DEFAULT_PRESET,
                   help="篩選門檻預設組合（預設 strict = README 過關定義；moderate/loose 低於門檻，選用會印警告）")
    p.add_argument("--min-oos-n",      type=int,   default=None, metavar="N")
    p.add_argument("--min-tstat",      type=float, default=None, metavar="F")
    p.add_argument("--min-robust",     type=float, default=None, metavar="F")
    p.add_argument("--min-wr",         type=float, default=None, metavar="F")
    p.add_argument("--max-mdd",        type=float, default=None, metavar="F")
    p.add_argument("--ev-lcb-positive", action="store_true", default=None,
                   help="只顯示 ev_lcb > 0 的候選（--preset strict 時自動啟用）")
    p.add_argument("--include-hard-rejected", action="store_true",
                   help="覆寫硬排除：VALID 但帶 INSUFFICIENT_OOS_TRADES/NEGATIVE_OOS_TOTAL 的列紅色列出、可選"
                        "（使用者裁決，選到時印 ⚠ 並記進 spec）；INVALID/FULL_SAMPLE_FIT/無 oos 仍一律排除")
    p.add_argument("--sort-by", "--sort", dest="sort_by", choices=list(SORT_FIELDS), default=DEFAULT_SORT,
                   help=f"排序欄位（預設 {DEFAULT_SORT}）")
    p.add_argument("--show",    default="30", metavar="N|all",
                   help="顯示前 N 名候選（預設 30，'all' 全部）")
    p.add_argument("--append",    dest="mode", action="store_const", const="append")
    p.add_argument("--overwrite", dest="mode", action="store_const", const="overwrite")
    p.set_defaults(mode="append")
    p.add_argument("--risk-pct", "--risk", dest="risk_pct", type=float, default=None, metavar="F",
                   help=f"每筆風險比例（預設 paper {PAPER_RISK_PCT} / live {LIVE_RISK_PCT}）")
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
    p.add_argument("--paper-log",    default=None,                metavar="PATH",
                   help="live_paper_log.jsonl 路徑（--to live；預設 --state 同目錄）")
    p.add_argument("--lanes",        default=DEFAULT_OUTPUT,       metavar="PATH",
                   help="research_lanes.json 路徑，提供 lane spec（--to live）")
    p.add_argument("--live-output",  default=DEFAULT_LIVE_OUTPUT,  metavar="PATH",
                   help="stock_portfolio.json 路徑（--to live）")
    p.add_argument("--min-trades",   type=int,   default=20,  metavar="N",
                   help="最少平倉筆數門檻（--to live，預設 20）")
    p.add_argument("--min-days",     type=float, default=14.0, metavar="D",
                   help="最少 paper 觀察天數門檻（首筆 open → 末筆 close；--to live，預設 14）")
    p.add_argument("--min-realized", type=float, default=None, metavar="F",
                   help="最低已實現 P&L 門檻（--to live，預設不設）")
    p.add_argument("--allow-fail",   action="store_true",
                   help="允許選取未過門檻的候選（--to live；使用者裁決，選到時印 ⚠ 警告）")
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

    risk_pct = args.risk_pct if args.risk_pct is not None else PAPER_RISK_PCT

    if not os.path.exists(args.source):
        print(RED(f"[錯誤] 找不到 source: {args.source}"), file=sys.stderr)
        sys.exit(1)
    data = json.load(open(args.source, encoding="utf-8", errors="replace"))

    filters = resolve_filters(args)
    include_hr = bool(args.include_hard_rejected)
    filtered = filter_and_sort(data, sort_by=args.sort_by, include_hard_rejected=include_hr, **filters)
    breakdown = reject_breakdown(data)
    n_hard = sum(breakdown.values())
    n_overridable = sum(1 for r in data if hard_reject_overridable(r))
    n_included = sum(1 for r in filtered if r.get("hard_reject"))

    sidecar_path = os.path.join(os.path.dirname(os.path.abspath(args.source)), "results.csv")
    sidecar = load_mt_sidecar(sidecar_path)
    _mt_filled, mt_mismatch = fill_mt_universe(filtered, sidecar)

    show_n = len(filtered) if args.show.lower() == "all" else int(args.show)

    loaded = load_target_or_exit(load_existing, args.output, args.mode)
    existing_lanes, existing_ids = loaded if loaded is not None else ([], set())

    print()
    print(BOLD(f"[篩選] {len(data)} 筆 → {len(filtered)} 筆有效 OOS（preset={args.preset}，sort={args.sort_by}）"))
    bd_str = " / ".join(f"{k} {v}" for k, v in sorted(breakdown.items(), key=lambda kv: _REJECT_BUCKETS.index(kv[0])
                                                        if kv[0] in _REJECT_BUCKETS else 99))
    print(GRAY(f"  [剔除] 硬排除共 {n_hard} 筆（不論數值）：{bd_str or '-'}"))
    if include_hr:
        print(YELLOW(f"  [覆寫] --include-hard-rejected：可覆寫硬排除列（VALID + {'/'.join(sorted(OVERRIDABLE_REJECT))}）"
                     f"共 {n_overridable} 筆改為紅色列出，其中 {n_included} 筆過數值門檻進入候選；選到時印 ⚠ 並記進 spec"))
    elif n_overridable:
        print(GRAY(f"  [提示] 其中 {n_overridable} 筆為 VALID + {'/'.join(sorted(OVERRIDABLE_REJECT))}，"
                   "要看/選這些列請加 --include-hard-rejected（使用者裁決）"))
    if args.preset != "strict":
        print(YELLOW(f"  [警告] preset={args.preset} 低於 README 門檻（strict: t≥2、n≥20、robust≥0.3、ev_lcb>0）"
                     "——候選僅供觀察，不代表過關"))
    if filters["min_oos_n"] < ENGINE_MIN_TRADES_OOS and not include_hr:
        print(YELLOW(f"  [提示] min_oos_n={filters['min_oos_n']} < {ENGINE_MIN_TRADES_OOS}：研究引擎對 n<{ENGINE_MIN_TRADES_OOS} "
                     f"一律蓋 INSUFFICIENT_OOS_TRADES（qr_data.min_trades_oos）→ 已被硬排除，此門檻無效；"
                     "要看這些列請加 --include-hard-rejected"))
    if mt_mismatch:
        print(YELLOW(f"  [WARN] results.csv 與 results.json 疑似不同批：{mt_mismatch} 筆 params/oos_n 不符 → "
                     f"這些列 mtU 顯示 ?（不填 sidecar 值；{sidecar_path}）"))
    if existing_lanes:
        print(GRAY(f"[現有] {args.output} 已有 {len(existing_lanes)} 條 lane"))
    filter_line = (
        f"  min_oos_n={filters['min_oos_n']}  min_tstat={filters['min_tstat']}"
        f"  min_robust={filters['min_robust']}  ev_lcb_positive={filters['ev_lcb_positive']}"
        f"  include_hard_rejected={include_hr}"
    )
    print(GRAY(filter_line))

    candidates = [(i + 1, r) for i, r in enumerate(filtered)]
    print_table(candidates, existing_ids, show_n)

    if not candidates:
        print(YELLOW("[提示] 沒有符合條件的候選（strict = README 過關定義；--preset moderate 可放寬觀察，但低於門檻）"))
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

    lanes_to_add = [result_to_lane(r, rank, risk_pct, args.id_suffix) for rank, r in chosen]
    new_lanes    = [l for l in lanes_to_add if l["id"] not in existing_ids]
    dup_lanes    = [l for l in lanes_to_add if l["id"] in existing_ids]

    print(BOLD(f"\n[預覽] 選取 {len(lanes_to_add)} 條 lane（risk_pct={risk_pct}）："))
    for lane in new_lanes:
        oos = lane["oos"]
        total_pct = oos["total"] * 100
        mtu = "✓" if oos.get("mt_pass_universe") is True else "✗" if oos.get("mt_pass_universe") is False else "?"
        print(f"  {GREEN('✓')} {lane['id']:<40} "
              f"OOS {'+' if total_pct >= 0 else ''}{total_pct:.1f}%  "
              f"tstat={oos['tstat']:.2f}  robust={oos['robust']:.2f}  mtU={mtu}")
    overridden = [l for l in new_lanes if l["oos"].get("hard_reject_override")]
    if overridden:
        print(YELLOW("⚠ 覆寫硬排除（使用者裁決）: "
                     + ", ".join(f"{l['id']}[{l['oos']['hard_reject_override']}]" for l in overridden)))
    for lane in dup_lanes:
        print(f"  {GRAY('–')} {GRAY(lane['id'] + '  [已有，跳過]')}")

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
        "risk_pct":  risk_pct,
        **{k: filters[k] for k in ("min_oos_n", "min_tstat", "min_robust", "ev_lcb_positive")},
        "include_hard_rejected": include_hr,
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
