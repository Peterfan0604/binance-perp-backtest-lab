
import collections
import json
import os
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_research_lanes as grl

GEN_SCRIPT = os.path.join(HERE, "gen_research_lanes.py")
BOT_DIR    = grl.BOT_DIR
PAPER_LOG  = os.path.join(BOT_DIR, "logs", "live_paper_log.jsonl")
LIVE_LOG   = os.path.join(BOT_DIR, "logs", "live_real_log.jsonl")
HEARTBEAT  = os.path.join(BOT_DIR, "logs", "live_real_heartbeat.json")

BOLD, GRAY, GREEN, YELLOW, RED, CYAN = grl.BOLD, grl.GRAY, grl.GREEN, grl.YELLOW, grl.RED, grl.CYAN


def _aggregate_closes(path, active=None):
    lane_trades = collections.defaultdict(list)
    all_trades  = []
    lane_first  = {}
    first_ts = last_ts = None
    eq_start = eq_end = None

    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            eq = ev.get("equity")
            if eq is not None:
                if eq_start is None:
                    eq_start = eq
                eq_end = eq

            lane = ev.get("lane", "")
            if active is not None and lane not in active:
                continue
            ts = ev.get("ts", "")
            if not first_ts or ts < first_ts:
                first_ts = ts
            if not last_ts or ts > last_ts:
                last_ts = ts
            if lane and ev.get("type") in ("open", "close", "entry", "signal"):
                if lane not in lane_first or ts < lane_first[lane]:
                    lane_first[lane] = ts
            if ev.get("type") == "close" and lane:
                if ev.get("pnl_actual") and ev.get("pnl") is not None:
                    pnl = ev["pnl"]
                elif ev.get("pnl_est") is not None:
                    pnl = ev["pnl_est"]
                else:
                    pnl = 0.0
                fund = ev.get("funding", 0.0) or 0.0
                lane_trades[lane].append((pnl, fund))
                all_trades.append((ts, pnl + fund))

    all_trades.sort(key=lambda x: x[0])
    return lane_trades, all_trades, lane_first, first_ts, last_ts, eq_start, eq_end


def _max_drawdown(pnls):
    cum = peak = mdd = 0.0
    for p in pnls:
        cum += p
        peak = max(peak, cum)
        mdd = max(mdd, peak - cum)
    return mdd


def _print_pnl_table(title, path, active=None, note=""):
    if not os.path.exists(path):
        print(RED(f"[錯誤] 找不到 log: {path}"))
        return
    trades, all_trades, firsts, t0, t1, eq0, eq1 = _aggregate_closes(path, active)
    lanes = sorted(active) if active is not None else sorted(trades)

    print()
    print(BOLD(f"=== {title} ==="))
    print(GRAY(f"Log    : {path}"))
    print(f"Period : {str(t0)[:10]} ~ {str(t1)[:10]}")
    if eq0 is not None:
        print(f"Equity : {eq0} -> {eq1}  change={round((eq1 or 0) - (eq0 or 0), 2)}")
    if note:
        print(GRAY(note))
    print()
    hdr = "{:<36} {:>10} {:>6} {:>8} {:>5} {:>10} {:>7} {:>10} {:>9}".format(
        "Lane", "Start", "trades", "W/L", "WR%", "Realized", "Fund", "Net", "MaxDD")
    print(BOLD(hdr))
    print("-" * len(hdr))

    rows = []
    for lane in lanes:
        pf = trades.get(lane, [])
        wins = sum(1 for p, _ in pf if p > 0)
        realized = sum(p for p, _ in pf)
        fund = sum(f for _, f in pf)
        rows.append((realized, fund, lane, len(pf), wins, len(pf) - wins,
                     _max_drawdown([p + f for p, f in pf]), firsts.get(lane, "")[:10]))
    rows.sort(key=lambda x: -x[0])

    tot_c = tot_w = tot_l = 0
    tot_rea = tot_fund = 0.0
    for realized, fund, lane, closed, wins, losses, mdd, first in rows:
        wr = wins / closed * 100 if closed else 0
        net = realized + fund
        line = "{:<36} {:>10} {:>6} {:>8} {:>4}% {:>10} {:>7} {:>10} {:>9}".format(
            lane[:36], first, closed, f"{wins}/{losses}", round(wr),
            ("+" if realized >= 0 else "") + str(round(realized, 2)),
            ("+" if fund >= 0 else "") + str(round(fund, 2)),
            ("+" if net >= 0 else "") + str(round(net, 2)), str(round(mdd, 1)))
        print(GREEN(line) if realized >= 0 else line)
        tot_c += closed; tot_w += wins; tot_l += losses
        tot_rea += realized; tot_fund += fund

    print("-" * len(hdr))
    twr = tot_w / tot_c * 100 if tot_c else 0
    tdd = _max_drawdown([p for _, p in all_trades])
    tot_net = tot_rea + tot_fund
    print(BOLD("{:<36} {:>10} {:>6} {:>8} {:>4}% {:>10} {:>7} {:>10} {:>9}".format(
        "TOTAL", "", tot_c, f"{tot_w}/{tot_l}", round(twr),
        ("+" if tot_rea >= 0 else "") + str(round(tot_rea, 2)),
        ("+" if tot_fund >= 0 else "") + str(round(tot_fund, 2)),
        ("+" if tot_net >= 0 else "") + str(round(tot_net, 2)), str(round(tdd, 1)))))


def _load_active_lanes():
    try:
        hb = json.load(open(HEARTBEAT, encoding="utf-8-sig"))
        lanes = set(hb.get("lanes", {}).keys())
        return lanes or None
    except Exception:
        return None


def show_paper_stats():
    _print_pnl_table("Paper 損益（live_paper_log.jsonl，全部 lane）", PAPER_LOG,
                     note="[注] paper 損益為 pnl_est 估計值")


def show_live_stats():
    active = _load_active_lanes()
    if active is None:
        print(YELLOW(f"[警告] 讀不到 heartbeat（{HEARTBEAT}），改列全部歷史 lane"))
        _print_pnl_table("Live 損益（live_real_log.jsonl，全部歷史 lane）", LIVE_LOG)
    else:
        _print_pnl_table(
            f"Live 損益（只算啟用中 {len(active)} 條）", LIVE_LOG, active=active,
            note="[注] Equity change 含入金/出金，非純交易損益")


def launch_dashboard():
    subprocess.Popen([sys.executable, os.path.join(HERE, "pnl_web.py")],
                     creationflags=subprocess.CREATE_NEW_CONSOLE)
    print(GRAY("[Dashboard] http://127.0.0.1:8787/ （服務在新視窗，關掉該視窗即停止）"))


def _run_gen(extra_args):
    cmd = [sys.executable, GEN_SCRIPT] + extra_args
    print(GRAY("$ " + " ".join(os.path.basename(c) if i < 2 else c
                               for i, c in enumerate(cmd))))
    try:
        subprocess.call(cmd)
    except KeyboardInterrupt:
        print("\n[取消]")


MENU = [
    ("1", "回測 → Paper  加入 lane（research_lanes.json；strict 門檻 + placebo/CI 證據門檻、ev_lcb 排序、risk 0.0025；"
          "表含 plc/liq/mh/exit/persist）",
     lambda: _run_gen([])),
    ("2", "Paper → Live  畢業上實盤（stock_portfolio.json，risk 0.01；三門檻 n≥20/days≥14/lcb>0，全列；"
          "選定後印組合層檢查 advisory）",
     lambda: _run_gen(["--to", "live", "--risk-pct", str(grl.LIVE_RISK_PCT), "--show", "all"])),
    ("3", "Paper 移除 lane（寫檔前自動備份）",
     lambda: _run_gen(["--remove"])),
    ("4", "Live  移除 lane（寫檔前自動備份）",
     lambda: _run_gen(["--remove", "--to", "live"])),
    ("5", "Paper 損益統計", show_paper_stats),
    ("6", "Live  損益統計（只算啟用中 lane）", show_live_stats),
    ("7", "損益 Dashboard 網頁（常駐服務，log 更新自動刷新）", launch_dashboard),
    ("8", "Paper → Live  覆寫門檻晉升（--allow-fail；未過三門檻者亦可選，使用者裁決，會印 ⚠）",
     lambda: _run_gen(["--to", "live", "--risk-pct", str(grl.LIVE_RISK_PCT), "--show", "all", "--allow-fail"])),
    ("9", "回測 → Paper  含硬排除列（--include-hard-rejected；VALID 但 n<20 / OOS 負者紅色列出、可選，會印 ⚠；"
          "placebo/CI 證據門檻仍生效）",
     lambda: _run_gen(["--include-hard-rejected"])),
]


def _read_key():
    if sys.stdin.isatty() and sys.platform == "win32":
        try:
            import msvcrt
            ch = msvcrt.getwch()
            print(ch)
            return ch.lower()
        except ImportError:
            pass
    try:
        return input("選擇> ").lstrip("﻿").strip().lower()[:1]
    except (EOFError, KeyboardInterrupt):
        return "q"


def main():
    grl._enable_ansi_windows()
    while True:
        print()
        print(BOLD("┌─ Lane CLI ─ 免參數選單 ─────────────────────────────┐"))
        for key, label, _ in MENU:
            print(f"  {CYAN(key)}  {label}")
        print(f"  {CYAN('q')}  離開")
        print(BOLD("└──────────────────────────────────────────────────────┘"))
        if sys.stdin.isatty():
            print("按鍵選擇: ", end="", flush=True)
        choice = _read_key()
        if choice == "q":
            print("[離開]")
            return
        for key, _, fn in MENU:
            if choice == key:
                try:
                    fn()
                except KeyboardInterrupt:
                    print("\n[取消]")
                break
        else:
            if choice:
                print(YELLOW(f"[?] 無效選項: {choice!r}"))


if __name__ == "__main__":
    main()
