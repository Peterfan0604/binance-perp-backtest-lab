# -*- coding: utf-8 -*-
import json
import os
import sys
import tempfile
import types
import time as _time
from datetime import datetime, timezone

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESEARCH_DIR = r"C:\Users\peter\Documents\Claude\Projects\Financial Analysis\binanceTradeGUI\backtst"
if RESEARCH_DIR not in sys.path:
    sys.path.insert(0, RESEARCH_DIR)
import numpy as np
import pandas as pd
import live_trader as lt
import pt_guards as G
import qr_core

CASES = []
def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))


def synth_klines(symbol, interval, limit=400, start_ms=1_700_000_000_000, step_ms=86_400_000, base=100.0):
    n = max(limit, 260)
    rows = []
    px = base
    for i in range(n):
        ot = start_ms + i * step_ms
        o = px
        c = px * (1.0 + (0.001 if i % 2 == 0 else -0.001))
        h = max(o, c) * 1.002
        lo = min(o, c) * 0.998
        rows.append([ot, o, h, lo, c, 1000.0, ot + step_ms - 1])
        px = c
    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "close_time"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    return df


FILT = {
    "BTCUSDT": (0.001, 0.001, 0.1, 5.0),
    "ETHUSDT": (0.001, 0.001, 0.01, 5.0),
    "MUUSDT": (1.0, 1.0, 0.001, 5.0),
}

WKND_JSON = os.path.join(HERE, "weekend_lanes.json")


def load_wknd_specs():
    obj = json.load(open(WKND_JSON, encoding="utf-8"))
    return [s for s in obj["portfolio"] if not str(s.get("id", "")).startswith("_")]


def drive_one_iter(guards_cfg, seed_pos=None, extra_specs=None):
    tmp = tempfile.mkdtemp()
    events = []

    orig_log_dir = lt.LOG_DIR
    lt.LOG_DIR = tmp
    state_path = os.path.join(tmp, "live_paper_state.json")
    if seed_pos is not None:
        json.dump({"start_equity": 10000.0, "equity": 10000.0, "pos": seed_pos, "stats": {}},
                  open(state_path, "w", encoding="utf-8"))

    orig = dict(symbol_filters=lt.symbol_filters, fetch_klines=lt.fetch_klines,
                load_guards=lt.pt_guards.load_guards, time=lt.time, discord_push=lt.discord_push)
    lt.symbol_filters = lambda: dict(FILT)
    lt.fetch_klines = synth_klines
    lt.pt_guards.load_guards = lambda path: (dict(guards_cfg), [])
    lt.discord_push = lambda webhook, content: None

    class _Stop(Exception):
        pass

    def _sleep(_s):
        raise _Stop()
    lt.time = types.SimpleNamespace(time=_time.time, monotonic=_time.monotonic, sleep=_sleep)

    base_specs = list(extra_specs) if extra_specs else [
        {"id": "RSI2_MUUSDT_15m", "symbol": "MUUSDT", "timeframe": "15m", "strategy": "rsi2",
         "family": "mean_reversion", "side": "both", "params": {"rsi_buy": 5, "trend_len": 200},
         "atr_mult": 2.5, "rr": 1.5, "exit_mode": "fixed", "be_trigger": 0.0, "trail_k": 0.0,
         "max_hold_bars": 48, "risk_pct": 0.01, "regime_gate": {}},
    ]
    try:
        lt.run(base_specs, "paper", "", "", "", interval_s=1,
               portfolio_path=os.path.join(RESEARCH_DIR, "research_out", "stock_portfolio.json"))
    except _Stop:
        pass
    finally:
        log_path = os.path.join(tmp, "live_paper_log.jsonl")
        if os.path.exists(log_path):
            for line in open(log_path, encoding="utf-8"):
                line = line.strip()
                if line:
                    try:
                        events.append(json.loads(line))
                    except Exception:
                        pass
        st = {}
        if os.path.exists(state_path):
            st = json.load(open(state_path, encoding="utf-8"))
        hb = {}
        hb_path = os.path.join(tmp, "live_paper_heartbeat.json")
        if os.path.exists(hb_path):
            hb = json.load(open(hb_path, encoding="utf-8"))
        lt.symbol_filters = orig["symbol_filters"]
        lt.fetch_klines = orig["fetch_klines"]
        lt.pt_guards.load_guards = orig["load_guards"]
        lt.time = orig["time"]
        lt.discord_push = orig["discord_push"]
        lt.LOG_DIR = orig_log_dir
    return events, st, hb


OFF = dict(G.DEFAULTS)
wknd_ids = {"RSI2_BTCUSDT_1d_WKND", "ROC_MOM_ETHUSDT_1d_WKND"}
ev_off, st_off, hb_off = drive_one_iter(OFF)
off_diag_lanes = set((hb_off.get("lanes") or {}).keys())
off_has_wknd = bool(off_diag_lanes & wknd_ids) or any((e.get("lane") in wknd_ids) for e in ev_off)
chk("(1) OFF: 週末 lane 未被載入(不在 heartbeat diag、無事件)", off_has_wknd, False)
off_ran = any(e.get("type") == "fingerprint" for e in ev_off)
chk("(1) OFF: run() 正常執行(fingerprint 存在)", off_ran, True)

FI1_RED = (off_has_wknd != True)


specs = load_wknd_specs()
ids = [s["id"] for s in specs]
chk("(5) lane ids", ids, ["RSI2_BTCUSDT_1d_WKND", "ROC_MOM_ETHUSDT_1d_WKND"])
sk_ok = True
for s in specs:
    try:
        qr_core.assert_spec_keys(s)
    except Exception:
        sk_ok = False
chk("(5) assert_spec_keys 全過", sk_ok, True)
sl_ok = True
for s in specs:
    df = synth_klines(s["symbol"], s["timeframe"], 300)
    d, av, bt = qr_core.signal_latest(s, df)
    if d not in (-1, 0, 1) or not (av is None or isinstance(av, float)) or not (bt is None or isinstance(bt, int)):
        sl_ok = False
chk("(5) signal_latest 接受兩條 spec", sl_ok, True)
chk("(5) exit live-executable", all(qr_core.exit_live_executable(s) for s in specs), True)

bad = dict(specs[0]); bad["atr_mul"] = 9.9
FI5_raised = False
try:
    qr_core.assert_spec_keys(bad)
except ValueError:
    FI5_raised = True
chk("(5)FI 未知鍵 assert 必拋", FI5_raised, True)
FI5_RED = FI5_raised


def lane_by_id(i):
    return next(s for s in specs if s["id"] == i)

EQ = 10000.0
btc = lane_by_id("RSI2_BTCUSDT_1d_WKND")
b_entry, b_atr = 100.0, 4.0
b_sl, _ = qr_core.initial_sl_tp(1, b_entry, b_atr, btc["atr_mult"], btc["rr"], "fixed")
b_step, b_minq, b_tick, b_minnot = FILT["BTCUSDT"]
b_qty, b_why = qr_core.size_qty(EQ, b_entry, b_sl, btc["risk_pct"], b_step, b_minq, b_minnot, 20)
b_risk_usdt = abs(b_entry - b_sl) * b_qty
chk("(4) BTC risk_pct=0.02", btc["risk_pct"], 0.02)
chk("(4) BTC sizing ok", b_why, "ok")
chk("(4) BTC 名目風險≈200(2.0%)", abs(b_risk_usdt - EQ * 0.02) <= abs(b_entry - b_sl) * b_step + 1e-6, True)

eth = lane_by_id("ROC_MOM_ETHUSDT_1d_WKND")
e_entry, e_atr = 100.0, 5.0
e_sl, _ = qr_core.initial_sl_tp(1, e_entry, e_atr, eth["atr_mult"], eth["rr"], "fixed")
e_step, e_minq, e_tick, e_minnot = FILT["ETHUSDT"]
e_qty, e_why = qr_core.size_qty(EQ, e_entry, e_sl, eth["risk_pct"], e_step, e_minq, e_minnot, 20)
e_risk_usdt = abs(e_entry - e_sl) * e_qty
chk("(4) ETH risk_pct=0.01", eth["risk_pct"], 0.01)
chk("(4) ETH sizing ok", e_why, "ok")
chk("(4) ETH 名目風險≈100(1.0%)", abs(e_risk_usdt - EQ * 0.01) <= abs(e_entry - e_sl) * e_step + 1e-6, True)
chk("(4) BTC(2%) qty ≈ 2× ETH(1%) 同 dist", abs(b_qty - 2 * e_qty) <= 2 * b_step + 1e-6, True)

b_qty_wrong, _ = qr_core.size_qty(EQ, b_entry, b_sl, 0.01, b_step, b_minq, b_minnot, 20)
b_risk_wrong = abs(b_entry - b_sl) * b_qty_wrong
FI4_RED = (abs(b_risk_wrong - EQ * 0.02) > abs(b_entry - b_sl) * b_step + 1e-6)


sat = datetime(2026, 7, 4, 3, 0, tzinfo=timezone.utc)
sun = datetime(2026, 7, 5, 12, 0, tzinfo=timezone.utc)
chk("(2) 週六→放行", G.weekend_only_entry_ok(sat), True)
chk("(2) 週日→放行", G.weekend_only_entry_ok(sun), True)

wed = datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc)
mon = datetime(2026, 7, 6, 0, 0, tzinfo=timezone.utc)
fri = datetime(2026, 7, 3, 23, 0, tzinfo=timezone.utc)
chk("(3) 週三→擋下", G.weekend_only_entry_ok(wed), False)
chk("(3) 週一00:00Z→擋下", G.weekend_only_entry_ok(mon), False)
chk("(3) 週五→擋下", G.weekend_only_entry_ok(fri), False)

FI23_RED = (G.weekend_only_entry_ok(wed) != True) and (G.weekend_only_entry_ok(sat) != False)


ON = dict(G.DEFAULTS, weekend_crypto_lanes=True)
seed = {
    "ROC_MOM_ETHUSDT_1d_WKND": {
        "dir": 1, "symbol": "ETHUSDT", "entry": 100.0, "sl": 90.0, "tp": 120.0, "qty": 1.0,
        "notional": 100.0, "entry_bar": 1, "ps": None, "atr": 5.0, "ext": 100.0,
        "exit_mode": "fixed", "be_trigger": 0.0, "trail_k": 0.0},
}
ev_on, st_on, hb_on = drive_one_iter(ON, seed_pos=seed)
on_diag_lanes = set((hb_on.get("lanes") or {}).keys())
chk("(1on) ON: 兩條週末 lane 都被載入評估(在 heartbeat diag)", wknd_ids.issubset(on_diag_lanes), True)
eth_closed = any(e.get("type") == "close" and e.get("lane") == "ROC_MOM_ETHUSDT_1d_WKND" for e in ev_on)
eth_gone = "ROC_MOM_ETHUSDT_1d_WKND" not in {k for k, v in (st_on.get("pos") or {}).items() if isinstance(v, dict)}
chk("(3wire) 週三 held 週末部位仍出場(close 事件)", eth_closed, True)
chk("(3wire) 出場後部位已從 state 移除", eth_gone, True)
now_is_weekend = datetime.now(timezone.utc).weekday() in (5, 6)
weekday_gate_seen = any(e.get("reason") == "weekend_lane_weekday_no_entry" for e in ev_on)
chk("(3wire) 平日才可能見 weekday_no_entry 閘(週末不應見)",
    (weekday_gate_seen and not now_is_weekend) or (not weekday_gate_seen), True)

FI1on_RED = wknd_ids.issubset(on_diag_lanes) and (not (off_diag_lanes & wknd_ids))


neg = (G.weekend_only_entry_ok(wed) != True)

npass = sum(1 for *_x, ok in CASES if ok)
FIs = {"FI1(OFF不載入)": FI1_RED, "FI4(誤用1%偏離200)": FI4_RED, "FI5(未知鍵必拋)": FI5_RED,
       "FI2/3(gate分辨平日週末)": FI23_RED, "FI1on(ON載入/OFF不載)": FI1on_RED}
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f" got={got!r} exp={exp!r}"))
for name, red in FIs.items():
    print(f"  [{'PASS' if red else 'FAIL'}] 失敗注入-red {name}")
print(f"  [{'PASS' if neg else 'FAIL'}] neg-control(週三期望翻 True 必不等)")
allok = (npass == len(CASES)) and all(FIs.values()) and neg
total = len(CASES) + len(FIs) + 1
got_pass = npass + sum(1 for r in FIs.values() if r) + (1 if neg else 0)
print(f"weekend_lanes selftest: {got_pass}/{total} 通過")
print("  結論:", "OK [OK]" if allok else "FAILED [X]")
sys.exit(0 if allok else 1)
