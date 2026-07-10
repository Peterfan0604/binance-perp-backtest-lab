# -*- coding: utf-8 -*-
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

RESEARCH_DIR = r"C:\Users\peter\Documents\Claude\Projects\Financial Analysis\binanceTradeGUI\backtst"
if RESEARCH_DIR and RESEARCH_DIR not in sys.path:
    sys.path.insert(0, RESEARCH_DIR)

from qr_data import atr, INTERVAL_MS, _get
from qr_strategies import STRATEGIES

HERE = os.path.dirname(os.path.abspath(__file__))
PORTFOLIO = os.path.join(RESEARCH_DIR, "research_out", "portfolio.json")
LOG_DIR = os.path.join(HERE, "..", "logs")
STATE_PATH = os.path.join(LOG_DIR, "paper_live_state.json")
LOG_PATH = os.path.join(LOG_DIR, "paper_live_log.jsonl")
HEARTBEAT_PATH = os.path.join(LOG_DIR, "paper_live_heartbeat.json")

FAPI = "https://fapi.binance.com"
TAKER = 0.0005
SLIP = 0.0002
START_EQUITY = 10000.0


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def log_event(obj):
    os.makedirs(LOG_DIR, exist_ok=True)
    obj = {"ts": _now_iso(), **obj}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def fetch_recent(symbol, interval, limit=1000):
    d = _get(f"{FAPI}/fapi/v1/klines", {"symbol": symbol, "interval": interval, "limit": limit})
    df = pd.DataFrame(d, columns=["open_time", "open", "high", "low", "close", "volume",
                                  "close_time", "qv", "n", "tb", "tq", "ig"])
    df = df[["open_time", "open", "high", "low", "close", "volume", "close_time"]].copy()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    return df.reset_index(drop=True)


def fetch_funding_rate(symbol):
    try:
        d = _get(f"{FAPI}/fapi/v1/premiumIndex", {"symbol": symbol})
        return float(d.get("lastFundingRate", 0.0) or 0.0)
    except Exception:
        return 0.0


def process_tick(state, spec, df, funding_rate):
    events = []
    sid = spec["id"]
    fn = STRATEGIES[spec["strategy"]]["fn"]
    period = INTERVAL_MS[spec["timeframe"]]
    atr_mult = float(spec["atr_mult"]); rr = float(spec["rr"])
    side_filter = spec.get("side", "both")
    risk_pct = float(spec.get("risk_pct", 0.005))
    max_hold = int(spec.get("max_hold_bars", 48))

    closed = df.iloc[:-1]
    if len(closed) < 80:
        return state, events
    closed = closed.reset_index(drop=True)
    bar_time = int(closed["close_time"].iloc[-1])
    if state.get("last_bar") == bar_time:
        return state, events
    state["last_bar"] = bar_time

    entry_params = {k: v for k, v in (spec.get("params") or {}).items()}
    long_sig, short_sig = fn(closed, **entry_params)
    a = atr(closed, 14).values
    last = len(closed) - 1
    bar = closed.iloc[-1]

    pos = state.get("position")

    if pos is not None:
        sl, tp, pside, entry = pos["sl"], pos["tp"], pos["side"], pos["entry"]
        hi, lo = float(bar["high"]), float(bar["low"])
        held = int((bar_time - pos["entry_bar"]) // period)
        x_px, reason = None, None
        if pside == 1:
            if lo <= sl: x_px, reason = sl, "stop"
            elif hi >= tp: x_px, reason = tp, "take_profit"
        else:
            if hi >= sl: x_px, reason = sl, "stop"
            elif lo <= tp: x_px, reason = tp, "take_profit"
        if x_px is None and held >= max_hold:
            x_px, reason = float(bar["close"]), "time_stop"
        if x_px is not None:
            gross = (x_px - entry) / entry if pside == 1 else (entry - x_px) / entry
            n_marks = max(0, int((bar_time - pos["entry_bar"]) // (8 * 3600 * 1000)))
            fr_total = funding_rate * n_marks
            fund = -fr_total if pside == 1 else fr_total
            net = gross - (2 * TAKER + 2 * SLIP) + fund
            pnl_usd = net * pos["notional"]
            state["equity"] = state.get("equity", START_EQUITY) + pnl_usd
            state["closed"] = state.get("closed", 0) + 1
            state["wins"] = state.get("wins", 0) + (1 if net > 0 else 0)
            state["realized"] = state.get("realized", 0.0) + pnl_usd
            ev = {"type": "close", "lane": sid, "side": pside, "reason": reason,
                  "entry": entry, "exit": x_px, "net_pct": round(net * 100, 4),
                  "pnl_usd": round(pnl_usd, 2), "held_bars": held,
                  "equity": round(state["equity"], 2)}
            events.append(ev); log_event(ev)
            state["position"] = None
            pos = None

    if pos is None and np.isfinite(a[last]) and a[last] > 0:
        L = bool(np.asarray(long_sig)[last]); S = bool(np.asarray(short_sig)[last])
        if side_filter == "long": S = False
        elif side_filter == "short": L = False
        side = 1 if (L and not S) else (-1 if (S and not L) else 0)
        if side != 0:
            entry = float(bar["close"])
            if side == 1:
                sl = entry - atr_mult * a[last]; tp = entry + rr * atr_mult * a[last]
            else:
                sl = entry + atr_mult * a[last]; tp = entry - rr * atr_mult * a[last]
            dist = abs(entry - sl)
            eq = state.get("equity", START_EQUITY)
            notional = (eq * risk_pct / dist) * entry if dist > 0 else 0.0
            state["position"] = {"side": side, "entry": entry, "sl": sl, "tp": tp,
                                 "entry_bar": bar_time, "notional": notional}
            ev = {"type": "open", "lane": sid, "side": side, "entry": entry,
                  "sl": round(sl, 6), "tp": round(tp, 6), "notional": round(notional, 2)}
            events.append(ev); log_event(ev)

    return state, events


def load_state():
    if os.path.exists(STATE_PATH):
        try:
            with open(STATE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_state(all_state):
    os.makedirs(LOG_DIR, exist_ok=True)
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(all_state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, STATE_PATH)


def load_specs():
    with open(PORTFOLIO, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj.get("portfolio", [])


def tick_all(specs, all_state):
    hb = {"ts": _now_iso(), "lanes": []}
    for spec in specs:
        sid = spec["id"]
        st = all_state.get(sid, {"equity": START_EQUITY, "closed": 0, "wins": 0,
                                 "realized": 0.0, "position": None, "last_bar": None})
        try:
            df = fetch_recent(spec["symbol"], spec["timeframe"], limit=1000)
            fr = fetch_funding_rate(spec["symbol"])
            st, _ = process_tick(st, spec, df, fr)
        except Exception as e:
            log_event({"type": "error", "lane": sid, "err": f"{type(e).__name__}: {e}"})
        all_state[sid] = st
        pos = st.get("position")
        hb["lanes"].append({
            "lane": sid, "symbol": spec["symbol"], "tf": spec["timeframe"],
            "equity": round(st.get("equity", START_EQUITY), 2),
            "closed": st.get("closed", 0), "wins": st.get("wins", 0),
            "in_position": bool(pos), "pos_side": (pos["side"] if pos else 0),
        })
    save_state(all_state)
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(HEARTBEAT_PATH, "w", encoding="utf-8") as f:
        json.dump(hb, f, ensure_ascii=False, indent=2)
    return hb


def selftest():
    print("=" * 64); print(" paper_live tick 邏輯自我驗證(合成數據)"); print("=" * 64)
    rng = np.random.default_rng(1)
    n = 400
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    op = np.empty(n); op[0] = close[0]; op[1:] = close[:-1]
    hi = np.maximum(op, close) + np.abs(rng.normal(0, 0.3, n))
    lo = np.minimum(op, close) - np.abs(rng.normal(0, 0.3, n))
    step = INTERVAL_MS["1h"]
    ot = 1_700_000_000_000 + np.arange(n) * step
    full = pd.DataFrame(dict(open_time=ot, close_time=ot + step - 1, open=op,
                             high=hi, low=lo, close=close, volume=1.0))
    spec = dict(id="DONCHIAN_TEST_1h", symbol="TEST", timeframe="1h", strategy="donchian",
                side="both", params={"dc_n": 20}, atr_mult=2.0, rr=2.0,
                max_hold_bars=24, risk_pct=0.005)
    st = {"equity": START_EQUITY, "closed": 0, "wins": 0, "realized": 0.0,
          "position": None, "last_bar": None}
    opens = closes = 0
    for i in range(100, n):
        window = full.iloc[:i + 1].reset_index(drop=True)
        st, evs = process_tick(st, spec, window, funding_rate=0.0001)
        for e in evs:
            if e["type"] == "open": opens += 1
            if e["type"] == "close": closes += 1
    ok_trades = opens >= 1 and closes >= 1
    ok_equity = abs(st["equity"] - START_EQUITY) > 0
    ok_flat_or_pos = st["position"] is None or isinstance(st["position"], dict)
    print(f"  開倉次數={opens} 平倉次數={closes}  -> {'PASS' if ok_trades else 'FAIL'}")
    print(f"  期末權益={st['equity']:.2f}(起始{START_EQUITY})  -> {'PASS' if ok_equity else 'FAIL'}")
    print(f"  已平倉{st['closed']} 勝{st['wins']}  狀態結構正常 -> {'PASS' if ok_flat_or_pos else 'FAIL'}")
    allok = ok_trades and ok_equity and ok_flat_or_pos
    print("=" * 64); print(" 結果:" + ("PASS — tick/出場/記帳邏輯正常" if allok else "FAIL"))
    return allok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if selftest() else 1)

    specs = load_specs()
    print(f"paper_live: {len(specs)} lanes from {PORTFOLIO}")
    for s in specs:
        print(f"  - {s['id']} ({s['symbol']} {s['timeframe']} {s['strategy']} side={s.get('side')})")
    all_state = load_state()
    if args.loop:
        print(f"loop every {args.interval}s. Ctrl+C to stop. logs -> {LOG_DIR}")
        while True:
            hb = tick_all(specs, all_state)
            print(f"[{hb['ts']}] tick ok; " +
                  " | ".join(f"{l['lane']}:eq{l['equity']}{'*' if l['in_position'] else ''}"
                             for l in hb["lanes"]))
            time.sleep(max(5, args.interval))
    else:
        hb = tick_all(specs, all_state)
        print(json.dumps(hb, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
