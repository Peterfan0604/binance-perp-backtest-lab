# -*- coding: utf-8 -*-
import argparse
import json
import os
import sys
import tempfile
import shutil
import types
import time as _time
from datetime import datetime, timezone

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


import pandas as pd
import live_trader as lt
import pt_guards as G

GOLDEN = os.path.join(HERE, "_golden_run.json")

THU = datetime(2026, 7, 9, 12, 0, 0, tzinfo=timezone.utc)
SAT = datetime(2026, 7, 11, 12, 0, 0, tzinfo=timezone.utc)
FIXED_MS = 1_783_600_000_000
FIXED_S = FIXED_MS / 1000.0
SENTINEL = 987654


def _fake_datetime(fixed):
    class _DT:
        @staticmethod
        def now(tz=None):
            return fixed
        fromisoformat = staticmethod(datetime.fromisoformat)
    return _DT


BAR_MS = 900_000
BASE_OT = 1_783_000_000_000


def mk_klines(close=100.0, high=100.5, low=99.5, n=400):
    def _f(symbol, interval, limit=400):
        rows = []
        for i in range(n):
            ot = BASE_OT + i * BAR_MS
            rows.append([ot, close, close, close, close, 1000.0, ot + BAR_MS - 1])
        ot2 = BASE_OT + (n - 2) * BAR_MS
        rows[n - 2] = [ot2, close, high, low, close, 1000.0, ot2 + BAR_MS - 1]
        df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "close_time"])
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = df[c].astype(float)
        df["open_time"] = df["open_time"].astype("int64")
        df["close_time"] = df["close_time"].astype("int64")
        return df
    return _f


LAST_BAR = BASE_OT + (400 - 2) * BAR_MS + BAR_MS - 1

FILT = {"MUUSDT": (1.0, 1.0, 0.001, 5.0), "BTCUSDT": (0.001, 0.001, 0.1, 5.0),
        "ETHUSDT": (0.001, 0.001, 0.01, 5.0)}


class _Clock:

    def __init__(self, ticks):
        self.t = FIXED_S
        self.n = 0
        self.ticks = ticks

    def time(self):
        return self.t

    def monotonic(self):
        return self.t

    def sleep(self, s):
        if s == SENTINEL:
            self.n += 1
            if self.n >= self.ticks:
                raise _Stop()
            return
        self.t += float(s)


def spec(sid, sym="MUUSDT", risk=0.01):
    return {"id": sid, "symbol": sym, "timeframe": "15m", "strategy": "rsi2",
            "family": "mean_reversion", "side": "both", "params": {"rsi_buy": 5, "trend_len": 200},
            "atr_mult": 2.5, "rr": 1.5, "exit_mode": "fixed", "be_trigger": 0.0, "trail_k": 0.0,
            "max_hold_bars": 48, "risk_pct": risk, "regime_gate": {}}


def held_pos(sid="A", sym="MUUSDT", d=1, entry=100.0, sl=97.5, tp=103.75, qty=40.0,
             exit_mode="fixed", be=0.0, tk=0.0, ext=None, entry_bar=None, ps="LONG"):
    return {"dir": d, "symbol": sym, "entry": entry, "sl": sl, "tp": tp, "qty": qty,
            "notional": qty * entry, "entry_bar": entry_bar if entry_bar is not None else LAST_BAR,
            "ps": ps, "atr": 1.0, "ext": ext if ext is not None else entry,
            "exit_mode": exit_mode, "be_trigger": be, "trail_k": tk}


class FakeBx:
    def __init__(self, equity=1000.0, balance=1000.0, pos_amt=None, pos_entry=100.0,
                 risk_rows=None, algos=None, mark=None, realized=None, funding=0.0,
                 equity_raises=None, skew_ms=0, market_err=None, market_fail_n=0,
                 stop_err=None, stop_fail_n=0, marks=None, marks_err=None,
                 transfers=None, transfers_err=None):
        self.calls = []
        self.equity = equity
        self.balance = balance
        self.pos_amt = dict(pos_amt or {})
        self.pos_entry = pos_entry
        self.risk_rows = list(risk_rows or [])
        self.algos = dict(algos or {})
        self.mark = mark
        self.realized = realized
        self.funding = funding
        self.equity_raises = equity_raises
        self.skew_ms = skew_ms
        self.market_err, self.market_fail_n = market_err, market_fail_n
        self.stop_err, self.stop_fail_n = stop_err, stop_fail_n
        self.marks, self.marks_err = marks, marks_err
        self.transfers, self.transfers_err = transfers, transfers_err
        self.time_offset_ms = 0
        self._eq_n = 0

    def _log(self, *a):
        self.calls.append(a)

    def account_equity(self):
        self._eq_n += 1
        self._log("account_equity")
        if self.equity_raises and self._eq_n <= self.equity_raises:
            raise lt.RateLimitedError("HTTP 418 -> banned, cooldown 0s")
        return self.equity

    def usdt_balance(self):
        self._log("usdt_balance")
        return self.balance

    def server_time(self):
        self._log("server_time")
        return int(FIXED_MS) + self.skew_ms

    def position(self, symbol, position_side=None):
        self._log("position", symbol, position_side)
        return self.pos_amt.get((symbol, position_side), 0.0), self.pos_entry

    def open_algos(self, symbol, strict=False):
        self._log("open_algos", symbol)
        return self.algos.get(symbol, [])

    def max_leverage(self, symbol):
        self._log("max_leverage", symbol)
        return 50

    def mark_price(self, symbol):
        self._log("mark_price", symbol)
        return self.mark

    def mark_prices(self):
        self._log("mark_prices")
        if self.marks_err:
            raise RuntimeError(self.marks_err)
        return dict(self.marks or {})

    def funding_sum(self, symbol, s, e):
        self._log("funding_sum", symbol)
        return self.funding

    def realized_by_side(self, symbol, ps, s, e):
        self._log("realized_by_side", symbol, ps)
        return self.realized

    def transfers_since(self, start_ms):
        self._log("transfers_since", int(start_ms))
        if self.transfers_err:
            raise RuntimeError(self.transfers_err)
        return list(self.transfers or [])

    def _req(self, method, path, params, **kw):
        self._log("_req", method, path)
        if path == "/fapi/v2/positionRisk":
            return self.risk_rows
        return {}

    def set_leverage(self, symbol, lev):
        self._log("set_leverage", symbol, lev); return {}

    def place_market(self, symbol, side, qty, position_side=None, client_id=None):
        self._log("place_market", symbol, side, qty, position_side, bool(client_id))
        if self.market_fail_n > 0:
            self.market_fail_n -= 1
            raise RuntimeError(self.market_err)
        return {"status": "FILLED"}

    def place_stop(self, symbol, exit_side, trigger_price, position_side=None, qty=None, client_id=None):
        self._log("place_stop", symbol, exit_side, trigger_price, position_side, qty, bool(client_id))
        if self.stop_fail_n > 0:
            self.stop_fail_n -= 1
            raise RuntimeError(self.stop_err)
        return {"algoId": 1}

    def place_tp(self, symbol, exit_side, tp_price, position_side=None, qty=None, client_id=None):
        self._log("place_tp", symbol, exit_side, tp_price, position_side, qty, bool(client_id))
        return {"orderId": 2}

    def close_market(self, symbol, exit_side, qty, position_side=None, client_id=None):
        self._log("close_market", symbol, exit_side, qty, position_side, bool(client_id))
        return {"status": "FILLED"}

    def cancel_all(self, symbol):
        self._log("cancel_all", symbol); return {}

    def cancel_algos(self, symbol, position_side=None):
        self._log("cancel_algos", symbol, position_side); return {}

    def cancel_algo(self, algo_id):
        self._log("cancel_algo", algo_id); return {}

    def query_order(self, symbol, orig_client_id):
        self._log("query_order", symbol, bool(orig_client_id)); return None


class _Stop(Exception):
    pass


class FakeUS:

    def __init__(self, events):
        self.events = list(events)

    def start(self):
        pass

    def maybe_keepalive(self, every_s=1800):
        pass

    def drain(self):
        e, self.events = self.events, []
        return e

    def stop(self):
        pass


def drive(mode="paper", guards=None, specs=None, seed_state=None, signals=None,
          klines=None, bx=None, now=THU, ticks=1, hints=None,
          us_events=None, wsk_cls=None, funding_age_h=1.0):
    tmp = tempfile.mkdtemp(prefix="ltgold_")
    cfg = dict(G.DEFAULTS)
    cfg.update(guards or {})
    specs = specs or [spec("A")]
    signals = signals or {}
    sig_n = {}
    _fund_tail = FIXED_MS - int(float(funding_age_h) * 3_600_000)
    _fund_ft = [_fund_tail - i * 8 * 3_600_000 for i in range(12)][::-1]
    _fund_fr = [0.0001] * 12

    def fake_fetch_funding(sym, days, cache_dir, **kw):
        return _fund_ft, _fund_fr

    def fake_signal_for(sp, df):
        sid = sp["id"]
        seq = signals.get(sid, [(0, 1.0, LAST_BAR)])
        i = min(sig_n.get(sid, 0), len(seq) - 1)
        sig_n[sid] = sig_n.get(sid, 0) + 1
        return seq[i]

    clock = _Clock(ticks)

    state_path = os.path.join(tmp, f"live_{mode}_state.json")
    if seed_state is not None:
        json.dump(seed_state, open(state_path, "w", encoding="utf-8"))

    orig = dict(
        LOG_DIR=lt.LOG_DIR, symbol_filters=lt.symbol_filters, fetch_klines=lt.fetch_klines,
        signal_for=lt.signal_for, discord_push=lt.discord_push, time=lt.time,
        datetime=lt.datetime, Binance=lt.Binance,
        load_guards=lt.pt_guards.load_guards, day_key=lt.pt_guards.day_key,
        lane_close_hint=lt.pt_userstream.lane_close_hint,
        UserStream=lt.pt_userstream.UserStream, WSKlineManager=lt.pt_wsklines.WSKlineManager,
        paper_funding_sum=lt.paper_funding_sum, fetch_funding=lt.fetch_funding,
    )
    try:
        lt.LOG_DIR = tmp
        lt.symbol_filters = lambda: dict(FILT)
        lt.fetch_klines = klines or mk_klines()
        lt.paper_funding_sum = lambda sym, a, b: 0.0
        lt.fetch_funding = fake_fetch_funding
        lt._funding_fail_cnt.clear()
        lt.signal_for = fake_signal_for
        lt.discord_push = lambda w, c: None
        lt.time = types.SimpleNamespace(time=clock.time, monotonic=clock.monotonic, sleep=clock.sleep)
        lt.datetime = _fake_datetime(now)
        lt.Binance = lambda k, s: bx
        lt.pt_guards.load_guards = lambda path: (dict(cfg), [])
        lt.pt_guards.day_key = lambda ts=None: now.strftime("%Y-%m-%d")
        if hints is not None:
            lt.pt_userstream.lane_close_hint = lambda rec, tracked: hints
        if us_events is not None:
            lt.pt_userstream.UserStream = lambda _bx, _emit: FakeUS(us_events)
        if wsk_cls is not None:
            lt.pt_wsklines.WSKlineManager = wsk_cls

        try:
            lt.run(specs, mode, "", "", "", interval_s=SENTINEL, portfolio_path=None)
        except _Stop:
            pass

        events = []
        log_path = os.path.join(tmp, f"live_{mode}_log.jsonl")
        if os.path.exists(log_path):
            for line in open(log_path, encoding="utf-8"):
                line = line.strip()
                if line:
                    events.append(json.loads(line))
        st = json.load(open(state_path, encoding="utf-8")) if os.path.exists(state_path) else {}
        hb_path = os.path.join(tmp, f"live_{mode}_heartbeat.json")
        hb = json.load(open(hb_path, encoding="utf-8")) if os.path.exists(hb_path) else {}
        calls = [list(c) for c in bx.calls] if bx is not None else []
        return normalize({"events": events, "state": st, "heartbeat": hb, "bx_calls": calls})
    finally:
        lt.LOG_DIR = orig["LOG_DIR"]
        lt.symbol_filters = orig["symbol_filters"]
        lt.fetch_klines = orig["fetch_klines"]
        lt.signal_for = orig["signal_for"]
        lt.discord_push = orig["discord_push"]
        lt.time = orig["time"]
        lt.datetime = orig["datetime"]
        lt.Binance = orig["Binance"]
        lt.pt_guards.load_guards = orig["load_guards"]
        lt.pt_guards.day_key = orig["day_key"]
        lt.pt_userstream.lane_close_hint = orig["lane_close_hint"]
        lt.pt_userstream.UserStream = orig["UserStream"]
        lt.pt_wsklines.WSKlineManager = orig["WSKlineManager"]
        lt.paper_funding_sum = orig["paper_funding_sum"]
        lt.fetch_funding = orig["fetch_funding"]
        lt._funding_fail_cnt.clear()
        shutil.rmtree(tmp, ignore_errors=True)


VOLATILE = {"pid", "live_trader_md5", "qr_core_md5", "portfolio_md5", "portfolio_path", "started_utc"}


def normalize(obj):
    if isinstance(obj, dict):
        return {k: ("<volatile>" if k in VOLATILE else normalize(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 8)
    return obj


LOW_LEV = {"pretrade_risk": True, "max_position_leverage": 0.001}
RISK_OFF = {"pretrade_risk": False, "liq_guard": False, "weekend_no_new": False,
            "us_holiday_no_new": False}
LONG_SIG = {"A": [(1, 1.0, LAST_BAR)]}


def _boom_klines(symbol, interval, limit=400):
    raise RuntimeError("synthetic kline failure")


def _wsk_boom(*a, **k):
    raise ImportError("websocket-client not installed (synthetic)")


class FakeWSK:

    def __init__(self, pairs, rest_fetch, emit=None, maxlen=400):
        self.pairs = pairs

    def start(self):
        pass

    def stop(self):
        pass

    def get_klines_df(self, sym, itv, limit=400, now=None):
        return None


SCENARIOS = {
    "p01_flat_no_signal": lambda: drive(guards=RISK_OFF),
    "p02_entry": lambda: drive(guards=RISK_OFF, signals=LONG_SIG),
    "p03_stop_hit": lambda: drive(
        guards=RISK_OFF, klines=mk_klines(close=97.0, high=97.2, low=96.0),
        seed_state={"start_equity": 10000.0, "equity": 10000.0,
                    "pos": {"A": held_pos(entry_bar=LAST_BAR - BAR_MS)}, "stats": {}}),
    "p04_tp_hit": lambda: drive(
        guards=RISK_OFF, klines=mk_klines(close=104.0, high=105.0, low=103.5),
        seed_state={"start_equity": 10000.0, "equity": 10000.0,
                    "pos": {"A": held_pos(entry_bar=LAST_BAR - BAR_MS)}, "stats": {}}),
    "p05_time_stop": lambda: drive(
        guards=RISK_OFF,
        seed_state={"start_equity": 10000.0, "equity": 10000.0,
                    "pos": {"A": held_pos(entry_bar=LAST_BAR - 100 * BAR_MS)}, "stats": {}}),
    "p06_blocked_pretrade": lambda: drive(guards=dict(RISK_OFF, **LOW_LEV), signals=LONG_SIG),
    "p07_blocked_liq": lambda: drive(
        guards=dict(RISK_OFF, liq_guard=True, liq_buffer_mult=1e6), signals=LONG_SIG),
    "p08_weekend_skip": lambda: drive(
        guards=dict(RISK_OFF, weekend_no_new=True), signals=LONG_SIG, now=SAT),
    "p09_same_symbol_held": lambda: drive(
        guards=RISK_OFF, specs=[spec("A"), spec("B")],
        signals={"B": [(1, 1.0, LAST_BAR)]},
        seed_state={"start_equity": 10000.0, "equity": 10000.0, "pos": {"A": held_pos()}, "stats": {}}),
    "p10_paper_trail_advance": lambda: drive(
        guards=RISK_OFF, klines=mk_klines(close=105.5, high=106.0, low=105.0),
        seed_state={"start_equity": 10000.0, "equity": 10000.0,
                    "pos": {"A": held_pos(tp=None, exit_mode="trail", be=1.0, tk=2.0, ext=100.0,
                                          entry_bar=LAST_BAR - BAR_MS)},
                    "stats": {}}),
    "p11_two_ticks": lambda: drive(guards=RISK_OFF, signals=LONG_SIG, ticks=2),
    "p12_trail_then_stop": lambda: drive(
        guards=RISK_OFF, klines=mk_klines(close=105.0, high=106.0, low=104.0),
        seed_state={"start_equity": 10000.0, "equity": 10000.0,
                    "pos": {"A": held_pos(tp=None, exit_mode="trail", be=1.0, tk=2.0, ext=100.0,
                                          entry_bar=LAST_BAR - BAR_MS)},
                    "stats": {}}),
    "p13_lane_exception": lambda: drive(
        guards=RISK_OFF, klines=_boom_klines),
    "p14_weekend_lanes_loaded": lambda: drive(
        guards=dict(RISK_OFF, weekend_crypto_lanes=True)),
    "p15_holiday_calendar_stale": lambda: drive(
        guards=dict(RISK_OFF, us_holiday_no_new=True),
        now=datetime(2029, 3, 1, 12, 0, 0, tzinfo=timezone.utc)),
    "p16_stop_no_gap": lambda: drive(
        guards=RISK_OFF, klines=mk_klines(close=98.0, high=98.4, low=97.0),
        seed_state={"start_equity": 10000.0, "equity": 10000.0,
                    "pos": {"A": held_pos(entry_bar=LAST_BAR - BAR_MS)}, "stats": {}}),
    "p17_trail_tp_be0_trails": lambda: drive(
        guards=RISK_OFF, klines=mk_klines(close=105.5, high=106.0, low=105.0),
        seed_state={"start_equity": 10000.0, "equity": 10000.0,
                    "pos": {"A": held_pos(tp=200.0, exit_mode="trail_tp", be=0.0, tk=2.0, ext=100.0,
                                          entry_bar=LAST_BAR - BAR_MS)},
                    "stats": {}}),
    "p18_funding_lane_fresh": lambda: drive(
        guards=RISK_OFF, specs=[dict(spec("A"), funding_veto_thr=0.0005)],
        signals=LONG_SIG, funding_age_h=1.0),
    "p19_funding_stale_blocks": lambda: drive(
        guards=RISK_OFF, specs=[dict(spec("A"), funding_veto_thr=0.0005)],
        signals=LONG_SIG, funding_age_h=20.0),

    "r01_bootstrap_clean": lambda: drive(
        mode="real", guards=dict(RISK_OFF, startup_reconcile=True, clock_check=True),
        bx=FakeBx()),
    "r02_entry_bracket": lambda: drive(
        mode="real", guards=RISK_OFF, signals=LONG_SIG, bx=FakeBx(balance=10000.0)),
    "r03_bracket_close_poll": lambda: drive(
        mode="real", guards=RISK_OFF,
        seed_state={"start_equity": 1000.0, "equity": 1000.0, "pos": {"A": held_pos()}, "stats": {}},
        bx=FakeBx(pos_amt={}, realized={"reconciled": True, "realized_pnl": 12.0, "commission": 0.5})),
    "r04_trail_advance": lambda: drive(
        mode="real", guards=RISK_OFF, klines=mk_klines(close=105.0, high=106.0, low=104.0),
        seed_state={"start_equity": 1000.0, "equity": 1000.0,
                    "pos": {"A": held_pos(tp=None, exit_mode="trail", be=1.0, tk=2.0, ext=100.0)},
                    "stats": {}},
        bx=FakeBx(pos_amt={("MUUSDT", "LONG"): 40.0}, mark=110.0)),
    "r05_trail_2021_keep_old": lambda: drive(
        mode="real", guards=RISK_OFF, klines=mk_klines(close=105.0, high=106.0, low=104.0),
        seed_state={"start_equity": 1000.0, "equity": 1000.0,
                    "pos": {"A": held_pos(tp=None, exit_mode="trail", be=1.0, tk=2.0, ext=100.0)},
                    "stats": {}},
        bx=FakeBx(pos_amt={("MUUSDT", "LONG"): 40.0}, mark=100.0)),
    "r06_kill_switch_block": lambda: drive(
        mode="real", guards=dict(RISK_OFF, pretrade_risk=True, daily_loss_limit_pct=1.0),
        signals=LONG_SIG,
        seed_state={"start_equity": 1000.0, "equity": 900.0, "pos": {}, "stats": {},
                    "day_key": THU.strftime("%Y-%m-%d"), "day_start_equity": 1000.0},
        bx=FakeBx(equity=900.0, balance=900.0)),
    "r07_kill_switch_flatten": lambda: drive(
        mode="real", guards=dict(RISK_OFF, pretrade_risk=True, daily_loss_limit_pct=1.0,
                                 kill_switch_flatten=True),
        seed_state={"start_equity": 1000.0, "equity": 900.0, "pos": {"A": held_pos()}, "stats": {},
                    "day_key": THU.strftime("%Y-%m-%d"), "day_start_equity": 1000.0},
        bx=FakeBx(equity=900.0, balance=900.0, pos_amt={("MUUSDT", "LONG"): 40.0})),
    "r08_reconcile_dirty": lambda: drive(
        mode="real", guards=dict(RISK_OFF, startup_reconcile=True),
        bx=FakeBx(risk_rows=[{"symbol": "BTCUSDT", "positionSide": "LONG", "positionAmt": "0.5",
                              "entryPrice": "60000"}],
                  algos={"MUUSDT": [{"algoId": 7}]})),
    "r09_orphan_cleanup": lambda: drive(
        mode="real", guards=RISK_OFF,
        seed_state={"start_equity": 1000.0, "equity": 1000.0,
                    "pos": {"ZZZ_OLD_LANE": held_pos(sid="ZZZ_OLD_LANE")}, "stats": {}},
        bx=FakeBx(pos_amt={("MUUSDT", "LONG"): 40.0})),
    "r10_startup_ratelimited": lambda: drive(
        mode="real", guards=RISK_OFF, bx=FakeBx(equity_raises=99)),
    "r11_clock_skew_autofix": lambda: drive(
        mode="real", guards=dict(RISK_OFF, clock_check=True, clock_autofix=True),
        bx=FakeBx(skew_ms=7000)),
    "r12_bracket_close_event": lambda: drive(
        mode="real", guards=dict(RISK_OFF, userstream=True),
        seed_state={"start_equity": 1000.0, "equity": 1000.0, "pos": {"A": held_pos()}, "stats": {}},
        bx=FakeBx(pos_amt={}, realized={"reconciled": True, "realized_pnl": 8.0, "commission": 0.4}),
        us_events=[{"kind": "order", "symbol": "MUUSDT", "status": "FILLED",
                    "order_type": "STOP_MARKET", "position_side": "LONG"}],
        hints=("MUUSDT", "LONG")),
    "r13_trail_2021_market_close": lambda: drive(
        mode="real", guards=dict(RISK_OFF, trail_2021_policy="market_close"),
        klines=mk_klines(close=105.0, high=106.0, low=104.5),
        seed_state={"start_equity": 1000.0, "equity": 1000.0,
                    "pos": {"A": held_pos(tp=None, exit_mode="trail", be=1.0, tk=2.0, ext=100.0)},
                    "stats": {}},
        bx=FakeBx(pos_amt={("MUUSDT", "LONG"): 40.0}, mark=100.0)),
    "r14_trail_replace_fail_restore": lambda: drive(
        mode="real", guards=RISK_OFF, klines=mk_klines(close=105.5, high=106.0, low=105.0),
        seed_state={"start_equity": 1000.0, "equity": 1000.0,
                    "pos": {"A": held_pos(tp=None, exit_mode="trail", be=1.0, tk=2.0, ext=100.0)},
                    "stats": {}},
        bx=FakeBx(pos_amt={("MUUSDT", "LONG"): 40.0}, mark=110.0,
                  stop_err="boom -4061", stop_fail_n=1)),
    "r15_trail_naked_abort": lambda: drive(
        mode="real", guards=RISK_OFF, klines=mk_klines(close=105.5, high=106.0, low=105.0),
        seed_state={"start_equity": 1000.0, "equity": 1000.0,
                    "pos": {"A": held_pos(tp=None, exit_mode="trail", be=1.0, tk=2.0, ext=100.0)},
                    "stats": {}},
        bx=FakeBx(pos_amt={("MUUSDT", "LONG"): 40.0}, mark=110.0,
                  stop_err="boom -4061", stop_fail_n=9)),
    "r16_entry_naked_abort": lambda: drive(
        mode="real", guards=RISK_OFF, signals=LONG_SIG,
        bx=FakeBx(balance=10000.0, stop_err="boom -4061", stop_fail_n=9)),
    "r17_entry_deferred": lambda: drive(
        mode="real", guards=RISK_OFF, signals=LONG_SIG,
        bx=FakeBx(balance=10000.0, market_err="HTTP 429 -> Too many requests", market_fail_n=99)),
    "r18_wsk_unavailable": lambda: drive(
        mode="real", guards=dict(RISK_OFF, kline_source="ws"), bx=FakeBx(),
        wsk_cls=_wsk_boom),
    "r19_wsk_enabled_rest_fallback": lambda: drive(
        mode="real", guards=dict(RISK_OFF, kline_source="ws"), bx=FakeBx(),
        wsk_cls=FakeWSK),
    "r20_entry_idempotent": lambda: drive(
        mode="real", guards=dict(RISK_OFF, idempotent_orders=True), signals=LONG_SIG,
        bx=FakeBx(balance=10000.0)),
    "r22_trail_abort_blocks_entry": lambda: drive(
        mode="real", guards=RISK_OFF, klines=mk_klines(close=105.5, high=106.0, low=105.0),
        signals=LONG_SIG,
        seed_state={"start_equity": 1000.0, "equity": 1000.0,
                    "pos": {"A": held_pos(tp=None, exit_mode="trail", be=1.0, tk=2.0, ext=100.0)},
                    "stats": {}},
        bx=FakeBx(balance=10000.0, pos_amt={("MUUSDT", "LONG"): 40.0}, mark=110.0,
                  stop_err="boom -4061", stop_fail_n=9)),
    "r21_kill_switch_pushed_once": lambda: drive(
        mode="real", guards=dict(RISK_OFF, pretrade_risk=True, daily_loss_limit_pct=1.0),
        ticks=2,
        seed_state={"start_equity": 1000.0, "equity": 900.0, "pos": {}, "stats": {},
                    "day_key": THU.strftime("%Y-%m-%d"), "day_start_equity": 1000.0},
        bx=FakeBx(equity=900.0, balance=900.0)),
    "r23_bot_ks_pct_trip": lambda: drive(
        mode="real", guards=dict(RISK_OFF, bot_daily_loss_limit_pct=1.0),
        specs=[spec("A"), spec("B", sym="BTCUSDT")],
        signals={"B": [(1, 1.0, LAST_BAR)]},
        seed_state={"start_equity": 1000.0, "equity": 1000.0,
                    "pos": {"A": held_pos()}, "stats": {},
                    "bot_day": {"key": THU.strftime("%Y-%m-%d"), "realized": -10.0,
                                "unreal_open": 0.0}},
        bx=FakeBx(equity=1000.0, balance=10000.0, pos_amt={("MUUSDT", "LONG"): 40.0},
                  marks={"MUUSDT": 100.0, "BTCUSDT": 60000.0})),
}


def run_all():
    out = {}
    for name, fn in SCENARIOS.items():
        try:
            out[name] = fn()
        except Exception as e:
            out[name] = {"__driver_error__": f"{type(e).__name__}: {e}"}
    return out


def event_types(res):
    return sorted({e.get("type") for e in res.get("events", []) if isinstance(e, dict)})


def diff(a, b, path=""):
    ds = []
    if type(a) is not type(b):
        return [f"{path}: type {type(a).__name__} != {type(b).__name__}"]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                ds.append(f"{path}.{k}: 只在新版出現 = {b[k]!r}")
            elif k not in b:
                ds.append(f"{path}.{k}: 只在 golden 出現 = {a[k]!r}")
            else:
                ds += diff(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            ds.append(f"{path}: 長度 {len(a)} -> {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            ds += diff(x, y, f"{path}[{i}]")
    elif a != b:
        ds.append(f"{path}: {a!r} -> {b!r}")
    return ds[:40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="重新產生 golden")
    ap.add_argument("--list", action="store_true", help="列出情境覆蓋的事件型別")
    args = ap.parse_args()

    cur = run_all()
    errs = {k: v["__driver_error__"] for k, v in cur.items() if "__driver_error__" in v}

    if args.list:
        for name in SCENARIOS:
            r = cur[name]
            if "__driver_error__" in r:
                print(f"  [ERR ] {name}: {r['__driver_error__']}")
            else:
                print(f"  [{len(r['events']):3d}ev] {name}: {', '.join(event_types(r)) or '(none)'}")
        return 0

    if args.update:
        if errs:
            print("[X] driver 有錯,拒絕寫 golden:")
            for k, v in errs.items():
                print(f"    {k}: {v}")
            return 1
        json.dump(cur, open(GOLDEN, "w", encoding="utf-8"), ensure_ascii=False, indent=1, sort_keys=True)
        print(f"[OK] golden 已寫入 {GOLDEN}({len(cur)} 情境)")
        for name in SCENARIOS:
            print(f"    {name}: {len(cur[name]['events'])} events, "
                  f"{len(cur[name]['bx_calls'])} bx calls")
        return 0

    if not os.path.exists(GOLDEN):
        print(f"[X] 找不到 {GOLDEN};先跑 --update")
        return 1
    old = json.load(open(GOLDEN, encoding="utf-8"))

    npass, nfail = 0, 0
    for name in SCENARIOS:
        if name in errs:
            print(f"  [FAIL] {name}: driver error {errs[name]}"); nfail += 1; continue
        if name not in old:
            print(f"  [FAIL] {name}: golden 無此情境(先 --update)"); nfail += 1; continue
        ds = diff(old[name], cur[name], name)
        if ds:
            nfail += 1
            print(f"  [FAIL] {name}: {len(ds)} 處差異")
            for d in ds[:8]:
                print(f"         {d}")
        else:
            npass += 1
            print(f"  [PASS] {name}")

    extra = set(old) - set(SCENARIOS)
    if extra:
        print(f"  [WARN] golden 有多餘情境(已從測試移除): {sorted(extra)}")

    probe = json.loads(json.dumps(old[list(SCENARIOS)[0]]))
    probe["state"]["__injected__"] = 1
    neg = bool(diff(old[list(SCENARIOS)[0]], probe, "neg"))
    print(f"  [{'PASS' if neg else 'FAIL'}] neg-control(注入欄位必被 diff 抓到)")

    total = len(SCENARIOS) + 1
    ok = (nfail == 0) and neg
    print(f"run_golden: {npass + (1 if neg else 0)}/{total} 通過")
    print("  結論:", "OK [OK]" if ok else "FAILED [X]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
