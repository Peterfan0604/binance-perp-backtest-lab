from __future__ import annotations

import argparse
import configparser
import csv
import hashlib
import hmac
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, List, Tuple, Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.src.strategy_v7_1m import AVMRStrategyV7_1m, V7Params1m
from quant.src.strategy_hf_1m import HFExecutionAlphaShortMR


BINANCE_FAPI = "https://fapi.binance.com"

RECV_WINDOW_MS = 5000


def _binance_request(req: urllib.request.Request, timeout: int) -> Any:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8")
            obj  = json.loads(body)
            raise RuntimeError(
                f"Binance HTTP {e.code} — code={obj.get('code')}  msg={obj.get('msg')}"
            ) from e
        except (ValueError, KeyError):
            raise RuntimeError(f"Binance HTTP {e.code} {e.reason}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"網路連線失敗: {e.reason}") from e


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")


class TxtLogger:
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        ensure_dir(log_dir)
        d = datetime.now(timezone.utc).strftime("%Y%m%d")
        self.events_path = log_dir / f"events_{d}.txt"
        self.trades_path = log_dir / f"trades_{d}.txt"
        self.heartbeat_path = log_dir / "heartbeat.txt"

    def event(self, event_type: str, **kwargs):
        obj = {"ts": utc_now_iso(), "event_type": event_type, **kwargs}
        append_jsonl(self.events_path, obj)

    def trade(self, **kwargs):
        obj = {"ts": utc_now_iso(), **kwargs}
        append_jsonl(self.trades_path, obj)

    def heartbeat(self, state: Dict[str, Any]):
        tmp = self.heartbeat_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump({"ts": utc_now_iso(), **state}, f, ensure_ascii=False, indent=2)
        tmp.replace(self.heartbeat_path)


@dataclass
class StrategyConfig:
    name: str
    enabled: bool = True
    execution_phase: str = "baseline"
    ttl_seconds: int = 120
    dwell_seconds: int = 2
    fixed_fill_rate: Optional[float] = None
    adverse_selection_bps: float = 0.0
    stop_slippage_bps: float = 1.0
    maker_fee_bps: float = -1.0
    taker_fee_bps: float = 4.0
    notional_usdt: float = 1000.0


@dataclass
class PaperOrder:
    strategy: str
    side: str
    price: float
    qty: float
    created_ts: float
    ttl_seconds: int
    dwell_seconds: int
    purpose: str
    touched_seconds: int = 0
    status: str = "open"


@dataclass
class RealOrder:
    strategy: str
    binance_order_id: int
    side: str
    price: float
    qty: float
    created_ts: float
    ttl_seconds: int
    purpose: str
    status: str = "NEW"


@dataclass
class Position:
    strategy: str
    side: str
    entry_price: float
    qty: float
    entry_ts: float
    entry_signal_ts: str
    bars_held: int = 0
    entry_fee: float = 0.0
    stop_price: float = 0.0


class BinancePublicClient:
    def __init__(self, symbol: str = "BTCUSDT", timeout: int = 10):
        self.symbol  = symbol.upper()
        self.timeout = timeout

    def _get_json(self, path: str, params: Dict[str, Any]) -> Any:
        url = f"{BINANCE_FAPI}{path}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "AVMR-PaperTrade/1.0"})
        return _binance_request(req, self.timeout)

    def book_ticker(self) -> Tuple[float, float]:
        j = self._get_json("/fapi/v1/ticker/bookTicker", {"symbol": self.symbol})
        return float(j["bidPrice"]), float(j["askPrice"])

    def klines_1m(self, limit: int = 700) -> pd.DataFrame:
        rows = self._get_json("/fapi/v1/klines", {"symbol": self.symbol, "interval": "1m", "limit": limit})
        data = []
        for r in rows:
            data.append({
                "timestamp": pd.to_datetime(int(r[0]), unit="ms", utc=True),
                "open": float(r[1]), "high": float(r[2]), "low": float(r[3]),
                "close": float(r[4]), "volume": float(r[5]),
            })
        return pd.DataFrame(data)


class BinanceAuthClient(BinancePublicClient):

    def __init__(self, symbol: str = "BTCUSDT", api_key: str = "", api_secret: str = "", timeout: int = 10):
        super().__init__(symbol, timeout)
        self.api_key = api_key
        self._secret = api_secret.encode("utf-8")

    def _sign(self, params: Dict[str, Any]) -> str:
        query = urllib.parse.urlencode(params)
        sig = hmac.new(self._secret, query.encode("utf-8"), hashlib.sha256).hexdigest()
        return query + "&signature=" + sig

    def _auth_headers(self) -> Dict[str, str]:
        return {"X-MBX-APIKEY": self.api_key, "User-Agent": "AVMR-LiveTrade/1.0"}

    def _get_signed(self, path: str, params: Dict[str, Any]) -> Any:
        params["timestamp"]   = int(time.time() * 1000)
        params["recvWindow"]  = RECV_WINDOW_MS
        url = f"{BINANCE_FAPI}{path}?{self._sign(params)}"
        req = urllib.request.Request(url, headers=self._auth_headers())
        return _binance_request(req, self.timeout)

    def _post_signed(self, path: str, params: Dict[str, Any]) -> Any:
        params["timestamp"]  = int(time.time() * 1000)
        params["recvWindow"] = RECV_WINDOW_MS
        body    = self._sign(params).encode("utf-8")
        headers = {**self._auth_headers(), "Content-Type": "application/x-www-form-urlencoded"}
        req = urllib.request.Request(f"{BINANCE_FAPI}{path}", data=body, headers=headers, method="POST")
        return _binance_request(req, self.timeout)

    def _delete_signed(self, path: str, params: Dict[str, Any]) -> Any:
        params["timestamp"]  = int(time.time() * 1000)
        params["recvWindow"] = RECV_WINDOW_MS
        url = f"{BINANCE_FAPI}{path}?{self._sign(params)}"
        req = urllib.request.Request(url, headers=self._auth_headers(), method="DELETE")
        return _binance_request(req, self.timeout)

    def place_limit_gtx(self, side: str, price: float, qty: float, reduce_only: bool = False) -> Dict:
        params: Dict[str, Any] = {
            "symbol": self.symbol,
            "side": side,
            "type": "LIMIT",
            "timeInForce": "GTX",
            "price": f"{price:.2f}",
            "quantity": f"{qty:.3f}",
        }
        if reduce_only:
            params["reduceOnly"] = "true"
        return self._post_signed("/fapi/v1/order", params)

    def place_market_order(self, side: str, qty: float, reduce_only: bool = False) -> Dict:
        params: Dict[str, Any] = {
            "symbol": self.symbol,
            "side": side,
            "type": "MARKET",
            "quantity": f"{qty:.3f}",
        }
        if reduce_only:
            params["reduceOnly"] = "true"
        return self._post_signed("/fapi/v1/order", params)

    def cancel_order(self, order_id: int) -> Dict:
        return self._delete_signed("/fapi/v1/order", {"symbol": self.symbol, "orderId": order_id})

    def query_order(self, order_id: int) -> Dict:
        return self._get_signed("/fapi/v1/order", {"symbol": self.symbol, "orderId": order_id})

    def get_position_risk(self) -> List[Dict]:
        return self._get_signed("/fapi/v2/positionRisk", {"symbol": self.symbol})

    def get_account_balance(self) -> List[Dict]:
        return self._get_signed("/fapi/v2/balance", {})


class CSVReplayFeed:
    def __init__(self, csv_path: Path, speed: float = 0.0, start: int = 0):
        self.df = pd.read_csv(csv_path)
        self.df["timestamp"] = pd.to_datetime(self.df["timestamp"], utc=True)
        self.i = max(start, 700)
        self.speed = speed

    def next_market(self) -> Tuple[pd.DataFrame, float, float, Dict[str, float]]:
        if self.i >= len(self.df):
            raise StopIteration
        window = self.df.iloc[: self.i + 1].copy()
        row = self.df.iloc[self.i]
        mid = float(row["close"])
        spread = max(0.1, mid * 0.0001)
        bid, ask = mid - spread / 2, mid + spread / 2
        info = {"last": mid, "bar_high": float(row["high"]), "bar_low": float(row["low"])}
        self.i += 1
        if self.speed > 0:
            time.sleep(self.speed)
        return window, bid, ask, info


class StrategySignalEngine:
    def __init__(self):
        self.strategy = AVMRStrategyV7_1m(V7Params1m())
        self.hf2_strategy = HFExecutionAlphaShortMR()

    def latest_features(self, df: pd.DataFrame) -> pd.Series:
        feat = self.strategy.compute_signals(df)
        return feat.iloc[-1]

    @staticmethod
    def phase2_filter(feat: pd.DataFrame) -> bool:
        if len(feat) < 8:
            return False
        r = feat.iloc[-1]
        prev = feat.iloc[-2]
        last3 = feat.iloc[-4:-1]
        z_rollover = (r["zscore20"] <= prev["zscore20"] + 0.15)
        rsi_rollover = (r["rsi14"] <= prev["rsi14"] + 1.0)
        mom3 = float(r["close"] / feat.iloc[-4]["close"] - 1.0)
        mom6 = float(feat.iloc[-4]["close"] / feat.iloc[-7]["close"] - 1.0)
        momentum_weakening = mom3 < max(mom6, 0) * 0.75 or mom3 < 0.0008
        vol_med = float(feat["volume"].iloc[-20:-1].median()) if len(feat) >= 21 else float(feat["volume"].median())
        volume_ok = bool(r["volume"] <= vol_med * 1.30)
        atr_q80 = float(feat["atr_pct"].iloc[-480:].quantile(0.80)) if len(feat) >= 500 else float(feat["atr_pct"].quantile(0.80))
        vol_regime_ok = bool(r["atr_pct"] <= atr_q80)
        return bool(z_rollover and rsi_rollover and momentum_weakening and volume_ok and vol_regime_ok)

    def get_signals(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, bool]]:
        feat = self.strategy.compute_signals(df)
        base = bool(feat.iloc[-1]["signal"] == -1)
        phase2 = base and self.phase2_filter(feat)
        hf2_feat = self.hf2_strategy.compute_signals(df)
        hf2 = bool(hf2_feat.iloc[-1]["signal"] == -1)
        return feat, {"baseline": base, "reality": base, "phase2": phase2, "hf2": hf2}


class PaperTradeExecutor:
    def __init__(self, symbol: str, log_dir: Path, tick_size: float = 0.1):
        self.symbol = symbol
        self.tick_size = tick_size
        self.log = TxtLogger(log_dir)
        self.signal_engine = StrategySignalEngine()
        self.strategies: Dict[str, StrategyConfig] = {
            "A_V7_BASELINE": StrategyConfig("A_V7_BASELINE", execution_phase="baseline", ttl_seconds=180, dwell_seconds=1, fixed_fill_rate=0.75, adverse_selection_bps=0.0),
            "B_V75_REALITY": StrategyConfig("B_V75_REALITY", execution_phase="reality", ttl_seconds=120, dwell_seconds=3, fixed_fill_rate=None, adverse_selection_bps=1.5),
            "C_PHASE2_EXEC_ALPHA": StrategyConfig("C_PHASE2_EXEC_ALPHA", execution_phase="phase2", ttl_seconds=120, dwell_seconds=3, fixed_fill_rate=None, adverse_selection_bps=0.5),
            "D_HF2_EXEC_ALPHA": StrategyConfig("D_HF2_EXEC_ALPHA", execution_phase="hf2", ttl_seconds=90, dwell_seconds=2, fixed_fill_rate=None, adverse_selection_bps=0.75, stop_slippage_bps=1.5),
        }
        self.orders: Dict[str, Optional[PaperOrder]] = {k: None for k in self.strategies}
        self.positions: Dict[str, Optional[Position]] = {k: None for k in self.strategies}
        self.equity: Dict[str, float] = {k: 0.0 for k in self.strategies}
        self.closed: Dict[str, int] = {k: 0 for k in self.strategies}
        self.wins: Dict[str, int] = {k: 0 for k in self.strategies}
        self.signals_seen: Dict[str, int] = {k: 0 for k in self.strategies}
        self.fills: Dict[str, int] = {k: 0 for k in self.strategies}
        self.last_signal_minute: Dict[str, str] = {k: "" for k in self.strategies}

    def round_tick(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, 8)

    def _qty(self, price: float, cfg: StrategyConfig) -> float:
        return cfg.notional_usdt / price

    def _fee(self, notional: float, bps: float) -> float:
        return notional * bps / 10000.0

    def place_short_order(self, name: str, ask: float, bid: float, feat_row: pd.Series):
        cfg = self.strategies[name]
        if self.positions[name] is not None or self.orders[name] is not None:
            return
        limit = self.round_tick(ask + self.tick_size)
        if limit <= bid:
            self.log.event("post_only_reject", strategy=name, bid=bid, ask=ask, limit=limit)
            return
        qty = self._qty(limit, cfg)
        order = PaperOrder(name, "SELL", limit, qty, time.time(), cfg.ttl_seconds, cfg.dwell_seconds, "entry")
        self.orders[name] = order
        self.log.event("order_new", strategy=name, side="SELL", purpose="entry", price=limit, qty=qty,
                       zscore=float(feat_row.get("zscore20", np.nan)), rsi=float(feat_row.get("rsi14", np.nan)),
                       adx=float(feat_row.get("adx14", np.nan)), atr_pct=float(feat_row.get("atr_pct", np.nan)))

    def place_tp_order(self, pos: Position, bid: float):
        name = pos.strategy
        cfg = self.strategies[name]
        if self.orders[name] is not None:
            return
        limit = self.round_tick(bid - self.tick_size)
        qty = pos.qty
        self.orders[name] = PaperOrder(name, "BUY", limit, qty, time.time(), min(60, cfg.ttl_seconds), 2, "tp_exit")
        self.log.event("order_new", strategy=name, side="BUY", purpose="tp_exit", price=limit, qty=qty)

    def process_orders(self, bid: float, ask: float):
        now = time.time()
        for name, order in list(self.orders.items()):
            if order is None:
                continue
            cfg = self.strategies[name]
            if now - order.created_ts > order.ttl_seconds:
                self.log.event("order_cancel", strategy=name, purpose=order.purpose, price=order.price,
                               age_seconds=round(now - order.created_ts, 1), touched_seconds=order.touched_seconds)
                self.orders[name] = None
                continue

            touched = False
            if order.side == "SELL" and bid >= order.price:
                touched = True
            if order.side == "BUY" and ask <= order.price:
                touched = True
            if touched:
                order.touched_seconds += 1
            else:
                order.touched_seconds = max(0, order.touched_seconds - 1)
            if order.touched_seconds < order.dwell_seconds:
                continue

            if cfg.fixed_fill_rate is not None and random.random() > cfg.fixed_fill_rate:
                self.log.event("order_touched_missed", strategy=name, purpose=order.purpose, price=order.price,
                               fixed_fill_rate=cfg.fixed_fill_rate)
                self.orders[name] = None
                continue
            self.fill_order(order, bid=bid, ask=ask)
            self.orders[name] = None

    def fill_order(self, order: PaperOrder, bid: float, ask: float):
        cfg = self.strategies[order.strategy]
        price = order.price
        notional = price * order.qty
        fee = self._fee(notional, cfg.maker_fee_bps)
        if order.purpose == "entry":
            price_adj = price * (1.0 - cfg.adverse_selection_bps / 10000.0)
            stop_price = price_adj + self.last_atr_abs * 1.5 if hasattr(self, "last_atr_abs") else price_adj * 1.0015
            self.positions[order.strategy] = Position(order.strategy, "short", price_adj, order.qty, time.time(), utc_now_iso(), 0, fee, stop_price)
            self.fills[order.strategy] += 1
            self.log.event("order_fill", strategy=order.strategy, side=order.side, purpose=order.purpose,
                           price=price_adj, raw_price=price, qty=order.qty, fee=fee, bid=bid, ask=ask,
                           stop_price=stop_price)
        elif order.purpose == "tp_exit":
            pos = self.positions[order.strategy]
            if pos:
                self.close_position(order.strategy, exit_price=price, exit_reason="tp_maker", fee_bps=cfg.maker_fee_bps)

    def close_position(self, name: str, exit_price: float, exit_reason: str, fee_bps: float):
        pos = self.positions[name]
        if pos is None:
            return
        cfg = self.strategies[name]
        notional_exit = exit_price * pos.qty
        exit_fee = self._fee(notional_exit, fee_bps)
        gross = (pos.entry_price - exit_price) * pos.qty
        pnl = gross - pos.entry_fee - exit_fee
        self.equity[name] += pnl
        self.closed[name] += 1
        if pnl > 0:
            self.wins[name] += 1
        self.log.trade(strategy=name, symbol=self.symbol, side="SHORT", entry_price=pos.entry_price,
                       exit_price=exit_price, qty=pos.qty, gross_pnl=gross, pnl=pnl, cumulative_pnl=self.equity[name],
                       exit_reason=exit_reason, bars_held=pos.bars_held, entry_fee=pos.entry_fee, exit_fee=exit_fee)
        self.log.event("position_close", strategy=name, exit_reason=exit_reason, pnl=pnl,
                       cumulative_pnl=self.equity[name], win=pnl > 0)
        self.positions[name] = None
        self.orders[name] = None

    def process_positions(self, feat: pd.DataFrame, bid: float, ask: float, last: float):
        r = feat.iloc[-1]
        self.last_atr_abs = float(r.get("atr14", 0.0))
        for name, pos in list(self.positions.items()):
            if pos is None:
                continue
            cfg = self.strategies[name]
            pos.bars_held += 1
            if ask >= pos.stop_price:
                exit_price = ask * (1.0 + cfg.stop_slippage_bps / 10000.0)
                self.close_position(name, exit_price=exit_price, exit_reason="stop_taker", fee_bps=cfg.taker_fee_bps)
                continue
            if float(r.get("zscore20", 999)) <= 0.4:
                self.place_tp_order(pos, bid=bid)
                continue
            if pos.bars_held >= 60:
                exit_price = ask * (1.0 + cfg.stop_slippage_bps / 10000.0)
                self.close_position(name, exit_price=exit_price, exit_reason="time_taker", fee_bps=cfg.taker_fee_bps)

    def on_market(self, df: pd.DataFrame, bid: float, ask: float, info: Optional[Dict[str, float]] = None):
        last = (bid + ask) / 2.0
        feat, sigs = self.signal_engine.get_signals(df)
        r = feat.iloc[-1]
        minute_key = str(pd.to_datetime(r["timestamp"])) if "timestamp" in r else utc_now_iso()[:16]

        self.process_orders(bid, ask)
        self.process_positions(feat, bid, ask, last)

        for name, cfg in self.strategies.items():
            if not cfg.enabled:
                continue
            phase = cfg.execution_phase
            if sigs.get(phase, False) and self.last_signal_minute[name] != minute_key:
                self.last_signal_minute[name] = minute_key
                self.signals_seen[name] += 1
                self.log.event("signal", strategy=name, phase=phase, price=float(r["close"]),
                               zscore=float(r["zscore20"]), rsi=float(r["rsi14"]), adx=float(r["adx14"]),
                               atr_pct=float(r["atr_pct"]), volume=float(r["volume"]))
                self.place_short_order(name, ask=ask, bid=bid, feat_row=r)

        self.write_heartbeat(bid, ask, feat)

    def write_heartbeat(self, bid: float, ask: float, feat: pd.DataFrame):
        rows = []
        for name in self.strategies:
            closed = self.closed[name]
            wins = self.wins[name]
            pos = self.positions[name]
            order = self.orders[name]
            unreal = 0.0
            if pos:
                mid = (bid + ask) / 2.0
                unreal = (pos.entry_price - mid) * pos.qty
            rows.append({
                "strategy": name,
                "phase": self.strategies[name].execution_phase,
                "signals": self.signals_seen[name],
                "fills": self.fills[name],
                "closed_trades": closed,
                "wins": wins,
                "win_rate": (wins / closed if closed else None),
                "fill_rate": (self.fills[name] / self.signals_seen[name] if self.signals_seen[name] else None),
                "ev_per_trade": (self.equity[name] / closed if closed else None),
                "realized_pnl": self.equity[name],
                "unrealized_pnl": unreal,
                "total_pnl": self.equity[name] + unreal,
                "open_position": asdict(pos) if pos else None,
                "open_order": asdict(order) if order else None,
            })
        last = feat.iloc[-1]
        self.log.heartbeat({
            "symbol": self.symbol,
            "bid": bid,
            "ask": ask,
            "last_feature_time": str(last.get("timestamp", "")),
            "last_zscore": float(last.get("zscore20", np.nan)),
            "last_rsi": float(last.get("rsi14", np.nan)),
            "last_adx": float(last.get("adx14", np.nan)),
            "strategies": rows,
        })


class LiveTradeExecutor:

    def __init__(self, symbol: str, log_dir: Path, auth: BinanceAuthClient,
                 tick_size: float = 0.1, qty_precision: int = 3):
        self.symbol = symbol
        self.tick_size = tick_size
        self.qty_precision = qty_precision
        self.auth = auth
        self.log = TxtLogger(log_dir)
        self.signal_engine = StrategySignalEngine()
        self.strategies: Dict[str, StrategyConfig] = {
            "A_V7_BASELINE":      StrategyConfig("A_V7_BASELINE",      execution_phase="baseline", ttl_seconds=180, dwell_seconds=1,  fixed_fill_rate=None, adverse_selection_bps=0.0),
            "B_V75_REALITY":      StrategyConfig("B_V75_REALITY",      execution_phase="reality",  ttl_seconds=120, dwell_seconds=3,  fixed_fill_rate=None, adverse_selection_bps=1.5),
            "C_PHASE2_EXEC_ALPHA":StrategyConfig("C_PHASE2_EXEC_ALPHA", execution_phase="phase2",  ttl_seconds=120, dwell_seconds=3,  fixed_fill_rate=None, adverse_selection_bps=0.5),
            "D_HF2_EXEC_ALPHA":   StrategyConfig("D_HF2_EXEC_ALPHA",   execution_phase="hf2",     ttl_seconds=90,  dwell_seconds=2,  fixed_fill_rate=None, adverse_selection_bps=0.75, stop_slippage_bps=1.5),
        }
        self.real_orders: Dict[str, Optional[RealOrder]] = {k: None for k in self.strategies}
        self.positions: Dict[str, Optional[Position]]   = {k: None for k in self.strategies}
        self.equity: Dict[str, float]   = {k: 0.0 for k in self.strategies}
        self.closed: Dict[str, int]     = {k: 0   for k in self.strategies}
        self.wins: Dict[str, int]       = {k: 0   for k in self.strategies}
        self.signals_seen: Dict[str, int] = {k: 0 for k in self.strategies}
        self.fills: Dict[str, int]      = {k: 0   for k in self.strategies}
        self.last_signal_minute: Dict[str, str] = {k: "" for k in self.strategies}
        self.last_atr_abs: float = 0.0

    def round_tick(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, 8)

    def _qty(self, price: float, cfg: StrategyConfig) -> float:
        raw = cfg.notional_usdt / price
        return round(raw, self.qty_precision)

    def _fee(self, notional: float, bps: float) -> float:
        return notional * bps / 10000.0

    def place_short_order(self, name: str, ask: float, bid: float, feat_row: pd.Series):
        cfg = self.strategies[name]
        if self.positions[name] is not None or self.real_orders[name] is not None:
            return
        limit = self.round_tick(ask + self.tick_size)
        if limit <= bid:
            self.log.event("post_only_reject", strategy=name, bid=bid, ask=ask, limit=limit)
            return
        qty = self._qty(limit, cfg)
        try:
            resp = self.auth.place_limit_gtx("SELL", limit, qty)
            order_id = int(resp["orderId"])
            self.real_orders[name] = RealOrder(name, order_id, "SELL", limit, qty,
                                               time.time(), cfg.ttl_seconds, "entry")
            self.log.event("order_new", strategy=name, side="SELL", purpose="entry",
                           binance_order_id=order_id, price=limit, qty=qty,
                           zscore=float(feat_row.get("zscore20", np.nan)),
                           rsi=float(feat_row.get("rsi14", np.nan)),
                           adx=float(feat_row.get("adx14", np.nan)),
                           atr_pct=float(feat_row.get("atr_pct", np.nan)))
        except Exception as e:
            self.log.event("order_error", strategy=name, purpose="entry", error=str(e))
            print(f"[{name}] place_short_order error: {e}")

    def place_tp_order(self, pos: Position, bid: float):
        name = pos.strategy
        cfg = self.strategies[name]
        if self.real_orders[name] is not None:
            return
        limit = self.round_tick(bid - self.tick_size)
        try:
            resp = self.auth.place_limit_gtx("BUY", limit, pos.qty, reduce_only=True)
            order_id = int(resp["orderId"])
            self.real_orders[name] = RealOrder(name, order_id, "BUY", limit, pos.qty,
                                               time.time(), min(60, cfg.ttl_seconds), "tp_exit")
            self.log.event("order_new", strategy=name, side="BUY", purpose="tp_exit",
                           binance_order_id=order_id, price=limit, qty=pos.qty)
        except Exception as e:
            self.log.event("order_error", strategy=name, purpose="tp_exit", error=str(e))
            print(f"[{name}] place_tp_order error: {e}")

    def _cancel_open_order(self, name: str):
        order = self.real_orders[name]
        if order is None:
            return
        try:
            self.auth.cancel_order(order.binance_order_id)
            self.log.event("order_cancel", strategy=name,
                           binance_order_id=order.binance_order_id, purpose=order.purpose,
                           age_seconds=round(time.time() - order.created_ts, 1))
        except Exception as e:
            self.log.event("cancel_error", strategy=name, error=str(e))
        self.real_orders[name] = None

    def poll_orders(self):
        now = time.time()
        for name, order in list(self.real_orders.items()):
            if order is None:
                continue
            if now - order.created_ts > order.ttl_seconds:
                self._cancel_open_order(name)
                continue
            try:
                resp = self.auth.query_order(order.binance_order_id)
                status = resp.get("status", "")
                if status in ("CANCELED", "EXPIRED", "REJECTED"):
                    self.log.event("order_done", strategy=name, status=status,
                                   binance_order_id=order.binance_order_id)
                    self.real_orders[name] = None
                elif status == "FILLED":
                    filled_qty = float(resp.get("executedQty", order.qty))
                    avg_price  = float(resp.get("avgPrice", order.price))
                    self._on_fill(order, filled_qty, avg_price)
                    self.real_orders[name] = None
            except Exception as e:
                self.log.event("poll_error", strategy=name,
                               binance_order_id=order.binance_order_id, error=str(e))

    def _on_fill(self, order: RealOrder, filled_qty: float, avg_price: float):
        name = order.strategy
        cfg  = self.strategies[name]
        fee  = self._fee(avg_price * filled_qty, cfg.maker_fee_bps)
        if order.purpose == "entry":
            stop_price = (avg_price + self.last_atr_abs * 1.5
                          if self.last_atr_abs else avg_price * 1.0015)
            self.positions[name] = Position(name, "short", avg_price, filled_qty,
                                            time.time(), utc_now_iso(), 0, fee, stop_price)
            self.fills[name] += 1
            self.log.event("order_fill", strategy=name, side="SELL", purpose="entry",
                           binance_order_id=order.binance_order_id,
                           price=avg_price, qty=filled_qty, fee=fee, stop_price=stop_price)
        elif order.purpose == "tp_exit":
            pos = self.positions[name]
            if pos:
                self._record_close(name, avg_price, "tp_maker", cfg.maker_fee_bps)

    def _close_market(self, name: str, exit_reason: str, ask: float):
        self._cancel_open_order(name)
        pos = self.positions[name]
        if not pos:
            return
        cfg = self.strategies[name]
        try:
            resp = self.auth.place_market_order("BUY", pos.qty, reduce_only=True)
            self.log.event("market_close_sent", strategy=name, exit_reason=exit_reason,
                           binance_order_id=resp.get("orderId"), qty=pos.qty)
        except Exception as e:
            self.log.event("close_error", strategy=name, exit_reason=exit_reason, error=str(e))
            print(f"[{name}] _close_market error: {e}")
        exit_price = ask * (1.0 + cfg.stop_slippage_bps / 10000.0)
        self._record_close(name, exit_price, exit_reason, cfg.taker_fee_bps)

    def _record_close(self, name: str, exit_price: float, exit_reason: str, fee_bps: float):
        pos = self.positions[name]
        if pos is None:
            return
        notional_exit = exit_price * pos.qty
        exit_fee = self._fee(notional_exit, fee_bps)
        gross = (pos.entry_price - exit_price) * pos.qty
        pnl   = gross - pos.entry_fee - exit_fee
        self.equity[name] += pnl
        self.closed[name] += 1
        if pnl > 0:
            self.wins[name] += 1
        self.log.trade(strategy=name, symbol=self.symbol, side="SHORT",
                       entry_price=pos.entry_price, exit_price=exit_price,
                       qty=pos.qty, gross_pnl=gross, pnl=pnl,
                       cumulative_pnl=self.equity[name], exit_reason=exit_reason,
                       bars_held=pos.bars_held, entry_fee=pos.entry_fee, exit_fee=exit_fee)
        self.log.event("position_close", strategy=name, exit_reason=exit_reason,
                       pnl=pnl, cumulative_pnl=self.equity[name], win=pnl > 0)
        self.positions[name] = None
        self.real_orders[name] = None

    def process_positions(self, feat: pd.DataFrame, bid: float, ask: float):
        r = feat.iloc[-1]
        self.last_atr_abs = float(r.get("atr14", 0.0))
        for name, pos in list(self.positions.items()):
            if pos is None:
                continue
            pos.bars_held += 1
            if ask >= pos.stop_price:
                self._close_market(name, "stop_taker", ask)
                continue
            if float(r.get("zscore20", 999)) <= 0.4:
                self.place_tp_order(pos, bid=bid)
                continue
            if pos.bars_held >= 60:
                self._close_market(name, "time_taker", ask)

    def on_market(self, df: pd.DataFrame, bid: float, ask: float):
        feat, sigs = self.signal_engine.get_signals(df)
        r = feat.iloc[-1]
        minute_key = str(pd.to_datetime(r["timestamp"])) if "timestamp" in r else utc_now_iso()[:16]

        self.poll_orders()
        self.process_positions(feat, bid, ask)

        for name, cfg in self.strategies.items():
            if not cfg.enabled:
                continue
            phase = cfg.execution_phase
            if sigs.get(phase, False) and self.last_signal_minute[name] != minute_key:
                self.last_signal_minute[name] = minute_key
                self.signals_seen[name] += 1
                self.log.event("signal", strategy=name, phase=phase, price=float(r["close"]),
                               zscore=float(r["zscore20"]), rsi=float(r["rsi14"]),
                               adx=float(r["adx14"]), atr_pct=float(r["atr_pct"]),
                               volume=float(r["volume"]))
                self.place_short_order(name, ask=ask, bid=bid, feat_row=r)

        self.write_heartbeat(bid, ask, feat)

    def write_heartbeat(self, bid: float, ask: float, feat: pd.DataFrame):
        rows = []
        for name in self.strategies:
            closed = self.closed[name]
            wins   = self.wins[name]
            pos    = self.positions[name]
            order  = self.real_orders[name]
            unreal = 0.0
            if pos:
                mid    = (bid + ask) / 2.0
                unreal = (pos.entry_price - mid) * pos.qty
            rows.append({
                "strategy":      name,
                "phase":         self.strategies[name].execution_phase,
                "signals":       self.signals_seen[name],
                "fills":         self.fills[name],
                "closed_trades": closed,
                "wins":          wins,
                "win_rate":      (wins / closed if closed else None),
                "fill_rate":     (self.fills[name] / self.signals_seen[name] if self.signals_seen[name] else None),
                "ev_per_trade":  (self.equity[name] / closed if closed else None),
                "realized_pnl":  self.equity[name],
                "unrealized_pnl":unreal,
                "total_pnl":     self.equity[name] + unreal,
                "open_position": asdict(pos) if pos else None,
                "open_order":    ({"binance_order_id": order.binance_order_id,
                                   "purpose": order.purpose, "price": order.price}
                                  if order else None),
            })
        last = feat.iloc[-1]
        self.log.heartbeat({
            "symbol":            self.symbol,
            "mode":              "real",
            "bid":               bid,
            "ask":               ask,
            "last_feature_time": str(last.get("timestamp", "")),
            "last_zscore":       float(last.get("zscore20", np.nan)),
            "last_rsi":          float(last.get("rsi14", np.nan)),
            "last_adx":          float(last.get("adx14", np.nan)),
            "strategies":        rows,
        })

    def cancel_all(self):
        for name in list(self.strategies):
            if self.real_orders[name]:
                self._cancel_open_order(name)


def run_live(args):
    client = BinancePublicClient(args.symbol)
    exe = PaperTradeExecutor(args.symbol, Path(args.log_dir), tick_size=args.tick_size)
    print(f"[LIVE] {args.symbol} paper executor started. Logs: {args.log_dir}")
    while True:
        try:
            df = client.klines_1m(limit=args.kline_limit)
            bid, ask = client.book_ticker()
            exe.on_market(df, bid, ask)
            time.sleep(args.poll_seconds)
        except KeyboardInterrupt:
            print("Stopped.")
            return
        except Exception as e:
            exe.log.event("error", message=str(e))
            print(f"ERROR: {e}")
            time.sleep(max(5, args.poll_seconds))


def _startup_check(auth: BinanceAuthClient) -> bool:
    SEP = "─" * 56
    ok = True
    print(SEP)
    print(f"  Pre-flight check — {auth.symbol}")
    print(SEP)

    try:
        bid, ask = auth.book_ticker()
        mid = (bid + ask) / 2
        print(f"  [✓] 公開 API — Book Ticker   bid={bid:.2f}  ask={ask:.2f}  mid={mid:.2f}")
    except Exception as e:
        print(f"  [✗] 公開 API — Book Ticker   FAIL: {e}")
        ok = False

    try:
        df = auth.klines_1m(limit=5)
        last_ts  = df.iloc[-1]["timestamp"]
        last_cls = df.iloc[-1]["close"]
        print(f"  [✓] 公開 API — Klines (1m)   latest close={last_cls:.2f}  time={last_ts}")
    except Exception as e:
        print(f"  [✗] 公開 API — Klines (1m)   FAIL: {e}")
        ok = False

    try:
        balances = auth.get_account_balance()
        usdt = next((b for b in balances if b.get("asset") == "USDT"), None)
        if usdt:
            wb  = float(usdt.get("balance",          0))
            avl = float(usdt.get("availableBalance", 0))
            print(f"  [✓] 認證 API — 帳戶餘額       USDT wallet={wb:.4f}  available={avl:.4f}")
        else:
            print("  [!] 認證 API — 帳戶餘額       (找不到 USDT 餘額，請確認為 Futures 帳戶)")
    except Exception as e:
        print(f"  [✗] 認證 API — 帳戶餘額       FAIL: {e}")
        ok = False

    try:
        positions = auth.get_position_risk()
        open_pos  = [p for p in positions if float(p.get("positionAmt", 0)) != 0]
        if open_pos:
            for p in open_pos:
                print(f"  [!] 認證 API — 現有持倉       {p.get('symbol')} amt={p.get('positionAmt')}  entry={p.get('entryPrice')}  uPnL={p.get('unRealizedProfit')}")
        else:
            print(f"  [✓] 認證 API — 持倉風險       無持倉（共查到 {len(positions)} 個合約）")
    except Exception as e:
        print(f"  [✗] 認證 API — 持倉風險       FAIL: {e}")
        ok = False

    print(SEP)
    if ok:
        print("  結果：全部通過，準備進入主迴圈 ✓")
    else:
        print("  結果：有項目失敗，請修正後再啟動 ✗")
    print(SEP)
    return ok


def run_verify(args):
    api_key    = args.api_key    or os.environ.get("BINANCE_API_KEY", "")
    api_secret = args.api_secret or os.environ.get("BINANCE_API_SECRET", "")
    if not api_key or not api_secret:
        print("ERROR: verify 模式需要 API key/secret。\n"
              "  請在 config.ini 填入 api_key / api_secret，\n"
              "  或設定環境變數 BINANCE_API_KEY / BINANCE_API_SECRET")
        sys.exit(1)
    auth   = BinanceAuthClient(args.symbol, api_key, api_secret)
    passed = _startup_check(auth)
    sys.exit(0 if passed else 1)


def run_real(args):
    api_key    = args.api_key    or os.environ.get("BINANCE_API_KEY", "")
    api_secret = args.api_secret or os.environ.get("BINANCE_API_SECRET", "")
    if not api_key or not api_secret:
        print("ERROR: Binance API key/secret required.\n"
              "  Use --api-key / --api-secret  or set env vars\n"
              "  BINANCE_API_KEY / BINANCE_API_SECRET")
        sys.exit(1)
    auth = BinanceAuthClient(args.symbol, api_key, api_secret)

    if not _startup_check(auth):
        sys.exit(1)

    exe  = LiveTradeExecutor(args.symbol, Path(args.log_dir), auth, tick_size=args.tick_size)
    if args.strategies:
        allowed = {s.strip() for s in args.strategies.split(",")}
        for name, cfg in exe.strategies.items():
            cfg.enabled = name in allowed
    active = [k for k, v in exe.strategies.items() if v.enabled]
    print(f"[REAL] {args.symbol} live executor started. Logs: {args.log_dir}")
    print(f"[REAL] Active strategies: {active}")
    while True:
        try:
            df       = auth.klines_1m(limit=args.kline_limit)
            bid, ask = auth.book_ticker()
            exe.on_market(df, bid, ask)
            time.sleep(args.poll_seconds)
        except KeyboardInterrupt:
            print("\n[REAL] Shutting down — cancelling all open orders …")
            exe.cancel_all()
            return
        except Exception as e:
            exe.log.event("error", message=str(e))
            print(f"ERROR: {e}")
            time.sleep(max(5, args.poll_seconds))


def run_replay(args):
    feed = CSVReplayFeed(Path(args.csv), speed=args.replay_sleep, start=args.start_index)
    exe = PaperTradeExecutor(args.symbol, Path(args.log_dir), tick_size=args.tick_size)
    print(f"[REPLAY] {args.csv} started. Logs: {args.log_dir}")
    n = 0
    while True:
        try:
            df, bid, ask, info = feed.next_market()
            exe.on_market(df, bid, ask, info)
            n += 1
            if args.max_bars and n >= args.max_bars:
                break
        except StopIteration:
            break
        except KeyboardInterrupt:
            break
    print("Replay finished.")


def _read_config(path: str) -> Dict[str, Any]:
    cfg = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    cfg.read(path, encoding="utf-8")

    out: Dict[str, Any] = {}

    def _get(section: str, key: str, typ: type, dest: Optional[str] = None) -> None:
        if cfg.has_option(section, key):
            raw = cfg.get(section, key).strip()
            if raw:
                out[dest or key] = typ(raw)

    _get("binance",  "api_key",      str)
    _get("binance",  "api_secret",   str)
    _get("binance",  "symbol",       str)
    _get("executor", "mode",         str)
    _get("executor", "log_dir",      str,   dest="log_dir")
    _get("executor", "tick_size",    float, dest="tick_size")
    _get("executor", "poll_seconds", float, dest="poll_seconds")
    _get("executor", "kline_limit",  int,   dest="kline_limit")
    _get("executor", "strategies",   str)
    _get("replay",   "csv",          str)
    _get("replay",   "replay_sleep", float, dest="replay_sleep")
    _get("replay",   "start_index",  int,   dest="start_index")
    _get("replay",   "max_bars",     int,   dest="max_bars")
    return out


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(ROOT / "config.ini"))
    pre_args, _ = pre.parse_known_args()
    cfg_defaults = _read_config(pre_args.config)

    p = argparse.ArgumentParser(
        description="Paper / live trade executor for AVMR strategies.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=str(ROOT / "config.ini"),
                   help="Path to INI config file (values here override built-in defaults; "
                        "CLI flags override config file).")
    p.add_argument("--mode", choices=["live", "replay", "real", "verify"], default="live",
                   help="live=paper (public API) | real=live orders (auth API) | replay=CSV backtest | verify=連線測試")
    p.add_argument("--symbol",       default="BTCUSDT")
    p.add_argument("--log-dir",      default=str(ROOT / "logs"))
    p.add_argument("--tick-size",    type=float, default=0.1)
    p.add_argument("--poll-seconds", type=float, default=1.0)
    p.add_argument("--kline-limit",  type=int,   default=700)
    p.add_argument("--api-key",    default="",
                   help="Binance API key (overrides config & BINANCE_API_KEY env var)")
    p.add_argument("--api-secret", default="",
                   help="Binance API secret (overrides config & BINANCE_API_SECRET env var)")
    p.add_argument("--strategies", default="",
                   help="Comma-separated strategy lanes to enable. "
                        "E.g. C_PHASE2_EXEC_ALPHA,D_HF2_EXEC_ALPHA  (empty = all)")
    p.add_argument("--csv",          default=str(ROOT / "data_cache" / "BTCUSDT_1m_20251028_20260429.csv"))
    p.add_argument("--replay-sleep", type=float, default=0.0)
    p.add_argument("--start-index",  type=int,   default=700)
    p.add_argument("--max-bars",     type=int,   default=5000)

    p.set_defaults(**cfg_defaults)

    args = p.parse_args()
    if args.mode == "live":
        run_live(args)
    elif args.mode == "real":
        run_real(args)
    elif args.mode == "verify":
        run_verify(args)
    else:
        run_replay(args)


if __name__ == "__main__":
    main()
