# -*- coding: utf-8 -*-
import argparse
import configparser
import hashlib
import hmac
import json
import math
import os
import re
import sys
import time
import types
import urllib.parse
import urllib.request
import urllib.error
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP

import numpy as np
import pandas as pd

import research_path
RESEARCH_DIR = research_path.ensure_on_syspath()
from qr_data import atr, INTERVAL_MS, _get, fetch_funding, attach_funding_oi
from qr_strategies import STRATEGIES
import qr_core

_QR_HAS_DZ = hasattr(qr_core, "held_live_bars") and hasattr(qr_core, "is_weekend_dead_zone_ms")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pnl_reconcile
import pt_guards
import pt_userstream
import pt_wsklines
import pt_rategate
import soxl_b1
import soxl_avg
import listing_short
CONFIG_INI = os.path.join(ROOT, "config.ini")
LOG_DIR = os.path.join(ROOT, "logs")
FAPI = "https://fapi.binance.com"
TAKER, SLIP = 0.0005, 0.0002
PAPER_EQUITY = 10000.0
LEVERAGE = 20
MAX_OPEN = 20
FORCE_HEDGE = True
MAX_RISK_PCT = 0.05


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def _rs(val, step, mode=ROUND_DOWN):
    return Decimal(str(val)).quantize(Decimal(str(step)).normalize(), rounding=mode).normalize()


def _fmt(d):
    return format(Decimal(str(d)).normalize(), "f")


def load_creds():
    key = os.environ.get("BINANCE_API_KEY", "")
    secret = os.environ.get("BINANCE_API_SECRET", "")
    webhook = os.environ.get("DISCORD_WEBHOOK", "")
    if os.path.exists(CONFIG_INI):
        cp = configparser.ConfigParser()
        try:
            cp.read(CONFIG_INI, encoding="utf-8")
            if cp.has_section("binance"):
                key = key or cp.get("binance", "api_key", fallback="")
                secret = secret or cp.get("binance", "api_secret", fallback="")
            if cp.has_section("discord"):
                webhook = webhook or cp.get("discord", "webhook", fallback="")
        except Exception:
            pass
    return key, secret, webhook


def load_accounts():
    key, secret, webhook = load_creds()
    accounts = [{"tag": "main", "key": key, "secret": secret,
                 "webhook": webhook, "risk_scale": 1.0}]
    seen_tags = {"main"}
    seen_keys = {key} if key else set()
    if os.path.exists(CONFIG_INI):
        cp = configparser.ConfigParser()
        try:
            cp.read(CONFIG_INI, encoding="utf-8")
        except Exception:
            return accounts, webhook
        for sec in cp.sections():
            if not sec.startswith("account:"):
                continue
            tag = sec.split(":", 1)[1].strip()
            if not tag or not re.fullmatch(r"[A-Za-z0-9_-]+", tag) or tag.lower() == "main":
                print(f"  [accounts] 區段 [{sec}] tag 非法(限 A-Za-z0-9_-,且不可為 main)→ 跳過")
                continue
            if tag.lower() in seen_tags:
                print(f"  [accounts] [{sec}] tag 重複(不分大小寫;state 檔會互相覆寫)→ 跳過")
                continue
            if not cp.getboolean(sec, "enabled", fallback=True):
                print(f"  [accounts] [{sec}] enabled=false → 跳過")
                continue
            a_key = cp.get(sec, "api_key", fallback="").strip()
            a_secret = cp.get(sec, "api_secret", fallback="").strip()
            if not a_key or not a_secret:
                print(f"  [accounts] [{sec}] 缺 api_key/api_secret → 跳過")
                continue
            if a_key in seen_keys:
                print(f"  [accounts] [{sec}] api_key 與其他帳戶重複(兩個 ctx 打同一帳戶=錯帳)→ 跳過")
                continue
            try:
                a_scale = float(cp.get(sec, "risk_scale", fallback="1.0"))
                if not (a_scale > 0):
                    raise ValueError(a_scale)
            except (TypeError, ValueError):
                print(f"  [accounts] [{sec}] risk_scale 非法 → 跳過(不套 1.0 靜默放行,部位大小是風險決策)")
                continue
            seen_tags.add(tag.lower())
            seen_keys.add(a_key)
            accounts.append({"tag": tag, "key": a_key, "secret": a_secret,
                             "webhook": cp.get(sec, "webhook", fallback="").strip() or webhook,
                             "risk_scale": a_scale})
    return accounts, webhook


def discord_push(webhook, content):
    if not webhook:
        print("[discord] (no webhook, skip):", content)
        return
    try:
        data = json.dumps({"content": content}).encode("utf-8")
        req = urllib.request.Request(webhook, data=data, headers={
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (live_trader bot)"})
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as e:
        print(f"[discord] push failed: {type(e).__name__} {e}")


class RateLimitedError(RuntimeError):
    pass


class Binance:
    def __init__(self, key, secret):
        self.key, self.secret = key, secret
        self.time_offset_ms = 0
        self.clock_offset_ms = 0
        self.autofix_on = False
        self.gate = pt_rategate.RateGate()
        self.rl_cfg = dict(pt_rategate.RL_DEFAULTS)
        self.emit = None

    def _rl_emit(self, obj):
        try:
            if self.emit:
                self.emit(obj)
        except Exception:
            pass

    def _sign(self, params):
        params["timestamp"] = int(time.time() * 1000 + self.time_offset_ms)
        params["recvWindow"] = 5000
        qs = urllib.parse.urlencode(params)
        sig = hmac.new(self.secret.encode(), qs.encode(), hashlib.sha256).hexdigest()
        return qs + "&signature=" + sig

    def _req(self, method, path, params, signed=True, api_key=False):
        url = FAPI + path
        is_write = (method != "GET")
        attempt = 0
        resynced = False
        while True:
            allowed, wait_rem = self.gate.precheck()
            if not allowed:
                self._rl_emit({"type": "rate_gate_banned_skip", "method": method, "path": path,
                               "remaining_s": round(wait_rem, 1)})
                raise RateLimitedError(
                    f"rate-gate cooldown active ({wait_rem:.0f}s left) -> {method} {path} not sent")
            body = self._sign(dict(params)) if signed else urllib.parse.urlencode(params)
            if method == "GET":
                req = urllib.request.Request(url + "?" + body, method="GET")
            else:
                req = urllib.request.Request(url, data=body.encode(), method=method)
            if signed or api_key:
                req.add_header("X-MBX-APIKEY", self.key)
            if method != "GET":
                req.add_header("Content-Type", "application/x-www-form-urlencoded")
            try:
                with urllib.request.urlopen(req, timeout=15) as r:
                    self.gate.note_headers(r.headers)
                    data = json.loads(r.read().decode())
                if not is_write and pt_rategate.throttle_needed(r.headers, self.rl_cfg):
                    self._rl_emit({"type": "rate_gate_throttle", "used_weight": self.gate.last_used_weight})
                    time.sleep(min(float(self.rl_cfg.get("rate_limit_backoff_s", 8.0)), 8.0))
                return data
            except urllib.error.HTTPError as e:
                try:
                    detail = e.read().decode()
                except Exception:
                    detail = ""
                status = pt_rategate.parse_http_status(f"HTTP {e.code}") or e.code
                headers = getattr(e, "headers", None)
                self.gate.note_headers(headers)
                _d = detail.replace(" ", "")
                if (signed and not resynced and self.autofix_on and e.code == 400
                        and ('"code":-1021,' in _d or '"code":-1021}' in _d)):
                    resynced = True
                    if self._resync_signature_clock():
                        continue
                action, wait_s, cooldown_s = pt_rategate.decide_error_action(
                    status, is_write, attempt, headers, self.rl_cfg)
                if action == "COOLDOWN":
                    rem = self.gate.set_cooldown(cooldown_s)
                    self._rl_emit({"type": "rate_gate_cooldown", "method": method, "path": path,
                                   "code": e.code, "cooldown_s": round(rem, 1),
                                   "retry_after": pt_rategate.parse_retry_after(headers)})
                    raise RateLimitedError(
                        f"HTTP {e.code} {method} {path} -> banned, cooldown {rem:.0f}s") from None
                if action == "RETRY":
                    self._rl_emit({"type": "rate_gate_retry", "method": method, "path": path,
                                   "code": e.code, "attempt": attempt + 1, "sleep_s": round(wait_s, 1),
                                   "retry_after": pt_rategate.parse_retry_after(headers)})
                    time.sleep(max(0.0, wait_s))
                    attempt += 1
                    continue
                raise RuntimeError(f"HTTP {e.code} {method} {path} -> {detail}") from None

    def mark_price(self, symbol):
        try:
            d = self._req("GET", "/fapi/v1/premiumIndex", {"symbol": symbol}, signed=False)
            return float(d.get("markPrice", 0) or 0) or None
        except Exception:
            return None

    def mark_prices(self):
        d = self._req("GET", "/fapi/v1/premiumIndex", {}, signed=False)
        rows = d if isinstance(d, list) else [d]
        out = {}
        for r in rows:
            if not isinstance(r, dict) or not r.get("symbol"):
                continue
            try:
                mp = float(r.get("markPrice", 0) or 0)
            except (TypeError, ValueError):
                continue
            if mp > 0:
                out[r["symbol"]] = mp
        return out

    def server_time(self):
        d = self._req("GET", "/fapi/v1/time", {}, signed=False)
        return int(d.get("serverTime", 0))

    def _resync_signature_clock(self):
        try:
            t0 = time.time()
            st = self.server_time()
            t1 = time.time()
        except Exception as ex:
            self._rl_emit({"type": "clock_resync_err", "err": str(ex)[:120]})
            return False
        off = int(st - ((t0 + t1) / 2) * 1000)
        if st <= 0 or abs(off) > MAX_CLOCK_OFFSET_MS:
            self._rl_emit({"type": "clock_resync_rejected", "offset_ms": off,
                           "kept_ms": int(self.time_offset_ms)})
            return False
        prev = int(self.time_offset_ms)
        self.time_offset_ms = off
        self.clock_offset_ms = off
        self._rl_emit({"type": "clock_resync_1021", "offset_ms": off, "prev_ms": prev,
                       "rtt_ms": int((t1 - t0) * 1000)})
        return off != prev

    def query_order(self, symbol, orig_client_id):
        try:
            return self._req("GET", "/fapi/v1/order",
                             {"symbol": symbol, "origClientOrderId": orig_client_id})
        except Exception as e:
            if "-2013" in str(e):
                return None
            raise

    def set_leverage(self, symbol, lev):
        return self._req("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": int(lev)})

    def max_leverage(self, symbol):
        d = self._req("GET", "/fapi/v1/leverageBracket", {"symbol": symbol})
        if isinstance(d, list):
            d = d[0]
        return max(int(b["initialLeverage"]) for b in d["brackets"])

    def hedge_mode(self):
        d = self._req("GET", "/fapi/v1/positionSide/dual", {})
        v = d.get("dualSidePosition") if isinstance(d, dict) else None
        if isinstance(v, str):
            return v.strip().lower() == "true"
        return bool(v)

    def place_market(self, symbol, side, qty, position_side=None, client_id=None):
        p = {"symbol": symbol, "side": side, "type": "MARKET", "quantity": qty}
        if client_id:
            p["newClientOrderId"] = client_id
        if position_side:
            p["positionSide"] = position_side
        else:
            p["reduceOnly"] = "false"
        return self._req("POST", "/fapi/v1/order", p)

    def place_algo(self, **kw):
        kw.setdefault("algoType", "CONDITIONAL")
        return self._req("POST", "/fapi/v1/algoOrder", kw)

    def place_stop(self, symbol, exit_side, trigger_price, position_side=None, qty=None, client_id=None):
        p = dict(symbol=symbol, side=exit_side, type="STOP_MARKET", triggerPrice=trigger_price)
        if client_id:
            p["clientAlgoId"] = client_id
        if position_side:
            p["positionSide"] = position_side; p["quantity"] = qty
        else:
            p["closePosition"] = "true"
        return self.place_algo(**p)

    def place_tp(self, symbol, exit_side, tp_price, position_side=None, qty=None, client_id=None):
        p = {"symbol": symbol, "side": exit_side, "type": "LIMIT",
             "quantity": qty, "price": tp_price, "timeInForce": "GTC"}
        if client_id:
            p["newClientOrderId"] = client_id
        if position_side:
            p["positionSide"] = position_side
        else:
            p["reduceOnly"] = "true"
        return self._req("POST", "/fapi/v1/order", p)

    def close_market(self, symbol, exit_side, qty, position_side=None, client_id=None):
        p = {"symbol": symbol, "side": exit_side, "type": "MARKET", "quantity": qty}
        if client_id:
            p["newClientOrderId"] = client_id
        if position_side:
            p["positionSide"] = position_side
        else:
            p["reduceOnly"] = "true"
        return self._req("POST", "/fapi/v1/order", p)

    def cancel_all(self, symbol):
        return self._req("DELETE", "/fapi/v1/allOpenOrders", {"symbol": symbol})

    def open_orders(self, symbol):
        d = self._req("GET", "/fapi/v1/openOrders", {"symbol": symbol})
        return d if isinstance(d, list) else []

    def cancel_order(self, symbol, orig_client_id):
        return self._req("DELETE", "/fapi/v1/order",
                         {"symbol": symbol, "origClientOrderId": orig_client_id})

    def open_algos(self, symbol, strict=False):
        if strict:
            d = self._req("GET", "/fapi/v1/openAlgoOrders", {"symbol": symbol})
            return d if isinstance(d, list) else d.get("orders", [])
        try:
            d = self._req("GET", "/fapi/v1/openAlgoOrders", {"symbol": symbol})
            return d if isinstance(d, list) else d.get("orders", [])
        except Exception:
            return []

    def cancel_algo(self, algo_id):
        return self._req("DELETE", "/fapi/v1/algoOrder", {"algoId": algo_id})

    def cancel_algos(self, symbol, position_side=None):
        for a in self.open_algos(symbol):
            if not isinstance(a, dict) or not a.get("algoId"):
                continue
            if position_side and (a.get("positionSide") or "").upper() not in (position_side, "BOTH"):
                continue
            try:
                self.cancel_algo(a["algoId"])
            except Exception:
                pass

    def position(self, symbol, position_side=None):
        d = self._req("GET", "/fapi/v2/positionRisk", {"symbol": symbol})
        rows = d if isinstance(d, list) else [d]
        if position_side:
            for r in rows:
                if isinstance(r, dict) and (r.get("positionSide") or "").upper() == position_side:
                    return float(r.get("positionAmt", 0) or 0), float(r.get("entryPrice", 0) or 0)
        row = rows[0] if rows and isinstance(rows[0], dict) else {}
        return float(row.get("positionAmt", 0) or 0), float(row.get("entryPrice", 0) or 0)

    def usdt_balance(self):
        for b in self._req("GET", "/fapi/v2/balance", {}):
            if b.get("asset") == "USDT":
                return float(b.get("availableBalance", b.get("balance", 0)) or 0)
        return 0.0

    def account_equity(self):
        d = self._req("GET", "/fapi/v2/account", {})
        return float(d.get("totalMarginBalance", d.get("totalWalletBalance", 0)) or 0)

    def funding_sum(self, symbol, start_ms, end_ms):
        try:
            rows = self._req("GET", "/fapi/v1/fundingRate",
                             {"symbol": symbol, "startTime": int(start_ms),
                              "endTime": int(end_ms), "limit": 1000}, signed=False)
            return sum(float(r.get("fundingRate", 0) or 0) for r in rows)
        except Exception:
            return 0.0

    def realized_breakdown(self, symbol, start_ms, end_ms):
        try:
            rows = self._req("GET", "/fapi/v1/income",
                             {"symbol": symbol, "startTime": int(start_ms),
                              "endTime": int(end_ms), "limit": 1000})
            if not isinstance(rows, list) or not rows:
                return None
            rp = cm = fd = 0.0
            for r in rows:
                t = r.get("incomeType"); v = float(r.get("income", 0) or 0)
                if t == "REALIZED_PNL": rp += v
                elif t == "COMMISSION": cm += v
                elif t == "FUNDING_FEE": fd += v
            return dict(realized_pnl=rp, commission=cm, funding=fd, total=rp + cm + fd)
        except Exception:
            return None

    def user_trades(self, symbol, start_ms, end_ms):
        try:
            rows = self._req("GET", "/fapi/v1/userTrades",
                             {"symbol": symbol, "startTime": int(start_ms),
                              "endTime": int(end_ms), "limit": 1000})
            return rows if isinstance(rows, list) else None
        except Exception:
            return None

    def realized_by_side(self, symbol, position_side, start_ms, end_ms):
        rows = self.user_trades(symbol, start_ms, end_ms)
        if rows is None:
            return None
        return pnl_reconcile.aggregate_realized_by_side(rows, position_side)

    def transfers_since(self, start_ms):
        rows = self._req("GET", "/fapi/v1/income",
                         {"incomeType": "TRANSFER", "startTime": int(start_ms), "limit": 1000})
        if not isinstance(rows, list):
            raise RuntimeError(f"/fapi/v1/income unexpected response type {type(rows).__name__}")
        return rows


def order_sides(direction):
    return ("BUY", "SELL") if direction == 1 else ("SELL", "BUY")


CLOCK_REPROBE_S = 1800

MAX_CLOCK_OFFSET_MS = 60_000


def _adopt_clock_offset(bx, off, emit, where):
    try:
        off = int(off)
    except (TypeError, ValueError):
        return False
    if abs(off) > MAX_CLOCK_OFFSET_MS:
        emit({"type": "clock_offset_rejected", "where": where, "offset_ms": off,
              "kept_ms": int(getattr(bx, "clock_offset_ms", 0) or 0),
              "max_ms": MAX_CLOCK_OFFSET_MS})
        return False
    bx.clock_offset_ms = off
    return True


def _srv_now_ms(bx):
    return int(time.time() * 1000) + int(getattr(bx, "clock_offset_ms", 0) or 0)


def _refresh_clock_offset(ctx):
    bx, guards = ctx.bx, ctx.guards
    if not (ctx.mode == "real" and bx and guards.get("clock_check")):
        return
    now = time.time()
    last = getattr(ctx, "_clock_probe_ts", None)
    if last is None:
        ctx._clock_probe_ts = now
        return
    if now - last < CLOCK_REPROBE_S:
        return
    ctx._clock_probe_ts = now
    try:
        off = bx.server_time() - int(time.time() * 1000)
    except Exception as e:
        ctx.emit({"type": "clock_probe_err", "err": str(e)[:120]})
        return
    prev = int(getattr(bx, "clock_offset_ms", 0) or 0)
    if not _adopt_clock_offset(bx, off, ctx.emit, "reprobe"):
        return
    if getattr(bx, "autofix_on", False):
        prev_sig = int(getattr(bx, "time_offset_ms", 0) or 0)
        bx.time_offset_ms = int(off)
        if abs(int(off) - prev_sig) >= 500:
            ctx.emit({"type": "clock_autofix_reprobe", "offset_ms": int(off), "prev_ms": prev_sig})
    verdict = pt_guards.clock_decision(off)
    if verdict != "OK" or abs(off - prev) >= 500:
        ctx.emit({"type": "clock_reprobe", "offset_ms": off, "prev_ms": prev, "verdict": verdict})


class StaleOrderError(RuntimeError):
    pass


ENTRY_DEADLINE_S, STOP_DEADLINE_S, TP_DEADLINE_S, TRAIL_DEADLINE_S, CLOSE_DEADLINE_S = 12, 25, 10, 8, 30


def _is_transient(err):
    t = str(err)
    return any(x in t for x in ("-1003", "Too many requests", "HTTP 429", "HTTP 418",
               "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504",
               "timed out", "Timeout", "URLError", "Connection"))


def _retry(fn, what, emit, deadline_s, base=1.5, cap=8.0):
    start = time.time()
    attempt = 0
    while True:
        try:
            return fn()
        except StaleOrderError:
            raise
        except Exception as e:
            if not _is_transient(e):
                raise
            waited = time.time() - start
            if waited >= deadline_s:
                emit({"type": "api_giveup", "what": what, "waited_s": round(waited, 1), "err": str(e)[:160]})
                raise StaleOrderError(f"{what}: API blocked {waited:.0f}s >= {deadline_s}s -> give up")
            attempt += 1
            sleep = min(cap, base * (2 ** (attempt - 1)))
            emit({"type": "api_retry", "what": what, "attempt": attempt, "sleep_s": round(sleep, 1), "err": str(e)[:120]})
            time.sleep(sleep)


def _stop_cid(guards, sid, bar_t, salt):
    if not (guards and guards.get("idempotent_orders") and bar_t is not None):
        return None
    return pt_guards.make_client_id(sid, bar_t, "sl", salt=salt)


def _cancel_bot_orders(bx, symbol, guards, emit=None):
    own_only, _warn = pt_guards.own_orders_mode(guards or {})
    if not own_only:
        return bx.cancel_all(symbol)
    cids = pt_guards.own_open_orders(bx.open_orders(symbol))
    n = 0
    for cid in cids:
        try:
            bx.cancel_order(symbol, cid)
            n += 1
        except Exception as e:
            if pt_guards.is_benign_cancel_err(e):
                continue
            raise
    if emit:
        emit({"type": "cancel_own_orders", "symbol": symbol, "found": len(cids), "cancelled": n})
    return {"cancelled": n}


def _cancel_bot_algos(bx, symbol, guards, position_side=None, emit=None, own_ids=None):
    own_only, _warn = pt_guards.own_orders_mode(guards or {})
    if not own_only:
        return bx.cancel_algos(symbol, position_side)
    algos = bx.open_algos(symbol, strict=True)
    ids = list(pt_guards.own_algo_orders(algos, position_side))
    if own_ids:
        adopted = set(own_ids)
        for a in algos:
            if not isinstance(a, dict) or a.get("algoId") not in adopted:
                continue
            if position_side and (a.get("positionSide") or "").upper() not in (position_side, "BOTH"):
                continue
            if a["algoId"] not in ids:
                ids.append(a["algoId"])
    done = []
    for aid in ids:
        try:
            bx.cancel_algo(aid)
            done.append(aid)
        except Exception as e:
            if pt_guards.is_benign_cancel_err(e):
                done.append(aid)
                continue
            raise
    if emit:
        emit({"type": "cancel_own_algos", "symbol": symbol, "position_side": position_side,
              "cancelled": len(done), "adopted": len(own_ids or [])})
    return done


def _adopt_legacy_algos(bx, st, guards, mode, emit, rec, filt=None):
    own_only, _w = pt_guards.own_orders_mode(guards or {})
    if not (mode == "real" and own_only and bx):
        return
    if rec is None:
        emit({"type": "adopt_skipped", "reason": "startup_reconcile_off"})
        print("  [adopt] startup_reconcile=OFF → 無法確認 symbol 乾淨,不認領舊停損"
              "(舊版 trail 停損將撤不掉→可能疊單;建議開啟 startup_reconcile)")
        return
    dirty = pt_guards.reconcile_dirty_symbols(rec)
    for sid, pos in st.get("pos", {}).items():
        if not isinstance(pos, dict):
            continue
        sym, ps = pos.get("symbol"), pos.get("ps")
        if not sym:
            continue
        if sym in dirty:
            emit({"type": "adopt_skipped", "lane": sid, "symbol": sym, "reason": "symbol_not_clean"})
            print(f"  [adopt] {sym} 對帳不乾淨 → 不認領其無標記條件單(保護可能存在的手動單)")
            continue
        try:
            algos = bx.open_algos(sym, strict=True)
        except Exception as e:
            emit({"type": "adopt_err", "lane": sid, "symbol": sym, "err": str(e)[:120]})
            continue
        tick = (filt or {}).get(sym, (0.0, 0.0, 0.0, 0.0))[2]
        ids, why = pt_guards.adopt_legacy_stop(algos, ps, pos.get("sl"), pos.get("qty"), tick)
        if not ids:
            if why != "no_unlabeled_algo":
                emit({"type": "adopt_skipped", "lane": sid, "symbol": sym, "reason": why})
                print(f"  [adopt] {sid} {sym}/{ps} 有無標記條件單但不符({why})→ 不認領"
                      f"(可能是你手動掛的;bot 舊停損將撤不掉→若 trail 觸發會疊單,請人工確認)")
            continue
        pos["algo_ids"] = sorted(set(list(pos.get("algo_ids") or []) + ids))
        emit({"type": "adopt_legacy_algos", "lane": sid, "symbol": sym,
              "position_side": ps, "algo_ids": pos["algo_ids"], "sl": pos.get("sl")})
        print(f"  [adopt] {sid} {sym}/{ps} 認領 1 張無標記舊停損(trigger≈sl={pos.get('sl')}) → {ids}")


def _trail_2021_action(bx, symbol, guards, direction, new_sl, emit, sid):
    mp = bx.mark_price(symbol)
    act = pt_guards.trail_replace_decision(direction, new_sl, mp, guards.get("trail_2021_policy", "keep_old"))
    if act != "PROCEED":
        emit({"type": "trail_2021", "lane": sid, "symbol": symbol, "action": act,
              "new_sl": new_sl, "mark_price": mp})
    return act


def _probe_order(bx, symbol, cid):
    o = bx.query_order(symbol, cid)
    return o if (isinstance(o, dict) and o.get("status") in ("NEW", "PARTIALLY_FILLED", "FILLED")) else None


def _retry_idem(fn, what, emit, deadline_s, probe, base=1.5, cap=8.0):
    start = time.time()
    attempt = 0
    while True:
        try:
            return fn()
        except StaleOrderError:
            raise
        except Exception as e:
            cls = pt_guards.classify_order_error(e)
            if cls == "HARD":
                raise
            if cls == "AMBIGUOUS" and probe is not None:
                try:
                    found = probe()
                except Exception as pe:
                    found = None
                    emit({"type": "idem_probe_err", "what": what, "err": str(pe)[:120]})
                if found:
                    emit({"type": "idem_confirmed", "what": what, "note": "ambiguous send confirmed on exchange -> no resend"})
                    return found
            waited = time.time() - start
            if waited >= deadline_s:
                emit({"type": "api_giveup", "what": what, "waited_s": round(waited, 1), "err": str(e)[:160]})
                raise StaleOrderError(f"{what}: API blocked {waited:.0f}s >= {deadline_s}s -> give up")
            attempt += 1
            sleep = min(cap, base * (2 ** (attempt - 1)))
            emit({"type": "api_retry", "what": what, "attempt": attempt, "sleep_s": round(sleep, 1), "err": str(e)[:120]})
            time.sleep(sleep)


def _resp_srv_ms(resp):
    if not isinstance(resp, dict):
        return 0
    for k in ("updateTime", "transactTime", "time"):
        try:
            v = int(resp.get(k) or 0)
        except (TypeError, ValueError):
            continue
        if v > 0:
            return v
    return 0


def open_with_bracket(bx, symbol, direction, qty, sl, tp, step, tick, position_side, webhook, emit, sid,
                      guards=None, bar_t=None):
    entry_side, exit_side = order_sides(direction)
    q_str = _fmt(_rs(qty, step, ROUND_DOWN))
    sl_str = _fmt(_rs(sl, tick, ROUND_HALF_UP))
    idem = bool(guards and guards.get("idempotent_orders") and bar_t is not None)
    cid_en = pt_guards.make_client_id(sid, bar_t, "en") if idem else None
    cid_sl = pt_guards.make_client_id(sid, bar_t, "sl") if idem else None
    cid_tp = pt_guards.make_client_id(sid, bar_t, "tp") if idem else None
    cid_cl = pt_guards.make_client_id(sid, bar_t, "cl") if idem else None
    probe_en = (lambda: _probe_order(bx, symbol, cid_en)) if idem else None
    probe_sl = (lambda: any((a.get("clientAlgoId") == cid_sl) for a in bx.open_algos(symbol))) if idem else None
    r_en = None
    try:
        if idem:
            r_en = _retry_idem(lambda: bx.place_market(symbol, entry_side, q_str, position_side, client_id=cid_en),
                               "entry", emit, ENTRY_DEADLINE_S, probe_en)
        else:
            r_en = _retry(lambda: bx.place_market(symbol, entry_side, q_str, position_side),
                          "entry", emit, ENTRY_DEADLINE_S)
    except StaleOrderError:
        if idem:
            try:
                r_en = probe_en()
                if r_en:
                    emit({"type": "idem_late_fill", "lane": sid, "symbol": symbol})
                else:
                    raise
            except StaleOrderError:
                raise
            except Exception:
                raise StaleOrderError("entry probe failed after deadline")
        else:
            raise
    try:
        if idem:
            _retry_idem(lambda: bx.place_stop(symbol, exit_side, sl_str, position_side, q_str, client_id=cid_sl),
                        "stop", emit, STOP_DEADLINE_S, probe_sl)
        else:
            _retry(lambda: bx.place_stop(symbol, exit_side, sl_str, position_side, q_str),
                   "stop", emit, STOP_DEADLINE_S)
    except Exception as e:
        _ec_ok = True
        try:
            if idem:
                _retry_idem(lambda: bx.close_market(symbol, exit_side, q_str, position_side, client_id=cid_cl),
                            "emergency_close", emit, CLOSE_DEADLINE_S, (lambda: _probe_order(bx, symbol, cid_cl)))
            else:
                _retry(lambda: bx.close_market(symbol, exit_side, q_str, position_side),
                       "emergency_close", emit, CLOSE_DEADLINE_S)
        except Exception as _ec:
            _ec_ok = False
            emit({"type": "emergency_close_err", "lane": sid, "symbol": symbol, "err": str(_ec)[:200]})
        try:
            _retry(lambda: _cancel_bot_orders(bx, symbol, guards, emit), "cancel_all", emit, TRAIL_DEADLINE_S)
        except Exception:
            pass
        emit({"type": "naked_abort", "lane": sid, "symbol": symbol, "err": str(e)})
        if _ec_ok:
            discord_push(webhook, f"⚠️ {symbol} 停損下單失敗→已緊急平倉避免裸倉:{e}")
            raise RuntimeError(f"stop failed, position closed: {e}")
        discord_push(webhook, f"🆘 {symbol} 停損下單失敗,緊急平倉也失敗 → 目前可能是沒有停損的裸倉,"
                              f"請立刻到幣安手動處理:{e}")
        raise RuntimeError(f"stop failed AND emergency close failed (possibly naked): {e}")
    if tp is not None:
        try:
            if idem:
                _retry_idem(lambda: bx.place_tp(symbol, exit_side, _fmt(_rs(tp, tick, ROUND_HALF_UP)), position_side, q_str, client_id=cid_tp),
                            "tp", emit, TP_DEADLINE_S, (lambda: _probe_order(bx, symbol, cid_tp)))
            else:
                _retry(lambda: bx.place_tp(symbol, exit_side, _fmt(_rs(tp, tick, ROUND_HALF_UP)), position_side, q_str),
                       "tp", emit, TP_DEADLINE_S)
        except Exception as e:
            discord_push(webhook, f"⚠️ {symbol} 停利下單失敗(停損已就位,可手動補):{e}")
    return {"entry_srv_ms": _resp_srv_ms(r_en)}


_PUBLIC_GATE = pt_rategate.RateGate()
_PUBLIC_RL_CFG = dict(pt_rategate.RL_DEFAULTS)
_PUBLIC_EMIT = None


def _public_get(url, params):
    qs = urllib.parse.urlencode(params)
    full = url + ("?" + qs if qs else "")
    attempt = 0
    while True:
        allowed, wait_rem = _PUBLIC_GATE.precheck()
        if not allowed:
            if _PUBLIC_EMIT:
                _PUBLIC_EMIT({"type": "rate_gate_banned_skip", "method": "GET", "path": url,
                              "remaining_s": round(wait_rem, 1)})
            raise RateLimitedError(f"rate-gate cooldown active ({wait_rem:.0f}s left) -> GET {url} not sent")
        try:
            req = urllib.request.Request(full, method="GET")
            with urllib.request.urlopen(req, timeout=15) as r:
                _PUBLIC_GATE.note_headers(r.headers)
                data = json.loads(r.read().decode())
            if pt_rategate.throttle_needed(r.headers, _PUBLIC_RL_CFG):
                if _PUBLIC_EMIT:
                    _PUBLIC_EMIT({"type": "rate_gate_throttle", "used_weight": _PUBLIC_GATE.last_used_weight})
                time.sleep(min(float(_PUBLIC_RL_CFG.get("rate_limit_backoff_s", 8.0)), 8.0))
            return data
        except urllib.error.HTTPError as e:
            headers = getattr(e, "headers", None)
            _PUBLIC_GATE.note_headers(headers)
            status = pt_rategate.parse_http_status(f"HTTP {e.code}") or e.code
            action, wait_s, cooldown_s = pt_rategate.decide_error_action(
                status, False, attempt, headers, _PUBLIC_RL_CFG)
            if action == "COOLDOWN":
                rem = _PUBLIC_GATE.set_cooldown(cooldown_s)
                if _PUBLIC_EMIT:
                    _PUBLIC_EMIT({"type": "rate_gate_cooldown", "method": "GET", "path": url,
                                  "code": e.code, "cooldown_s": round(rem, 1),
                                  "retry_after": pt_rategate.parse_retry_after(headers)})
                raise RateLimitedError(f"HTTP {e.code} GET {url} -> banned, cooldown {rem:.0f}s") from None
            if action == "RETRY":
                if _PUBLIC_EMIT:
                    _PUBLIC_EMIT({"type": "rate_gate_retry", "method": "GET", "path": url,
                                  "code": e.code, "attempt": attempt + 1, "sleep_s": round(wait_s, 1)})
                time.sleep(max(0.0, wait_s))
                attempt += 1
                continue
            try:
                detail = e.read().decode()
            except Exception:
                detail = ""
            raise RuntimeError(f"HTTP {e.code} GET {url} -> {detail}") from None


def fetch_klines(symbol, interval, limit=400):
    d = _public_get(f"{FAPI}/fapi/v1/klines", {"symbol": symbol, "interval": interval, "limit": limit})
    df = pd.DataFrame(d, columns=["open_time", "open", "high", "low", "close", "volume",
                                  "close_time", "qv", "n", "tb", "tq", "ig"])
    df = df[["open_time", "open", "high", "low", "close", "volume", "close_time"]].copy()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    return df


FUNDING_STRATS = {"funding_trend", "funding_fade"}
FUNDING_FRESH_H = 9
FUNDING_FAIL_EMIT_N = 3
_FUNDING_FAIL_DEDUP_S = 30.0
_funding_fail_cnt = {}


def _funding_fail(symbol, reason, emit):
    now = time.monotonic()
    cnt, last = _funding_fail_cnt.get(symbol, (0, 0.0))
    if now - last < _FUNDING_FAIL_DEDUP_S:
        return
    cnt += 1
    _funding_fail_cnt[symbol] = (cnt, now)
    print("[%s] funding unavailable (%s), consecutive=%d" % (symbol, reason, cnt))
    if cnt == FUNDING_FAIL_EMIT_N and emit:
        emit({"type": "funding_consecutive_fail", "symbol": symbol,
              "consecutive": cnt, "reason": reason})


def _nan_funding(df):
    out = df.copy()
    out["funding"] = np.nan
    return out


def _funding_cache_read(symbol):
    try:
        f = pd.read_csv(os.path.join(ROOT, "data_cache", f"fund_{symbol}_30d.csv"))
        if len(f):
            return f["fundingTime"].values.astype("int64"), f["fundingRate"].values.astype(float)
    except Exception:
        pass
    return None, None


def attach_funding(df, symbol, emit=None):
    try:
        ft, fr = fetch_funding(symbol, 30, os.path.join(ROOT, "data_cache"),
                               getter=_public_get, fresh_hours=8)
    except Exception as e:
        _funding_fail(symbol, type(e).__name__, emit)
        ft, fr = _funding_cache_read(symbol)
        if ft is None:
            return _nan_funding(df)
        return _attach_if_fresh(df, symbol, ft, fr, emit, count_fail=False)
    return _attach_if_fresh(df, symbol, ft, fr, emit, count_fail=True)


def _attach_if_fresh(df, symbol, ft, fr, emit, count_fail):
    if ft is None or len(ft) == 0:
        if count_fail:
            _funding_fail(symbol, "empty", emit)
        return _nan_funding(df)
    age_h = (time.time() * 1000 - int(ft[-1])) / 3_600_000
    if age_h > FUNDING_FRESH_H:
        if count_fail:
            _funding_fail(symbol, "stale_%.0fh" % age_h, emit)
        return _nan_funding(df)
    if count_fail:
        _funding_fail_cnt[symbol] = (0, 0.0)
    return attach_funding_oi(df, ft, fr, None)


def paper_funding_sum(symbol, start_ms, end_ms):
    rows = _public_get(f"{FAPI}/fapi/v1/fundingRate",
                       {"symbol": symbol, "startTime": int(start_ms),
                        "endTime": int(end_ms), "limit": 1000})
    return sum(float(r.get("fundingRate", 0) or 0) for r in rows)


def signal_for(spec, df):
    return qr_core.signal_latest(spec, df)


def stop_tp(direction, entry, atr_v, atr_mult, rr):
    if direction == 1:
        return entry - atr_mult * atr_v, entry + rr * atr_mult * atr_v
    return entry + atr_mult * atr_v, entry - rr * atr_mult * atr_v


def size_qty(equity, entry, sl, risk_pct, step, min_qty, min_notional, leverage):
    return qr_core.size_qty(equity, entry, sl, risk_pct, step, min_qty, min_notional, leverage)


def symbol_filters():
    out = {}
    try:
        info = _public_get(f"{FAPI}/fapi/v1/exchangeInfo", {})
        for s in info.get("symbols", []):
            step = min_qty = tick = 0.0
            min_notional = 0.0
            for f in s.get("filters", []):
                ft = f.get("filterType")
                if ft == "LOT_SIZE":
                    step = float(f["stepSize"]); min_qty = float(f["minQty"])
                elif ft == "PRICE_FILTER":
                    tick = float(f["tickSize"])
                elif ft in ("MIN_NOTIONAL", "NOTIONAL"):
                    min_notional = float(f.get("notional", f.get("minNotional", 0)) or 0)
            out[s["symbol"]] = (step, min_qty, tick, min_notional)
    except Exception as e:
        print(f"[filters] fetch failed: {e}")
    return out


def round_tick(x, tick):
    return round(round(x / tick) * tick, 8) if tick > 0 else round(x, 6)


def load_state(path):
    if os.path.exists(path):
        try:
            return json.load(open(path, encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_state(path, st):
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)
    for k in range(10):
        try:
            return os.replace(path + ".tmp", path)
        except PermissionError:
            if k == 9:
                raise
            time.sleep(0.2)


def _md5_file(path):
    try:
        return hashlib.md5(open(path, "rb").read()).hexdigest()
    except Exception:
        return None


def _load_config_and_lanes(specs, mode=None):
    guards, guard_warns = pt_guards.load_guards(os.path.join(HERE, "guards.json"))
    if pt_guards.us_holiday_calendar_stale(datetime.now(timezone.utc), guards):
        _hs = (f"us_holiday_no_new=ON 但 {datetime.now(timezone.utc).year} 不在硬編假日表 "
               f"{sorted(pt_guards.US_HOLIDAY_YEARS)} → 假日守門已失效(fail-open),請更新 pt_guards.US_MARKET_HOLIDAYS")
        print(f"  [guards] {_hs}")
        guard_warns = list(guard_warns) + [f"us_holiday: {_hs}"]

    if guards.get("extra_lanes"):
        _ex_specs, _ex_warns = pt_guards.load_extra_lane_specs(
            os.path.join(HERE, "extra_lanes.json"), assert_spec_keys=qr_core.assert_spec_keys)
        for _w in _ex_warns:
            print(f"  [extra_lanes] {_w}")
            guard_warns = list(guard_warns) + [f"extra_lanes: {_w}"]
        specs, _added, guard_warns = _merge_lanes(specs, _ex_specs, "extra_lanes", guard_warns)
        if _added:
            print(f"  [extra_lanes] loaded {len(_added)} extra lane(s): {', '.join(_added)}")

    _res_on = bool(guards.get("research_lanes")) or (
        bool(guards.get("research_lanes_paper")) and mode == "paper")
    if _res_on:
        _res_specs, _res_warns = pt_guards.load_research_lane_specs(
            os.path.join(HERE, "research_lanes.json"), assert_spec_keys=qr_core.assert_spec_keys)
        for _w in _res_warns:
            print(f"  [research_lanes] {_w}")
            guard_warns = list(guard_warns) + [f"research_lanes: {_w}"]
        specs, _added, guard_warns = _merge_lanes(specs, _res_specs, "research_lanes", guard_warns)
        if _added:
            print(f"  [research_lanes] loaded {len(_added)} research lane(s): {', '.join(_added)}")

    weekend_lane_ids = set()
    if guards.get("weekend_crypto_lanes"):
        _wknd_specs, _wknd_warns = pt_guards.load_weekend_lane_specs(
            os.path.join(HERE, "weekend_lanes.json"), assert_spec_keys=qr_core.assert_spec_keys)
        for _w in _wknd_warns:
            print(f"  [weekend_lanes] {_w}")
            guard_warns = list(guard_warns) + [f"weekend_lanes: {_w}"]
        specs, _added, guard_warns = _merge_lanes(specs, _wknd_specs, "weekend_lanes", guard_warns)
        weekend_lane_ids.update(_added)
        if _added:
            print(f"  [weekend_lanes] loaded {len(_added)} weekend-only lane(s): {', '.join(_added)}")
    return specs, guards, guard_warns, weekend_lane_ids


def _merge_lanes(specs, new_specs, tag, guard_warns):
    merged, added, warns = pt_guards.merge_additive_specs(specs, new_specs, tag)
    for _w in warns:
        print(f"  {_w}")
    return merged, added, (list(guard_warns) + list(warns))


EQUITY_FRESH_S = 180.0


def _iso_age_s(iso_ts):
    if not iso_ts:
        return None
    try:
        t = datetime.fromisoformat(iso_ts)
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return round((datetime.now(timezone.utc) - t).total_seconds(), 1)
    except Exception:
        return None


def _stamp_equity(st, value, src):
    st["equity"] = value
    st["equity_ts"] = now_iso()
    st["equity_src"] = src
    return value


def _init_equity_baseline(bx, st, mode, emit, webhook):
    if mode == "real":
        try:
            cur_eq = bx.account_equity()
            st["start_equity"] = cur_eq
            _stamp_equity(st, cur_eq, "api")
        except RateLimitedError as e:
            wait_s = bx.gate.remaining_ban_s()
            print(f"  [rate-gate] 開機時 IP 正被限流冷卻({wait_s:.0f}s)→ 等待後重讀權益,不崩:{e}")
            emit({"type": "rate_gate_startup_wait", "remaining_s": round(wait_s, 1)})
            discord_push(webhook, f"⏳ 開機遇 Binance 限流冷卻({wait_s:.0f}s)→ 等待中,不下單")
            if wait_s > 0:
                time.sleep(min(wait_s + 1.0, 3600.0))
            try:
                cur_eq = bx.account_equity()
                st["start_equity"] = cur_eq
                _stamp_equity(st, cur_eq, "api")
            except Exception as e2:
                emit({"type": "rate_gate_startup_degraded", "err": str(e2)[:160]})
                print(f"  [rate-gate] 冷卻後仍讀不到權益 → 沿用既有 state 續跑(不 re-baseline):{str(e2)[:120]}")
                st.setdefault("start_equity", PAPER_EQUITY)
                st.setdefault("equity", st["start_equity"])
    else:
        st.setdefault("start_equity", PAPER_EQUITY)
        st.setdefault("equity", st["start_equity"])
        st.setdefault("realized_equity", st["equity"])
    st.setdefault("pos", {})
    st.setdefault("stats", {})


def _startup_clock_check(bx, guards, mode, emit, webhook):
    if not (mode == "real" and guards.get("clock_check")):
        return
    bx.autofix_on = bool(guards.get("clock_autofix"))
    try:
        off = bx.server_time() - int(time.time() * 1000)
        verdict = pt_guards.clock_decision(off)
        emit({"type": "clock_check", "offset_ms": off, "verdict": verdict})
        if verdict != "OK":
            discord_push(webhook, f"⏰ 本機時鐘與交易所偏移 {off:+d}ms({verdict})— 簽章可能 -1021;"
                                  + ("已自動校正簽章時戳" if guards.get("clock_autofix") else "建議校時或開 clock_autofix"))
        _adopt_clock_offset(bx, off, emit, "startup")
        if guards.get("clock_autofix"):
            bx.time_offset_ms = off
    except Exception as e:
        emit({"type": "clock_check_err", "err": str(e)[:160]})


def _startup_reconcile(bx, st, specs, guards, mode, emit, webhook):
    if not (mode == "real" and guards.get("startup_reconcile")):
        return None
    try:
        rows = bx._req("GET", "/fapi/v2/positionRisk", {})
        live_rows = [r for r in rows if isinstance(r, dict) and abs(float(r.get("positionAmt", 0) or 0)) > 0]
        _ls_view = listing_short.reconcile_view(st) if _ls_active(guards, mode, st) else {}
        _rsyms = {s["symbol"] for s in specs}
        if _ls_view:
            _rsyms = _rsyms | {v["symbol"] for v in _ls_view.values()}
        algo_map = {sym: bx.open_algos(sym) for sym in _rsyms}
        _b1_view = soxl_b1.reconcile_view(st) if _b1_active(guards, mode, st) else {}
        if _b1_view:
            if soxl_b1.SYM in algo_map:
                _mine = soxl_b1.own_client_ids(st)
                algo_map[soxl_b1.SYM] = [a for a in algo_map[soxl_b1.SYM] if a.get("clientAlgoId") not in _mine]
            _ls_view = {**_ls_view, **_b1_view}
        if _avg_active(guards, mode, st):
            _avg_view = soxl_avg.reconcile_view(st)
            if soxl_avg.SYM in algo_map:
                _mine = soxl_avg.own_client_ids(st)
                algo_map[soxl_avg.SYM] = [a for a in algo_map[soxl_avg.SYM] if a.get("clientAlgoId") not in _mine]
            if _avg_view:
                _ls_view = {**_ls_view, **_avg_view}
        rec = pt_guards.reconcile_positions({**st.get("pos", {}), **_ls_view} if _ls_view else st.get("pos", {}),
                                            live_rows, algo_map)
        emit({"type": "startup_reconcile", **rec})
        if not rec["clean"]:
            msg = []
            if rec["untracked_positions"]:
                msg.append("交易所有倉但 state 未追蹤:" + ", ".join(
                    f"{u['symbol']}/{u['positionSide']} qty={u['qty']}" for u in rec["untracked_positions"]))
            if rec["qty_mismatch"]:
                msg.append("數量不符:" + ", ".join(
                    f"{m['symbol']}/{m['positionSide']} state={m['state_qty']} exch={m['exchange_qty']}" for m in rec["qty_mismatch"]))
            if rec["orphan_algos"]:
                msg.append("無倉卻掛條件單:" + ", ".join(
                    f"{o['symbol']}#{o['algoId']}" for o in rec["orphan_algos"]))
            discord_push(webhook, "🧾 啟動對帳(P0-4):" + ";".join(msg) + " — 未追蹤倉位請人工處理(bot 不自動接管/平倉)")
            if guards.get("reconcile_cancel_orphan_algos"):
                for o in rec["orphan_algos"]:
                    try:
                        bx.cancel_algo(o["algoId"])
                        emit({"type": "orphan_algo_cancelled", **o})
                    except Exception as e:
                        emit({"type": "orphan_algo_cancel_err", **o, "err": str(e)[:120]})
        else:
            print("  [reconcile] clean (exchange == state)")
        return rec
    except Exception as e:
        emit({"type": "startup_reconcile_err", "err": str(e)[:160]})
        discord_push(webhook, f"🧾 啟動對帳失敗(alert-only):{str(e)[:120]}")
        return None


def _detect_hedge_mode(bx, mode, emit):
    hedge = bool(FORCE_HEDGE) if FORCE_HEDGE is not None else False
    if mode != "real":
        return hedge
    if FORCE_HEDGE is not None:
        print(f"  hedge_mode = {hedge} (forced via FORCE_HEDGE)")
        return hedge
    try:
        hedge = bx.hedge_mode()
        print(f"  hedge_mode = {hedge} (auto-detected)")
    except Exception as e:
        emit({"type": "hedge_warn", "err": str(e)})
        print(f"  [hedge] 偵測失敗 -> {e};用預設 {hedge}。帳戶是雙向就把 FORCE_HEDGE 設成 True")
    return hedge


def _read_actual_leverage(bx, sym):
    rows = bx._req("GET", "/fapi/v2/positionRisk", {"symbol": sym})
    if isinstance(rows, list) and rows:
        return int(rows[0].get("leverage", 0)) or None
    return None


def _setup_leverage(bx, specs, mode, emit):
    lev_map = {}
    if mode != "real":
        return lev_map
    for sym in sorted({s["symbol"] for s in specs}):
        use, src = LEVERAGE, "FALLBACK — bracket fetch failed!"
        try:
            use = bx.max_leverage(sym); src = "exchange max"
        except Exception as e:
            emit({"type": "lev_bracket_warn", "symbol": sym, "err": str(e)})
            print(f"  [lev] {sym} max_leverage FAILED -> {type(e).__name__}: {str(e)[:160]}")
        try:
            bx.set_leverage(sym, use)
        except Exception as e:
            emit({"type": "lev_warn", "symbol": sym, "err": str(e)})
            print(f"  [lev] {sym} set_leverage({use}) FAILED -> {str(e)[:160]}")
            try:
                actual = _read_actual_leverage(bx, sym)
                if actual and actual != use:
                    emit({"type": "lev_capped", "symbol": sym,
                          "requested": use, "actual": actual})
                    print(f"  [lev] {sym} 實際槓桿={actual}x (請求={use}x) — 子帳戶上限?",
                          flush=True)
                    use = actual
            except Exception:
                pass
        lev_map[sym] = use
        print(f"  leverage {sym} = {use}x ({src})")
    return lev_map


def _start_userstream(bx, guards, mode, emit, webhook):
    ustream = None
    if mode == "real" and guards.get("userstream"):
        try:
            ustream = pt_userstream.UserStream(bx, emit)
            ustream.start()
            print("  [userstream] connected (event-assisted close detection; polling fallback stays)")
        except Exception as e:
            ustream = None
            emit({"type": "userstream_unavailable", "err": str(e)[:160]})
            discord_push(webhook, f"📡 userstream 不可用(降級純輪詢,行為同旗標 OFF):{str(e)[:120]}")
    return ustream


def _start_wsklines(specs, guards, emit, webhook):
    wsk = None
    if guards.get("kline_source") == "ws":
        try:
            _ws_pairs = sorted({(s["symbol"], s["timeframe"]) for s in specs})
            wsk = pt_wsklines.WSKlineManager(_ws_pairs, fetch_klines, emit=emit, maxlen=400)
            wsk.start()
            print(f"  [wsk] websocket K 線來源啟用({len(_ws_pairs)} 組)— REST fallback 保留")
            emit({"type": "wsk_enabled", "pairs": len(_ws_pairs)})
            discord_push(webhook, f"📶 WS K 線來源啟用({len(_ws_pairs)} 組;REST 為 fallback)")
        except Exception as e:
            wsk = None
            emit({"type": "wsk_unavailable", "err": str(e)[:160]})
            print(f"  [wsk] 啟用失敗 → 退回 REST K 線(行為同 kline_source=rest):{str(e)[:160]}")
            discord_push(webhook, f"📶 WS K 線不可用(降級 REST,行為同 rest):{str(e)[:120]}")
    return wsk


def _make_klines_for(wsk, emit):
    def klines_for(sym, tf, limit=400):
        if wsk is not None:
            try:
                wdf = wsk.get_klines_df(sym, tf, limit)
                if wdf is not None and len(wdf) >= 2:
                    return wdf
            except Exception as e:
                emit({"type": "wsk_get_err", "symbol": sym, "interval": tf, "err": str(e)[:120]})
        return fetch_klines(sym, tf, limit)
    return klines_for


def _case_variant_of(lanes, base):
    if not isinstance(base, str):
        return None
    for lid in lanes:
        if isinstance(lid, str) and lid.lower() == base.lower():
            return lid
    return None


def _adopt_case_variant(ctx, key, base, champ):
    st, emit, webhook = ctx.st, ctx.emit, ctx.webhook
    if key.endswith("_lastbar"):
        v = st["pos"].pop(key)
        ck = f"{champ}_lastbar"
        if ck not in st["pos"]:
            st["pos"][ck] = v
            print(f"  [cleanup] rekeyed marker {key} -> {ck} (case variant)")
        else:
            print(f"  [cleanup] dropped stale marker {key} (case variant of {champ})")
        return
    v = st["pos"].get(key)
    if not isinstance(v, dict):
        st["pos"].pop(key, None)
        print(f"  [cleanup] dropped stale marker {key} (case variant of {champ})")
        return
    ev = {"type": "cleanup_case_variant", "from": key, "to": champ,
          "symbol": v.get("symbol"), "ps": v.get("ps"), "qty": v.get("qty")}
    if not isinstance(st["pos"].get(champ), dict):
        st["pos"][champ] = st["pos"].pop(key)
        emit(dict(ev, action="adopted"))
        print(f"  [cleanup] rekeyed position {key} -> {champ} (case variant; exchange untouched)")
        discord_push(webhook, f"🔤 lane 大小寫變體 {key} 的持倉已改鍵到現役 {champ}"
                              f"(同 symbol 同策略,由 {champ} 接手管理;未動交易所)")
    else:
        emit(dict(ev, action="kept"))
        print(f"  [cleanup] KEPT position {key}: case variant of {champ} which also holds -> manual action needed")
        discord_push(webhook, f"⚠️ lane 大小寫變體 {key} 與現役 {champ} 都有持倉(交易所端是同一顆合併部位)"
                              f"→ 不自動平倉、保留於 state;請人工處理:平掉變體那份或改鍵合併")


def _cleanup_stale_state(ctx):
    st, lanes, mode, bx = ctx.st, ctx.lanes, ctx.mode, ctx.bx
    filt, emit, webhook, guards = ctx.filt, ctx.emit, ctx.webhook, ctx.guards
    for key in list(st.get("pos", {}).keys()):
        base = key[:-8] if key.endswith("_lastbar") else key
        if base in lanes:
            continue
        champ = _case_variant_of(lanes, base)
        if champ is not None:
            _adopt_case_variant(ctx, key, base, champ)
            continue
        v = st["pos"].pop(key)
        if not isinstance(v, dict):
            print(f"  [cleanup] dropped stale marker {key}")
            continue
        sym0, ps0 = v.get("symbol"), v.get("ps")
        if mode == "real" and bx and sym0:
            try:
                amt, _ = bx.position(sym0, ps0)
                if abs(amt) > 0:
                    ex = "SELL" if v.get("dir") == 1 else "BUY"
                    stp = filt.get(sym0, (0.001, 0, 0, 0))[0] or 0.001
                    try:
                        _cancel_bot_orders(bx, sym0, guards, emit)
                        _cancel_bot_algos(bx, sym0, guards, ps0, emit, v.get("algo_ids"))
                    except Exception:
                        pass
                    _retry(lambda: bx.close_market(sym0, ex, _fmt(_rs(abs(amt), stp, ROUND_DOWN)), ps0),
                           "orphan_close", emit, CLOSE_DEADLINE_S)
                    discord_push(webhook, f"🧹 清理舊組合殘留持倉:{sym0} {ps0} 已市價平倉")
                    print(f"  [cleanup] closed orphan position {key} ({sym0} {ps0})")
                else:
                    print(f"  [cleanup] dropped stale entry {key} (exchange flat)")
            except Exception as e:
                print(f"  [cleanup] {key} check failed -> {str(e)[:120]}")
        else:
            print(f"  [cleanup] dropped stale entry {key}")


def _bootstrap(specs, mode, webhook, key, secret, portfolio_path, acct_tag="", risk_scale=1.0, shared=None):
    _seg = f"_{acct_tag}" if acct_tag else ""
    state_path = os.path.join(LOG_DIR, f"live_{mode}{_seg}_state.json")
    log_path = os.path.join(LOG_DIR, f"live_{mode}{_seg}_log.jsonl")
    hb_path = os.path.join(LOG_DIR, f"live_{mode}{_seg}_heartbeat.json")
    st = load_state(state_path)

    specs, guards, guard_warns, weekend_lane_ids = _load_config_and_lanes(specs, mode=mode)

    if mode == "paper":
        if not guards.get("paper_push", False):
            webhook = ""
        elif guards.get("paper_webhook"):
            webhook = guards["paper_webhook"]

    filt = shared.filt if shared is not None else symbol_filters()
    bx = Binance(key, secret) if mode == "real" else None

    if filt:
        bad = [s for s in specs if s["symbol"] not in filt]
        for s in bad:
            m = f"跳過 {s['id']}: {s['symbol']} 不在 Binance USDⓈ-M 永續清單,無法交易,已剔除"
            print(m); discord_push(webhook, m)
        specs = [s for s in specs if s["symbol"] in filt]

    _dd14_warns = []
    def _dd14_emit(obj):
        _dd14_warns.append(obj)
    validate_champion_specs(specs, _dd14_emit, guards=guards, weekend_lane_ids=weekend_lane_ids)
    for w in _dd14_warns:
        print(f"  [champion] ⚠ {w.get('check')}: {w.get('err', '')} {w.get('lane', '')}"[:200])

    def emit(obj):
        os.makedirs(LOG_DIR, exist_ok=True)
        try:
            if guards.get("log_rotate_mb") and os.path.exists(log_path) and \
                    pt_guards.should_rotate(os.path.getsize(log_path), guards["log_rotate_mb"]):
                os.replace(log_path, pt_guards.rotated_name(log_path))
        except Exception:
            pass
        open(log_path, "a", encoding="utf-8").write(
            json.dumps({"ts": now_iso(), **obj}, ensure_ascii=False) + "\n")

    _rl_cfg = {k: guards.get(k, pt_rategate.RL_DEFAULTS[k]) for k in pt_rategate.RL_DEFAULTS}
    if not acct_tag:
        global _PUBLIC_RL_CFG, _PUBLIC_EMIT
        _PUBLIC_RL_CFG = _rl_cfg
        _PUBLIC_EMIT = emit
    if bx is not None:
        bx.rl_cfg = _rl_cfg
        bx.emit = emit
        bx.gate = _PUBLIC_GATE

    for w in _dd14_warns:
        emit(w)
    if _dd14_warns:
        discord_push(webhook, f"⚠️ Champion spec 啟動驗證:{len(_dd14_warns)} 項告警(見 log)")

    _gflags = pt_guards.enabled_flags(guards)
    for w in guard_warns:
        print(f"  [guards] {w}")
        emit({"type": "guards_warn", "warn": w})
    if _gflags:
        print(f"  [guards] ENABLED: {', '.join(_gflags)}")
        emit({"type": "guards_enabled", "flags": _gflags})
        discord_push(webhook, "🛡️ guards 啟用:" + ", ".join(_gflags))

    if mode == "real" and guards.get("soxl_avg") and guards.get("soxl_b1"):
        _mx = "soxl_avg 與 soxl_b1 同時為 true:兩個模組都不開新倉(既有部位照常管理到結束)。請只留一個後重啟"
        emit({"type": "config_error", "err": _mx})
        print(f"  [guards] 🛑 {_mx}")
        discord_push(webhook, f"🛑 設定衝突:{_mx}")

    _own_only, _own_warn = pt_guards.own_orders_mode(guards)
    if _own_warn:
        emit({"type": "config_error", "err": _own_warn})
        print(f"  [guards] 🛑 {_own_warn}")
        discord_push(webhook, f"🛑 設定衝突:{_own_warn}")
        if mode == "real":
            print("  [guards] real 模式拒絕啟動(fail-closed)。請修正 guards.json 後重啟。")
            sys.exit(1)

    try:
        _ets = float(guards.get("err_throttle_s") or 0)
    except (TypeError, ValueError):
        _ets = 0.0
    err_throttle = pt_guards.ErrThrottle(_ets) if _ets > 0 else None
    slip_map = _load_paper_slip_table(guards, mode, emit)

    _n = 0
    while True:
        try:
            _init_equity_baseline(bx, st, mode, emit, webhook)
            break
        except Exception as _e:
            _n += 1
            _held = (st.get("b1") or {}).get("day") or (mode == "real" and soxl_avg.holding(st))
            if not (_b1_active(guards, mode, st) or _avg_active(guards, mode, st)) or _n >= 12 and not _held:
                raise
            print(f"  [equity] 開機讀帳戶失敗(第 {_n} 次),10 秒後重試:{type(_e).__name__}: {str(_e)[:120]}")
            if _n == 1:
                _startup_clock_check(bx, guards, mode, emit, webhook)
            elif _n == 12:
                discord_push(webhook, ("[SOXL B1]" if _b1_active(guards, mode, st) else "[SOXL AVG]")
                             + " ⚠️ 重新啟動後一直讀不到帳戶,還有掛單或部位沒人管,持續重試中,請檢查網路")
            time.sleep(10)
    _startup_clock_check(bx, guards, mode, emit, webhook)
    _rec = _startup_reconcile(bx, st, specs, guards, mode, emit, webhook)
    _adopt_legacy_algos(bx, st, guards, mode, emit, _rec, filt)

    if guards.get("reserve_untracked_symbols") and _rec is None and mode == "real":
        _rw = "reserve_untracked_symbols=ON 但 startup_reconcile 沒跑(或失敗)→ 無從得知哪些 symbol 有他人部位,僅套用明列清單"
        print(f"  [reserved] {_rw}")
        emit({"type": "guards_warn", "warn": _rw})
    reserved_sides = pt_guards.resolve_reserved_sides(guards, _rec)
    reserved_symbols = set(reserved_sides)
    if reserved_sides:
        _rtxt = "; ".join(f"{s}:{'/'.join(sorted(v))}" for s, v in sorted(reserved_sides.items()))
        print(f"  [reserved] 停止進場的 (symbol,方向):{_rtxt}(對側與既有部位不受影響)")
        emit({"type": "reserved_symbols", "symbols": sorted(reserved_symbols),
              "sides": {s: sorted(v) for s, v in sorted(reserved_sides.items())}})
        discord_push(webhook, "🚫 保留(停止進場):" + _rtxt + " — 對側仍可進場、既有部位照常管理")

    if mode == "real" and guards.get("pretrade_risk"):
        dk = pt_guards.day_key()
        if st.get("day_key") != dk:
            st["day_key"], st["day_start_equity"] = dk, st.get("equity", st.get("start_equity"))
            if guards.get("kill_switch_transfer_aware"):
                _stamp_acct_base_ts(st, bx, emit, dk, "boot")

    ustream = _start_userstream(bx, guards, mode, emit, webhook)
    hedge = _detect_hedge_mode(bx, mode, emit)
    lev_map = _setup_leverage(bx, specs, mode, emit)

    fp = {"live_trader_md5": _md5_file(os.path.abspath(__file__)),
          "qr_core_md5": _md5_file(getattr(qr_core, "__file__", "") or ""),
          "portfolio_md5": _md5_file(portfolio_path) if portfolio_path else None,
          "portfolio_path": portfolio_path,
          "pid": os.getpid(), "started_utc": now_iso(),
          "acct": acct_tag or "main",
          "guards_enabled": pt_guards.enabled_flags(guards)}
    emit({"type": "fingerprint", **fp})
    _mode_tag = f"{mode}:{acct_tag}" if acct_tag else mode
    print(f"live_trader [{_mode_tag}] {len(specs)} lanes; start_equity={st['start_equity']}")
    if guards.get("mask_equity_push"):
        discord_push(webhook, f"🟢 live_trader 啟動 [{_mode_tag}] — {len(specs)} 條")
    else:
        discord_push(webhook, f"🟢 live_trader 啟動 [{_mode_tag}] — {len(specs)} 條,起始權益 {st['start_equity']:.2f} USDT")
    lanes = {s["id"]: s for s in specs}

    wsk = shared.wsk if shared is not None else _start_wsklines(specs, guards, emit, webhook)

    ctx = types.SimpleNamespace(
        mode=mode, webhook=webhook, specs=specs, lanes=lanes, guards=guards,
        weekend_lane_ids=weekend_lane_ids, filt=filt, bx=bx, emit=emit,
        klines_for=_make_klines_for(wsk, emit), wsk=wsk, ustream=ustream,
        hedge=hedge, lev_map=lev_map, fp=fp, st=st,
        state_path=state_path, log_path=log_path, hb_path=hb_path,
        ks_pushed_day=None, day_pnl=None, ks_tripped=False,
        reserved_symbols=reserved_symbols, reserved_sides=reserved_sides,
        bot_ks_pushed_day=None, bot_ks_tripped=False, bot_day_pnl=None, bot_day_limit=None,
        cmd_path=os.path.join(LOG_DIR, "bot_cmd.json"), entries_paused=False,
        acct_tag=acct_tag, risk_scale=float(risk_scale or 1.0),
        err_throttle=err_throttle,
        slip_map=slip_map,
        ks_base_adj_key=None,
        ks_trip_checked=False)
    _cleanup_stale_state(ctx)
    return ctx


def _paper_slip_table_path():
    return os.path.join(RESEARCH_DIR, "research_out", "tca_cost_table.json")


def _load_paper_slip_table(guards, mode, emit):
    if not (mode == "paper" and guards.get("paper_tca_slippage")):
        return {}
    path = _paper_slip_table_path()
    try:
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        slip_map = pt_guards.parse_slip_table(obj, SLIP)
    except Exception as e:
        emit({"type": "paper_slip_table_err", "path": path, "err": f"{type(e).__name__}: {str(e)[:120]}"})
        print(f"  [paper_tca] ⚠ 滑價表讀取失敗({type(e).__name__})→ 全部退回 SLIP={SLIP:g}:{path}")
        return {}
    emit({"type": "paper_slip_table_loaded", "n": len(slip_map), "path": path})
    print(f"  [paper_tca] per-symbol 滑價表生效:{len(slip_map)} symbols(未列 symbol 用 SLIP={SLIP:g};只向保守方向覆蓋)")
    return slip_map


def _drain_bot_commands(ctx):
    obj = ctx.__dict__.pop("pending_cmd", None)
    if obj is None:
        if getattr(ctx, "cmd_broadcast_only", False):
            return
        p = ctx.cmd_path
        if not os.path.exists(p):
            return
        try:
            with open(p, encoding="utf-8") as f:
                obj = json.load(f)
            os.remove(p)
        except Exception:
            return
    cmd = obj.get("cmd", "")
    user = obj.get("user", "?")
    if cmd == "pause":
        ctx.entries_paused = True
        msg = f"⏸ 進場已暫停 (by {user}) — 現有部位繼續管理"
        print(f"[dc_cmd] {msg}")
        ctx.emit({"type": "dc_cmd", "cmd": cmd, "user": user})
        discord_push(ctx.webhook, msg)
    elif cmd == "resume":
        ctx.entries_paused = False
        msg = f"▶️ 進場已恢復 (by {user})"
        print(f"[dc_cmd] {msg}")
        ctx.emit({"type": "dc_cmd", "cmd": cmd, "user": user})
        discord_push(ctx.webhook, msg)


def _notify_userstream_degraded(ctx):
    degraded = bool(getattr(ctx.ustream, "keepalive_degraded", False))
    pushed = bool(getattr(ctx, "us_degraded_pushed", False))
    if degraded and not pushed:
        ctx.us_degraded_pushed = True
        n = getattr(ctx.ustream, "keepalive_fail_n", None)
        ctx.emit({"type": "userstream_degraded", "retries": n})
        discord_push(ctx.webhook, f"📡 userstream keepalive 連續失敗 {n} 次,平倉提示退回輪詢(出場/對帳照常);"
                                  f"若持續請檢查 API key/IP 白名單")
    elif not degraded and pushed:
        ctx.us_degraded_pushed = False
        ctx.emit({"type": "userstream_recovered"})


def _drain_userstream(ctx):
    close_hints = set()
    if ctx.ustream is None:
        return close_hints
    ctx.ustream.maybe_keepalive()
    _notify_userstream_degraded(ctx)
    for ev in ctx.ustream.drain():
        ctx.emit({"type": "userstream_event", **{k: v for k, v in ev.items() if k != "kind"}, "kind": ev.get("kind")})
        hint = pt_userstream.lane_close_hint(
            ev, {(v.get("symbol"), v.get("ps") or "BOTH")
                 for v in ctx.st["pos"].values() if isinstance(v, dict)})
        if hint:
            close_hints.add(hint)
    return close_hints


def _refresh_equity(ctx):
    if not (ctx.mode == "real" and ctx.bx and ctx.guards.get("live_equity_refresh")):
        return
    try:
        _stamp_equity(ctx.st, ctx.bx.account_equity(), "api")
    except Exception as e:
        _emit_throttled(ctx, {"type": "equity_refresh_err", "err": str(e)[:120]})


_AUTH_FAIL_PUSH_KEY = ("discord_auth_fail", None, "")


def _emit_throttled(ctx, ev):
    th = getattr(ctx, "err_throttle", None)
    if th is None:
        ctx.emit(ev)
        return True
    err = str(ev.get("err", "") or "")
    key = (ev.get("type"), ev.get("lane"), pt_guards.err_signature(err))
    now = time.time()
    emit_now, suppressed = th.check(key, now)
    if not emit_now:
        return False
    if suppressed > 0:
        ev = dict(ev, suppressed=suppressed)
    ctx.emit(ev)
    if pt_guards.is_auth_err(err) and th.check(_AUTH_FAIL_PUSH_KEY, now)[0]:
        _atag = f"[{getattr(ctx, 'acct_tag', '') or ''}]" if getattr(ctx, "acct_tag", "") else ""
        discord_push(ctx.webhook, f"{_atag}🔑 API 認證失敗(-2015)持續中,bot 對帳戶失明:{err[:80]}")
    return True


def _refresh_equity_paper(ctx, diag):
    if ctx.mode != "paper":
        return
    st = ctx.st
    realized = st.get("realized_equity", st.get("equity", st.get("start_equity", 0)))
    upnl = 0.0
    for sid, pos in list(st["pos"].items()):
        if not isinstance(pos, dict):
            continue
        d_lane = diag.get(sid) or {}
        cur = d_lane.get("cur_close") or d_lane.get("close")
        if cur is None:
            continue
        try:
            upnl += (float(cur) - float(pos["entry"])) * float(pos["qty"]) * (1.0 if int(pos["dir"]) == 1 else -1.0)
        except (KeyError, TypeError, ValueError):
            pass
    _stamp_equity(st, realized + upnl, "paper_sim")


def _check_kill_switch(ctx):
    st, guards, emit, webhook, bx = ctx.st, ctx.guards, ctx.emit, ctx.webhook, ctx.bx
    if not (ctx.mode == "real" and guards.get("pretrade_risk")):
        return
    dk = pt_guards.day_key()
    xfer_on = bool(guards.get("kill_switch_transfer_aware"))
    if st.get("day_key") != dk:
        st["day_key"], st["day_start_equity"] = dk, st.get("equity", st.get("start_equity"))
        if xfer_on:
            _stamp_acct_base_ts(st, bx, emit, dk, "rollover")
    elif xfer_on and not st.get("day_start_equity_ts") and st.get("equity_ts"):
        st["day_start_equity"] = st.get("equity", st.get("start_equity"))
        _stamp_acct_base_ts(st, bx, emit, dk, "rebase_on_enable")
        print(f"  [kill_switch] transfer_aware 首次生效:今日基準重設為當下權益 {st.get('day_start_equity')}(錨到現在)")
        discord_push(webhook, f"ℹ️ kill-switch 轉帳感知首次生效:今日基準重設為當下權益 {float(st.get('day_start_equity') or 0):.2f}"
                              "(舊基準無轉帳錨點無法安全沿用;明日日切起完整)")
    def _eval():
        if xfer_on:
            b, n = pt_guards.account_ks_base(st.get("day_start_equity"), st.get("day_transfer_net"))
        else:
            b, n = st.get("day_start_equity"), 0.0
        t, p = pt_guards.kill_switch_state(b, st.get("equity"), guards)
        return b, n, t, p
    base, net, tripped, pnl = _eval()
    tripped_pre = tripped
    adj = False
    if xfer_on:
        _ck0 = st.get("day_transfer_ck_ts")
        if _refresh_acct_day_transfers(ctx, dk, BOT_KS_TRANSFER_PERIODIC_S):
            adj = True
            base, net, tripped, pnl = _eval()
        if tripped:
            _queried_now = st.get("day_transfer_ck_ts") != _ck0
            win = 0 if not (getattr(ctx, "ks_trip_checked", False) or _queried_now) else BOT_KS_TRANSFER_URGENT_S
            ctx.ks_trip_checked = True
            if _refresh_acct_day_transfers(ctx, dk, win):
                adj = True
                base, net, tripped, pnl = _eval()
        if not tripped:
            ctx.ks_trip_checked = False
    ctx.day_pnl = pnl
    ctx.ks_tripped = bool(tripped)
    if net and getattr(ctx, "ks_base_adj_key", None) != (dk, net):
        ctx.ks_base_adj_key = (dk, net)
        emit({"type": "kill_switch_base_adj", "day": dk, "transfer_net": round(net, 4),
              "base": round(base, 4), "day_start_equity": st.get("day_start_equity")})
    if tripped_pre and not tripped and adj and ctx.ks_pushed_day == dk:
        ctx.ks_pushed_day = None
        emit({"type": "kill_switch_release", "day": dk, "day_pnl_pct": round(pnl, 3),
              "base": (round(base, 4) if isinstance(base, (int, float)) else base),
              "transfer_net": round(net, 4), "reason": "transfer_adj"})
        discord_push(webhook, f"🟢 kill-switch 解除(轉帳重算基準):今日 {pnl:+.2f}% > "
                              f"-{guards['daily_loss_limit_pct']}% → 恢復開新倉(基準含當日轉帳 {net:+.2f})")
    if not (tripped and ctx.ks_pushed_day != dk):
        return
    ctx.ks_pushed_day = dk
    ev = {"type": "kill_switch", "day": dk, "day_pnl_pct": round(ctx.day_pnl, 3)}
    if net:
        ev["base"], ev["transfer_net"] = round(base, 4), round(net, 4)
    emit(ev)
    discord_push(webhook, f"🔴 kill-switch:今日虧損 {ctx.day_pnl:+.2f}% ≤ -{guards['daily_loss_limit_pct']}% → 停開新倉"
                          + ("+清倉" if guards.get("kill_switch_flatten") else "(既有倉照常管理)")
                          + (f"(基準含當日轉帳 {net:+.2f})" if net else ""))
    if not guards.get("kill_switch_flatten"):
        return
    for _sid, _v in list(st["pos"].items()):
        if not isinstance(_v, dict):
            continue
        _sym, _ps = _v["symbol"], _v.get("ps")
        _ex = "SELL" if _v.get("dir") == 1 else "BUY"
        _stp = ctx.filt.get(_sym, (0.001, 0, 0, 0))[0] or 0.001
        try:
            _cancel_bot_orders(bx, _sym, guards, emit)
            _cancel_bot_algos(bx, _sym, guards, _ps, emit, _v.get("algo_ids"))
        except Exception:
            pass
        try:
            _retry(lambda: bx.close_market(_sym, _ex, _fmt(_rs(abs(_v.get("qty", 0)), _stp, ROUND_DOWN)), _ps),
                   "ks_flatten", emit, CLOSE_DEADLINE_S)
            emit({"type": "ks_flattened", "lane": _sid, "symbol": _sym})
        except Exception as e:
            emit({"type": "ks_flatten_err", "lane": _sid, "err": str(e)[:120]})
        st["pos"].pop(_sid, None)


def _bot_base_equity(ctx):
    try:
        v = float(ctx.bx.account_equity())
        if v > 0:
            _stamp_equity(ctx.st, v, "api")
            return v, "api"
    except Exception:
        pass
    try:
        v = float(ctx.st.get("equity") or 0.0)
        return (v, "state") if v > 0 else (None, None)
    except (TypeError, ValueError):
        return None, None


def _iso_to_srv_ms(bx, iso_ts):
    if not iso_ts:
        return None
    try:
        t = datetime.fromisoformat(iso_ts)
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return int(t.timestamp() * 1000) + int(getattr(bx, "clock_offset_ms", 0) or 0)
    except Exception:
        return None


def _stamp_bot_base_ts(bd, bx, src, st=None):
    bd.pop("transfer_net", None)
    bd.pop("transfer_ck_ts", None)
    if src == "api":
        bd["equity_open_ts"] = _srv_now_ms(bx)
        return
    ts = _iso_to_srv_ms(bx, (st or {}).get("equity_ts")) if src == "state" else None
    if ts:
        bd["equity_open_ts"] = ts
    else:
        bd.pop("equity_open_ts", None)


BOT_KS_TRANSFER_URGENT_S = 300
BOT_KS_TRANSFER_PERIODIC_S = 1800


def _refresh_bot_day_transfers(ctx, bd, dk, urgent):
    now = time.time()
    win = BOT_KS_TRANSFER_URGENT_S if urgent else BOT_KS_TRANSFER_PERIODIC_S
    try:
        last = float(bd.get("transfer_ck_ts"))
        if 0 <= now - last < win:
            return False
    except (TypeError, ValueError):
        pass
    bd["transfer_ck_ts"] = now
    start_ms = bd.get("equity_open_ts") or pt_guards.day_start_ms(dk)
    if not start_ms:
        return False
    try:
        rows = ctx.bx.transfers_since(start_ms)
    except Exception as e:
        ctx.emit({"type": "bot_ks_income_err", "err": str(e)[:120]})
        return False
    if len(rows) >= 1000:
        ctx.emit({"type": "bot_ks_transfer_trunc", "day": dk, "rows": len(rows)})
    net, skipped = pt_guards.net_usdt_transfers(rows)
    if skipped:
        ctx.emit({"type": "bot_ks_transfer_nonusdt", "day": dk, "assets": sorted(set(skipped))})
    try:
        old = float(bd.get("transfer_net") or 0.0)
    except (TypeError, ValueError):
        old = 0.0
    bd["transfer_net"] = net
    if net != old:
        base = pt_guards.effective_bot_base(bd)
        ctx.emit({"type": "bot_day_transfer_adj", "day": dk, "net_usdt": round(net, 4),
                  "rows": len(rows), "base_eff": (round(base, 4) if base is not None else None)})
        return True
    return False


def _stamp_acct_base_ts(st, bx, emit, dk, reason):
    st.pop("day_transfer_net", None)
    st.pop("day_transfer_ck_ts", None)
    ts = _iso_to_srv_ms(bx, st.get("equity_ts"))
    if ts:
        st["day_start_equity_ts"] = ts
    else:
        st.pop("day_start_equity_ts", None)
    emit({"type": "kill_switch_day_anchor", "day": dk, "reason": reason,
          "day_start_equity": st.get("day_start_equity"), "anchor_ms": ts})


def _refresh_acct_day_transfers(ctx, dk, win_s):
    st = ctx.st
    now = time.time()
    if win_s > 0:
        try:
            last = float(st.get("day_transfer_ck_ts"))
            if 0 <= now - last < win_s:
                return False
        except (TypeError, ValueError):
            pass
    st["day_transfer_ck_ts"] = now
    start_ms = st.get("day_start_equity_ts") or pt_guards.day_start_ms(dk)
    if not start_ms:
        return False
    try:
        rows = ctx.bx.transfers_since(start_ms)
    except Exception as e:
        ctx.emit({"type": "kill_switch_income_err", "err": str(e)[:120]})
        return False
    if len(rows) >= 1000:
        ctx.emit({"type": "kill_switch_transfer_trunc", "day": dk, "rows": len(rows)})
    net, skipped = pt_guards.net_usdt_transfers(rows)
    if skipped:
        ctx.emit({"type": "kill_switch_transfer_nonusdt", "day": dk, "assets": sorted(set(skipped))})
    try:
        old = float(st.get("day_transfer_net") or 0.0)
    except (TypeError, ValueError):
        old = 0.0
    st["day_transfer_net"] = net
    return net != old


_TICK_SEQ = 0
_MARKS_CACHE = {"seq": None, "data": None}


def _bump_tick_seq():
    global _TICK_SEQ
    _TICK_SEQ += 1


def _cached_mark_prices(bx):
    if _MARKS_CACHE["seq"] == _TICK_SEQ and _MARKS_CACHE["data"] is not None:
        return _MARKS_CACHE["data"]
    data = bx.mark_prices()
    _MARKS_CACHE["seq"], _MARKS_CACHE["data"] = _TICK_SEQ, data
    return data


def _check_bot_kill_switch(ctx):
    ctx.bot_ks_tripped = False
    ctx.bot_day_pnl = None
    ctx.bot_day_limit = None
    st, guards, emit, webhook, bx = ctx.st, ctx.guards, ctx.emit, ctx.webhook, ctx.bx
    def _f(v):
        try:
            return float(v or 0.0)
        except (TypeError, ValueError):
            return 0.0
    pct = _f(guards.get("bot_daily_loss_limit_pct"))
    usdt = _f(guards.get("bot_daily_loss_limit_usdt"))
    if not (ctx.mode == "real" and bx and (pct > 0 or usdt > 0)):
        return
    try:
        marks = _cached_mark_prices(bx)
    except Exception as e:
        _emit_throttled(ctx, {"type": "bot_ks_marks_err", "err": str(e)[:120]})
        return
    _lsv = _ls_pos_view(st)
    unreal, missing = pt_guards.bot_unrealized({**st.get("pos", {}), **_lsv} if _lsv else st.get("pos", {}), marks)
    if missing:
        emit({"type": "bot_ks_marks_missing", "symbols": sorted({s for s in missing if s})})
        return
    dk = pt_guards.day_key()
    bd = st.setdefault("bot_day", {})
    if bd.get("key") != dk:
        bd.update({"key": dk, "realized": 0.0, "unreal_open": unreal})
        bd.pop("transfer_net", None)
        bd.pop("transfer_ck_ts", None)
        ev = {"type": "bot_day_rollover", "day": dk, "unreal_open": round(unreal, 4)}
        if pct > 0:
            eq0, src0 = _bot_base_equity(ctx)
            bd["equity_open"], bd["equity_open_src"] = eq0, src0
            _stamp_bot_base_ts(bd, bx, src0, st)
            ev["equity_open"] = round(eq0, 4) if eq0 else None
            ev["src"] = src0
        else:
            bd.pop("equity_open", None)
            bd.pop("equity_open_src", None)
            bd.pop("equity_open_ts", None)
        emit(ev)
    elif pct > 0:
        if not bd.get("equity_open"):
            eq0, src0 = _bot_base_equity(ctx)
            if eq0:
                bd["equity_open"], bd["equity_open_src"] = eq0, src0
                _stamp_bot_base_ts(bd, bx, src0, st)
                emit({"type": "bot_day_equity_backfill", "day": dk,
                      "equity_open": round(eq0, 4), "src": src0})
        elif bd.get("equity_open_src") == "state" and not float(bd.get("realized") or 0.0):
            try:
                v = float(bx.account_equity())
                if v > 0:
                    _stamp_equity(st, v, "api")
                    bd["equity_open"], bd["equity_open_src"] = v, "api"
                    _stamp_bot_base_ts(bd, bx, "api", st)
                    emit({"type": "bot_day_equity_upgrade", "day": dk, "equity_open": round(v, 4)})
            except Exception:
                pass
    adj = False
    if pct > 0 and bd.get("equity_open"):
        adj = _refresh_bot_day_transfers(ctx, bd, dk, urgent=False)
    lim, src = pt_guards.resolve_bot_daily_limit(guards, pt_guards.effective_bot_base(bd))
    if src == "pct_no_base":
        emit({"type": "bot_ks_no_base", "day": dk})
        return
    if lim <= 0:
        return
    ctx.bot_day_limit = round(lim, 4)
    tripped, pnl = pt_guards.bot_kill_switch_state(bd, unreal, lim)
    if tripped and src == "pct" and _refresh_bot_day_transfers(ctx, bd, dk, urgent=True):
        adj = True
        lim, src = pt_guards.resolve_bot_daily_limit(guards, pt_guards.effective_bot_base(bd))
        if src == "pct_no_base" or lim <= 0:
            emit({"type": "bot_ks_no_base", "day": dk})
            ctx.bot_day_limit = None
            return
        ctx.bot_day_limit = round(lim, 4)
        tripped, pnl = pt_guards.bot_kill_switch_state(bd, unreal, lim)
    ctx.bot_ks_tripped, ctx.bot_day_pnl = bool(tripped), pnl
    if (not tripped) and adj and ctx.bot_ks_pushed_day == dk:
        ctx.bot_ks_pushed_day = None
        emit({"type": "bot_kill_switch_release", "day": dk, "bot_day_pnl_usdt": round(pnl, 4),
              "limit_usdt": round(lim, 4), "reason": "transfer_adj"})
        discord_push(webhook, f"🟢 bot 日虧損斷路器解除(轉帳重算基準):{pnl:+.2f} USDT > "
                              f"-{lim:.2f} USDT → 恢復開新倉")
    if tripped and ctx.bot_ks_pushed_day != dk:
        ctx.bot_ks_pushed_day = dk
        ev = {"type": "bot_kill_switch", "day": dk, "bot_day_pnl_usdt": round(pnl, 4),
              "limit_usdt": round(lim, 4), "limit_source": src,
              "equity_open": (round(bd["equity_open"], 4) if bd.get("equity_open") else None),
              "realized": round(bd.get("realized", 0.0), 4),
              "unrealized": round(unreal, 4)}
        try:
            net = float(bd["transfer_net"]) if bd.get("transfer_net") is not None else None
        except (TypeError, ValueError):
            net = None
        if src == "pct":
            ev["transfer_net"] = (round(net, 4) if net is not None else None)
        emit(ev)
        if src == "pct" and net:
            lim_txt = f"{pct:g}% × (日始權益{net:+.2f}轉帳) = {lim:.2f} USDT"
        elif src == "pct":
            lim_txt = f"{pct:g}% × 日始權益 = {lim:.2f} USDT"
        else:
            lim_txt = f"{lim:.2f}"
        discord_push(webhook, f"🟠 bot 自身日虧損斷路器:{pnl:+.2f} USDT ≤ -{lim_txt} → 停開新倉"
                              "(既有倉照常管理;帳戶層斷路器獨立運作)")


def _detect_bracket_close(ctx, sid, sym, pos, pos_ps, last_close, min_qty, close_hints):
    bx, emit, guards = ctx.bx, ctx.emit, ctx.guards
    if ctx.mode != "real":
        return False, None, None
    if (sym, pos_ps or "BOTH") in close_hints:
        try:
            amt_h, _eh = bx.position(sym, pos_ps)
            if abs(amt_h) < max(min_qty, 1e-9):
                try:
                    _cancel_bot_orders(bx, sym, guards, emit)
                except Exception as e:
                    emit({"type": "cancel_own_orders_err", "symbol": sym, "err": str(e)[:120]})
                try:
                    _cancel_bot_algos(bx, sym, guards, pos_ps, emit, pos.get("algo_ids"))
                except Exception as e:
                    emit({"type": "cancel_own_algos_err", "symbol": sym, "err": str(e)[:120]})
                return True, last_close, "bracket_event"
        except Exception:
            pass
    amt, _ = bx.position(sym, pos_ps)
    if abs(amt) < max(min_qty, 1e-9):
        try:
            _cancel_bot_orders(bx, sym, guards, emit)
        except Exception as e:
            emit({"type": "cancel_own_orders_err", "symbol": sym, "err": str(e)[:120]})
        try:
            _cancel_bot_algos(bx, sym, guards, pos_ps, emit, pos.get("algo_ids"))
        except Exception as e:
            emit({"type": "cancel_own_algos_err", "symbol": sym, "err": str(e)[:120]})
        return True, last_close, "bracket"
    return False, None, None


def _settle_window(ctx, sym, pos, pos_ps, t0, degraded):
    grace = int(float(ctx.guards.get("settle_window_grace_ms") or 0))
    if not ctx.guards.get("settle_clock_align") or grace <= 0:
        return int(t0), 0
    ws = pos.get("window_start")
    if ws is not None:
        return int(ws), grace
    if degraded:
        return int(t0), grace
    widened = int(t0) - grace
    floor_ms = int((ctx.st.get("lastexit") or {}).get(f"{sym}|{pos_ps or 'BOTH'}") or 0)
    if floor_ms:
        widened = max(widened, floor_ms + 1)
    return min(widened, int(t0)), grace


def _settle_realized_guarded(ctx, sid, sym, pos, pos_ps, fund_usdt, est_pnl, quiet=False):
    bx, emit, guards = ctx.bx, ctx.emit, ctx.guards
    t0 = pos.get("entry_ts_ms")
    degraded = t0 is None
    t0 = int(t0 if t0 is not None else pos["entry_bar"])
    start_ms, grace = _settle_window(ctx, sym, pos, pos_ps, t0, degraded)
    en_side, ex_side = order_sides(pos["dir"])
    tries = max(1, int(guards.get("settle_requery_attempts") or 1)) if grace else 1
    backoff = float(guards.get("settle_requery_backoff_s") or 0.0)
    attempt = 0
    rb = None
    frozen_end = pos.get("window_end")
    while True:
        attempt += 1
        end_ms = int(frozen_end) if frozen_end else (_srv_now_ms(bx) + grace)
        rows = bx.user_trades(sym, start_ms, end_ms)
        trust, reason, detail = pt_guards.settle_attribution(
            rows, pos.get("qty", 0.0), pos_ps, en_side, ex_side, symbol=sym,
            reserved_sides=getattr(ctx, "reserved_sides", None), window_degraded=degraded)
        rb = pnl_reconcile.aggregate_realized_by_side(rows, pos_ps) if trust else None
        if attempt >= tries:
            break
        if trust:
            if rb.get("reconciled"):
                break
            kind = "unreconciled"
        elif reason == "qty_mismatch" and detail.get("kind") == "shortfall":
            kind = "shortfall"
        else:
            break
        emit({"type": "settle_requery", "lane": sid, "symbol": sym, "attempt": attempt,
              "kind": kind, **detail})
        time.sleep(backoff)
    ctx._last_window = (start_ms, end_ms)
    if not quiet:
        ctx.st.setdefault("lastexit", {})[f"{sym}|{pos_ps or 'BOTH'}"] = _srv_now_ms(bx)
    _forensics = {"window": [start_ms, end_ms], "attempts": attempt, "grace_ms": grace,
                  "clock_offset_ms": int(getattr(bx, "clock_offset_ms", 0) or 0),
                  "entry_ts_src": pos.get("entry_ts_src")}
    ctx._last_settle = (reason if not trust else "unreconciled", detail)
    if not trust:
        emit({"type": "settle_untrusted", "lane": sid, "symbol": sym, "position_side": pos_ps,
              "reason": reason, "degraded_window": degraded, "est_pnl": round(est_pnl, 4),
              "requery": bool(quiet), **_forensics, **detail})
        _level, _why = pt_guards.settle_alert_level(reason, detail)
        if quiet:
            return est_pnl, False
        if _level == "info":
            discord_push(ctx.webhook, f"ℹ️ {sym} {sid} 平倉損益尚未對到帳({_why},查了 {attempt} 次)"
                                      f"→ 待對帳(未入帳)")
        else:
            discord_push(ctx.webhook, f"⚠️ {sym} {sid} 平倉損益無法歸屬給 bot({_why})"
                                      f"→ 待對帳(未入帳)")
        return est_pnl, False
    if degraded:
        emit({"type": "settle_degraded_window", "lane": sid, "symbol": sym, "reason": reason})
    if rb.get("reconciled"):
        ctx._last_settle = ("ok", {})
        return rb["realized_pnl"] - rb["commission"] + fund_usdt, True
    emit({"type": "settle_unreconciled", "lane": sid, "symbol": sym, "position_side": pos_ps,
          "n_fills": rb.get("n_fills", 0), "n_realized_fills": rb.get("n_realized_fills", 0),
          "degraded_window": degraded, "est_pnl": round(est_pnl, 4),
          "requery": bool(quiet), **_forensics})
    return est_pnl, False


PENDING_PER_TICK = 5


def _reconcile_pending(ctx):
    st, guards, emit, bx = ctx.st, ctx.guards, ctx.emit, ctx.bx
    if not (ctx.mode == "real" and bx and guards.get("settle_pending_queue")):
        return
    queue = st.get("settle_pending")
    if not queue:
        return
    try:
        now_ms = _srv_now_ms(bx)
    except Exception as e:
        emit({"type": "reconcile_pending_err", "err": f"{type(e).__name__}: {e}"[:160]})
        return
    keep = []
    for i, item in enumerate(queue):
        if not isinstance(item, dict) or i >= PENDING_PER_TICK:
            keep.append(item)
            continue
        try:
            if _reconcile_one(ctx, item, now_ms) == "keep":
                keep.append(item)
        except Exception as e:
            emit({"type": "reconcile_pending_err", "tid": item.get("tid"),
                  "lane": item.get("sid"), "err": f"{type(e).__name__}: {e}"[:160]})
            keep.append(item)
    st["settle_pending"] = keep


def _reconcile_one(ctx, item, now_ms):
    st, guards, emit, bx = ctx.st, ctx.guards, ctx.emit, ctx.bx
    sid, sym, ps = item.get("sid"), item.get("symbol"), item.get("ps")
    if item.get("_booked"):
        emit({"type": "settle_pending_dedup", "tid": item.get("tid"), "lane": sid, "symbol": sym,
              "note": "已入帳但未及移出佇列(前輪中途例外)→ 只移除,不重複入帳"})
        return "drop"
    act, why = pt_guards.pending_action(item, now_ms, guards)
    if act == "abandon":
        _drop_pending(ctx, item, "settle_abandoned", why,
                      f"⚠️ {sym} {sid} 平倉損益重查 {item.get('attempts')} 次仍對不到帳({why})"
                      f"→ **永久記為未知**,不採用價格估計值 {float(item.get('est_pnl') or 0):+.4f}")
        return "drop"
    fund = float(item.get("fund_usdt", 0.0) or 0.0)
    est = float(item.get("est_pnl", 0.0) or 0.0)
    pnl, actual = _settle_realized_guarded(ctx, sid, sym, item, ps, fund, est, quiet=True)
    reason, detail = getattr(ctx, "_last_settle", (None, {}))
    if reason != "no_rows":
        item["attempts"] = int(item.get("attempts", 0) or 0) + 1
    if actual:
        applied = _book_close(ctx, sid, pnl, fund, day_key=item.get("day_key"))
        item["_booked"] = True
        _dec_pending(st, sid)
        emit({"type": "settle_backfill", "tid": item.get("tid"), "lane": sid, "symbol": sym,
              "position_side": ps, "pnl": round(pnl, 4), "est_pnl": round(est, 4),
              "delta_vs_est": round(pnl - est, 4), "attempts": item["attempts"],
              "funding": round(fund, 4), "notional": round(float(item.get("notional", 0.0) or 0.0), 2),
              "reason": item.get("reason"), "day_applied": bool(applied)})
        if not applied:
            emit({"type": "settle_backfill_late", "tid": item.get("tid"), "lane": sid, "symbol": sym,
                  "pnl": round(pnl, 4), "item_day": item.get("day_key"),
                  "bot_day": (st.get("bot_day") or {}).get("key"),
                  "note": "跨日回填:計分板已補,但該日斷路器帳已歸零,這筆對它永久缺席"})
        discord_push(ctx.webhook, f"✅ {sym} {sid} 已對到帳:實際損益 {pnl:+.4f} USDT"
                                  f"(先前估計 {est:+.4f},差 {pnl - est:+.4f})")
        return "drop"
    item["last_reason"], item["last_kind"] = reason, (detail or {}).get("kind")
    if not pt_guards.pending_terminal(reason, detail):
        _lvl, why2 = pt_guards.settle_alert_level(reason, detail)
        _drop_pending(ctx, item, "settle_unattributable", reason,
                      f"⚠️ {sym} {sid} 平倉損益**無法歸屬給 bot**({why2})"
                      f"→ 永久記為未知,不採用價格估計值 {est:+.4f}")
        return "drop"
    return "keep"


def _clamp_pending_end(ctx, sym, ps, entry_ts_ms):
    q = (ctx.st.get("settle_pending") or [])
    if not q or not entry_ts_ms:
        return
    key_ps = (ps or "BOTH")
    for item in q:
        if not isinstance(item, dict) or item.get("symbol") != sym:
            continue
        if (item.get("ps") or "BOTH") != key_ps:
            continue
        we = item.get("window_end")
        new_end = int(entry_ts_ms) - 1
        if we is None or new_end < int(we):
            item["window_end"] = new_end
            ctx.emit({"type": "settle_pending_clamped", "tid": item.get("tid"), "symbol": sym,
                      "position_side": ps, "window_end": new_end,
                      "note": "同 symbol/側開了新倉 → 舊項目的對帳窗尾夾到新倉進場之前"})


def _dec_pending(st, sid):
    s = (st.get("stats") or {}).get(sid)
    if isinstance(s, dict) and int(s.get("pending", 0) or 0) > 0:
        s["pending"] = int(s["pending"]) - 1


def _drop_pending(ctx, item, ev_type, why, push):
    sid = item.get("sid")
    st = ctx.st
    _dec_pending(st, sid)
    s = st.setdefault("stats", {}).setdefault(sid, {"closed": 0, "wins": 0, "losses": 0, "realized": 0.0, "funding": 0.0})
    s["unknown"] = int(s.get("unknown", 0) or 0) + 1
    ctx.emit({"type": ev_type, "tid": item.get("tid"), "lane": sid, "symbol": item.get("symbol"),
              "position_side": item.get("ps"), "why": why, "attempts": item.get("attempts"),
              "est_pnl": round(float(item.get("est_pnl", 0.0) or 0.0), 4),
              "close_srv_ms": item.get("close_srv_ms"), "reason": item.get("reason"),
              "note": "永久記為未知;**未採用**價格估計值"})
    discord_push(ctx.webhook, push)


def _settle_close(ctx, sid, sym, pos, pos_ps, exit_px, reason):
    st, guards, emit, webhook, bx, mode = ctx.st, ctx.guards, ctx.emit, ctx.webhook, ctx.bx, ctx.mode
    gross = (exit_px - pos["entry"]) / pos["entry"] * pos["dir"]
    fund_ret = 0.0
    if mode == "real" and bx:
        fr_sum = bx.funding_sum(sym, pos["entry_bar"], _srv_now_ms(bx))
        fund_ret = (-fr_sum if pos["dir"] == 1 else fr_sum)
    else:
        try:
            _f_end = int(pos.get("mng_bar") or (time.time() * 1000))
            fr_sum = paper_funding_sum(sym, int(pos["entry_bar"]) + 2, _f_end)
            fund_ret = (-fr_sum if pos["dir"] == 1 else fr_sum)
        except Exception as e:
            emit({"type": "paper_funding_err", "lane": sid, "symbol": sym, "err": str(e)[:120]})
    fund_usdt = fund_ret * pos["notional"]
    slip = (getattr(ctx, "slip_map", None) or {}).get(sym, SLIP) if mode == "paper" else SLIP
    pnl = (gross - 2 * TAKER - 2 * slip + fund_ret) * pos["notional"]
    pnl_actual = False
    ctx._last_window, ctx._last_settle = None, (None, {})
    if mode == "real" and bx:
        if guards.get("settle_own_pnl_guard"):
            pnl, pnl_actual = _settle_realized_guarded(ctx, sid, sym, pos, pos_ps, fund_usdt, pnl)
        else:
            rb = bx.realized_by_side(sym, pos_ps, pos["entry_bar"], _srv_now_ms(bx))
            if rb is not None and rb.get("reconciled"):
                pnl, pnl_actual = rb["realized_pnl"] - rb["commission"] + fund_usdt, True
    if mode == "real":
        try:
            _stamp_equity(st, bx.account_equity(), "api")
        except Exception:
            _stamp_equity(st, st.get("equity", st["start_equity"]) + pnl, "estimate")
    else:
        new_realized = st.get("realized_equity", st.get("start_equity", 0)) + pnl
        st["realized_equity"] = new_realized
        _stamp_equity(st, new_realized, "paper_sim")
    queued = (mode == "real" and not pnl_actual and guards.get("settle_pending_queue")
              and _queue_pending(ctx, sid, sym, pos, pos_ps, reason, fund_usdt, pnl))
    if not queued:
        _book_close(ctx, sid, pnl, fund_usdt)
    st["pos"].pop(sid, None)
    _close_notify(emit, webhook, st, sid, sym, pos, reason, pnl, fund_usdt, pnl_actual,
                  pending=(mode == "real" and not pnl_actual),
                  masked=guards.get("mask_equity_push", False),
                  notional=pos.get("notional", 0.0),
                  tid=(pos.get("_tid") if queued else None), booked=(not queued),
                  acct=getattr(ctx, "acct_tag", ""),
                  slip_used=(slip if (mode == "paper" and guards.get("paper_tca_slippage")) else None))


def _book_close(ctx, sid, pnl, fund_usdt, day_key=None):
    st, guards = ctx.st, ctx.guards
    s = st.setdefault("stats", {}).setdefault(sid, {"closed": 0, "wins": 0, "losses": 0, "realized": 0.0, "funding": 0.0})
    s["closed"] += 1
    s["wins" if pnl > 0 else "losses"] += 1
    s["realized"] = float(s.get("realized", 0.0)) + pnl
    s["funding"] = float(s.get("funding", 0.0)) + fund_usdt
    if not (guards.get("bot_daily_loss_limit_usdt") or guards.get("bot_daily_loss_limit_pct")):
        return True
    bd = st.setdefault("bot_day", {"key": pt_guards.day_key(), "realized": 0.0, "unreal_open": 0.0})
    if day_key is not None and bd.get("key") != day_key:
        return False
    bd["realized"] = float(bd.get("realized", 0.0)) + pnl
    return True


def _queue_pending(ctx, sid, sym, pos, pos_ps, reason, fund_usdt, est_pnl):
    st, bx = ctx.st, ctx.bx
    try:
        close_ms = _srv_now_ms(bx)
        tid = f"{sid}|{int(pos.get('entry_ts_ms') or pos.get('entry_bar') or close_ms)}"
        if any(isinstance(x, dict) and x.get("tid") == tid for x in st.get("settle_pending") or []):
            ctx.emit({"type": "settle_pending_dup_skip", "tid": tid, "lane": sid, "symbol": sym,
                      "note": "同一筆交易已在佇列中(結算被重放)→ 不重複排入"})
            pos["_tid"] = tid
            return True
        item = {
            "tid": tid, "sid": sid, "symbol": sym, "ps": pos_ps,
            "dir": int(pos["dir"]), "qty": float(pos.get("qty", 0.0) or 0.0),
            "entry": float(pos.get("entry", 0.0) or 0.0),
            "notional": float(pos.get("notional", 0.0) or 0.0),
            "entry_bar": int(pos.get("entry_bar", 0) or 0),
            "fund_usdt": float(fund_usdt), "est_pnl": float(est_pnl),
            "reason": reason, "close_srv_ms": int(close_ms),
            "day_key": pt_guards.day_key(), "attempts": 0,
            "last_reason": None, "last_kind": None,
        }
        if pos.get("entry_ts_ms") is not None:
            item["entry_ts_ms"] = int(pos["entry_ts_ms"])
        if pos.get("entry_ts_src"):
            item["entry_ts_src"] = pos["entry_ts_src"]
        _w = getattr(ctx, "_last_window", None)
        if _w and _w[0]:
            item["window_start"] = int(_w[0])
            item["window_end"] = int(_w[1])
        st.setdefault("settle_pending", []).append(item)
        pos["_tid"] = tid
        s = st.setdefault("stats", {}).setdefault(sid, {"closed": 0, "wins": 0, "losses": 0, "realized": 0.0, "funding": 0.0})
        s["pending"] = int(s.get("pending", 0)) + 1
        ctx.emit({"type": "settle_pending_queued", "tid": tid, "lane": sid, "symbol": sym,
                  "position_side": pos_ps, "reason": reason, "est_pnl": round(est_pnl, 4),
                  "note": "未入帳:損益待對帳(絕不採用價格估計值)"})
        return True
    except Exception as e:
        ctx.emit({"type": "settle_pending_queue_err", "lane": sid, "symbol": sym,
                  "est_pnl": round(float(est_pnl), 4), "err": f"{type(e).__name__}: {e}"[:160],
                  "note": "排入佇列失敗 → 記為 unknown,**未採用**價格估計值"})
        try:
            s = st.setdefault("stats", {}).setdefault(
                sid, {"closed": 0, "wins": 0, "losses": 0, "realized": 0.0, "funding": 0.0})
            s["unknown"] = int(s.get("unknown", 0) or 0) + 1
        except Exception:
            pass
        discord_push(ctx.webhook, f"⚠️ {sym} {sid} 損益無法排入待對帳佇列({type(e).__name__})"
                                  f"→ 永久記為未知,**未採用**價格估計值 {float(est_pnl):+.4f}")
        return True


def _manage_position(ctx, sid, spec, pos, df, last_close, bar_t, period, filt_row, close_hints):
    st, guards, emit, webhook, bx, mode = ctx.st, ctx.guards, ctx.emit, ctx.webhook, ctx.bx, ctx.mode
    step, min_qty, tick = filt_row
    sym = spec["symbol"]
    pos_ps = pos.get("ps")

    closed_now, exit_px, reason = _detect_bracket_close(
        ctx, sid, sym, pos, pos_ps, last_close, min_qty, close_hints)

    _trailable = pos.get("exit_mode") in ("trail", "trail_tp") or pos.get("be_trigger", 0) > 0
    _newbar = bool(bar_t) and bar_t > (pos.get("mng_bar") or pos.get("entry_bar") or 0)
    if not closed_now and mode != "real" and _newbar:
        bar = df.iloc[-2]
        _tp = pos.get("tp")
        if pos["dir"] == 1:
            if float(bar["low"]) <= pos["sl"]:
                closed_now, exit_px, reason = True, min(pos["sl"], float(bar["open"])), "stop"
            elif _tp is not None and float(bar["high"]) >= _tp:
                closed_now, exit_px, reason = True, _tp, "take_profit"
        else:
            if float(bar["high"]) >= pos["sl"]:
                closed_now, exit_px, reason = True, max(pos["sl"], float(bar["open"])), "stop"
            elif _tp is not None and float(bar["low"]) <= _tp:
                closed_now, exit_px, reason = True, _tp, "take_profit"
        if not closed_now and _trailable:
            pos["ext"] = (max(pos.get("ext", pos["entry"]), float(bar["high"])) if pos["dir"] == 1
                          else min(pos.get("ext", pos["entry"]), float(bar["low"])))
            pos["sl"] = qr_core.updated_stop(
                pos["dir"], pos["sl"], pos["entry"], pos["ext"], pos["atr"],
                pos.get("be_trigger", 0.0), pos.get("trail_k", 0.0), pos.get("exit_mode", "fixed"))
        pos["mng_bar"] = bar_t

    if not closed_now and mode == "real" and _trailable:
        last_hi = float(df["high"].iloc[-2]); last_lo = float(df["low"].iloc[-2])
        pos["ext"] = (max(pos.get("ext", pos["entry"]), last_hi) if pos["dir"] == 1
                      else min(pos.get("ext", pos["entry"]), last_lo))
        nsl = round_tick(qr_core.updated_stop(
            pos["dir"], pos["sl"], pos["entry"], pos["ext"], pos["atr"],
            pos.get("be_trigger", 0.0), pos.get("trail_k", 0.0), pos.get("exit_mode", "fixed")), tick)
        improved = (nsl > pos["sl"] + tick) if pos["dir"] == 1 else (nsl < pos["sl"] - tick)
        if improved and mode == "real":
            ex_side = "SELL" if pos["dir"] == 1 else "BUY"
            q_s = _fmt(_rs(pos["qty"], step, ROUND_DOWN))
            _act = _trail_2021_action(bx, sym, guards, pos["dir"], nsl, emit, sid)
            if _act == "SKIP_KEEP_OLD":
                pass
            elif _act == "MARKET_CLOSE":
                try:
                    _retry(lambda: _cancel_bot_orders(bx, sym, guards, emit), "t2021_cancel_all", emit, TRAIL_DEADLINE_S)
                    _retry(lambda: _cancel_bot_algos(bx, sym, guards, pos_ps, emit, pos.get("algo_ids")),
                           "t2021_cancel_algos", emit, TRAIL_DEADLINE_S)
                    _retry(lambda: bx.close_market(sym, ex_side, q_s, pos_ps), "t2021_close", emit, CLOSE_DEADLINE_S)
                    closed_now, exit_px, reason = True, last_close, "trail_2021_close"
                except Exception as e:
                    emit({"type": "trail_2021_close_err", "lane": sid, "err": str(e)[:160]})
            else:
                try:
                    def _advance_stop():
                        _cancel_bot_algos(bx, sym, guards, pos_ps, emit, pos.get("algo_ids"))
                        try:
                            _resp = bx.place_stop(sym, ex_side, _fmt(_rs(nsl, tick, ROUND_HALF_UP)), pos_ps, q_s,
                                                  client_id=_stop_cid(guards, sid, bar_t, f"t{nsl}"))
                        except Exception as _pe:
                            if not pt_guards.is_duplicate_order_err(_pe):
                                raise
                            emit({"type": "trail_dup_id", "lane": sid, "symbol": sym, "new_sl": nsl})
                            _resp = None
                        pos.pop("algo_ids", None)
                        _own, _ = pt_guards.own_orders_mode(guards or {})
                        if _own and isinstance(_resp, dict) and _resp.get("algoId"):
                            pos["algo_ids"] = [_resp["algoId"]]
                    _retry(_advance_stop, "trail_replace", emit, TRAIL_DEADLINE_S)
                    pos["sl"] = nsl
                    emit({"type": "trail", "lane": sid, "symbol": sym, "new_sl": nsl})
                except Exception as e:
                    try:
                        _retry(lambda: bx.place_stop(sym, ex_side, _fmt(_rs(pos["sl"], tick, ROUND_HALF_UP)), pos_ps, q_s,
                                                     client_id=_stop_cid(guards, sid, bar_t, f"r{pos['sl']}")),
                               "trail_restore_old", emit, TRAIL_DEADLINE_S)
                        emit({"type": "trail_keep_old", "lane": sid, "err": str(e)})
                    except Exception:
                        try:
                            bx.close_market(sym, ex_side, q_s, pos_ps)
                        except Exception:
                            pass
                        st["pos"].pop(sid, None)
                        st["pos"][sid + "_lastbar"] = bar_t
                        emit({"type": "trail_naked_abort", "lane": sid, "err": str(e)})
                        discord_push(webhook, f"⚠️ {sym} 移動停損改單失敗→已緊急平倉:{e}")
                        return None, True

    _dz = _QR_HAS_DZ and spec.get("dead_zone_calendar") == "us_weekend"
    if _dz:
        held = qr_core.held_live_bars(pos["entry_bar"], bar_t, period) if bar_t else 0
    else:
        held = int((bar_t - pos["entry_bar"]) // period) if bar_t else 0
    if not closed_now and held >= int(spec.get("max_hold_bars", 48)):
        if _dz and bar_t and qr_core.is_weekend_dead_zone_ms(bar_t):
            if pos.get("dz_defer_bar") != bar_t:
                pos["dz_defer_bar"] = bar_t
                emit({"type": "time_stop_deferred", "lane": sid, "held": held, "bar_t": bar_t})
        else:
            exit_side = "SELL" if pos["dir"] == 1 else "BUY"
            if mode == "real":
                try:
                    _retry(lambda: _cancel_bot_orders(bx, sym, guards, emit), "cancel_all", emit, TRAIL_DEADLINE_S)
                    _retry(lambda: _cancel_bot_algos(bx, sym, guards, pos_ps, emit, pos.get("algo_ids")),
                           "cancel_algos", emit, TRAIL_DEADLINE_S)
                    _retry(lambda: bx.close_market(sym, exit_side, _fmt(_rs(pos["qty"], step, ROUND_DOWN)), pos_ps),
                           "time_close", emit, CLOSE_DEADLINE_S)
                except Exception as e:
                    emit({"type": "close_err", "lane": sid, "err": str(e)})
            closed_now, exit_px, reason = True, last_close, "time_stop"

    if closed_now:
        _settle_close(ctx, sid, sym, pos, pos_ps, exit_px, reason)
        pos = None
    return pos, False


def _try_entry(ctx, sid, spec, d, av, bar_t, last_close, filt_row):
    if ctx.entries_paused:
        return
    st, guards, emit, webhook, bx, mode = ctx.st, ctx.guards, ctx.emit, ctx.webhook, ctx.bx, ctx.mode
    step, min_qty, tick, min_notional = filt_row
    sym = spec["symbol"]

    if st["pos"].get(sid + "_lastbar") == bar_t:
        return
    st["pos"][sid + "_lastbar"] = bar_t
    _rb, _rr = pt_guards.reserved_entry_block(sym, d, ctx.hedge, ctx.reserved_sides)
    if _rb:
        emit({"type": "skip", "lane": sid, "reason": _rr, "symbol": sym, "dir": d,
              "reserved_sides": sorted(ctx.reserved_sides.get(sym, []))})
        return
    _lsv = _ls_pos_view(st)
    _pos_all = {**st["pos"], **_lsv} if _lsv else st["pos"]
    if any(isinstance(v, dict) and v.get("symbol") == sym and (v.get("dir") == d or not ctx.hedge)
           for k, v in _pos_all.items() if k != sid):
        emit({"type": "skip", "lane": sid, "reason": "same_symbol_held", "symbol": sym})
        return
    entry = last_close
    exitp = qr_core.exit_params(spec)
    sl, tp = qr_core.initial_sl_tp(d, entry, av, exitp["atr_mult"], exitp["rr"], exitp["exit_mode"])
    sl = round_tick(sl, tick)
    tp = round_tick(tp, tick) if tp is not None else None
    eq = st["equity"] if mode != "real" else (bx.usdt_balance() if bx else st["equity"])
    _rp = float(spec.get("risk_pct", 0.005)) * float(getattr(ctx, "risk_scale", 1.0) or 1.0)
    if _rp > MAX_RISK_PCT:
        emit({"type": "risk_scale_clamped", "lane": sid, "requested": round(_rp, 4),
              "applied": MAX_RISK_PCT, "risk_scale": getattr(ctx, "risk_scale", 1.0)})
    qty, why = size_qty(eq, entry, sl, min(_rp, MAX_RISK_PCT),
                        step, min_qty, min_notional, ctx.lev_map.get(sym, LEVERAGE))
    if qty <= 0:
        emit({"type": "skip", "lane": sid, "reason": why, "equity": round(eq, 4)})
        return
    _skip = pt_guards.weekend_holiday_entry_skip(sid, ctx.weekend_lane_ids, datetime.now(timezone.utc), guards)
    if _skip:
        emit({"type": "skip", "lane": sid, "reason": _skip})
        return
    if ctx.bot_ks_tripped:
        emit({"type": "blocked", "lane": sid, "reason": "bot_daily_loss",
              "bot_day_pnl_usdt": round(ctx.bot_day_pnl or 0.0, 4)})
        return
    _newnot = qty * entry
    _allow, _why = pt_guards.pre_trade_check(eq, {k: v for k, v in _pos_all.items() if isinstance(v, dict)},
                                             sym, _newnot, guards, ctx.day_pnl)
    if not _allow:
        emit({"type": "blocked", "lane": sid, "reason": _why, "notional": round(_newnot, 2)})
        discord_push(webhook, f"🚧 {sym} 進場被風控擋下({_why})")
        return
    _tot_incl = sum(abs(float(v.get("notional", 0) or 0)) for v in _pos_all.values()
                    if isinstance(v, dict)) + _newnot
    _lok, _ldet = pt_guards.liq_check(entry, sl, eq, _tot_incl, guards)
    if not _lok:
        emit({"type": "blocked", "lane": sid, "reason": _ldet.get("reason"), **{k: v for k, v in _ldet.items() if k != "reason"}})
        discord_push(webhook, f"🚧 {sym} 進場被清算距離守門擋下(stop {_ldet.get('stop_dist_pct')}% vs est_liq {_ldet.get('est_liq_dist_pct')}%)")
        return
    ps = ("LONG" if d == 1 else "SHORT") if ctx.hedge else None
    _ores = None
    _t0_ms = _srv_now_ms(bx)
    if mode == "real":
        try:
            _ores = open_with_bracket(bx, sym, d, qty, sl, tp, step, tick, ps, webhook, emit, sid,
                                      guards=guards, bar_t=bar_t)
        except StaleOrderError as e:
            st["pos"].pop(sid + "_lastbar", None)
            emit({"type": "entry_deferred", "lane": sid, "symbol": sym, "err": str(e)})
            discord_push(webhook, f"⏸️ {sym} 進場 API 受阻({ENTRY_DEADLINE_S}s 內打不通)→ 暫不進,下一輪重評")
            return
        _, ep = bx.position(sym, ps)
        entry = ep or entry
    notional = qty * entry
    rk = (abs(entry - sl) * qty / eq * 100) if eq > 0 else 0.0
    st["pos"][sid] = {"dir": d, "symbol": sym, "entry": entry, "sl": sl, "tp": tp, "qty": qty,
                      "notional": notional, "entry_bar": bar_t, "ps": ps,
                      "atr": av, "ext": entry, "exit_mode": exitp["exit_mode"],
                      "be_trigger": exitp["be_trigger"], "trail_k": exitp["trail_k"]}
    if guards.get("settle_own_pnl_guard"):
        _srv = int((_ores or {}).get("entry_srv_ms") or 0) if isinstance(_ores, dict) else 0
        st["pos"][sid]["entry_ts_ms"] = min(_t0_ms, _srv) if _srv > 0 else _t0_ms
        st["pos"][sid]["entry_ts_src"] = "server" if _srv > 0 else ("est" if bx else "local")
        _clamp_pending_end(ctx, sym, ps, st["pos"][sid]["entry_ts_ms"])
    side_txt = "做多 LONG" if d == 1 else "做空 SHORT"
    emit({"type": "open", "lane": sid, "symbol": sym, "dir": d, "qty": qty,
          "entry": entry, "intended_entry": last_close, "sl": sl, "tp": tp,
          "notional": round(notional, 2), "risk_pct": round(rk, 2)})
    tp_txt = f"{tp:.4f}" if tp is not None else "—(trail，無固定停利)"
    discord_push(webhook, f"📈 [OPEN] {sym} {side_txt} qty={qty} @ {entry:.4f} "
                          f"SL {sl:.4f} / TP {tp_txt} | 本筆風險 {rk:.1f}%")


def _run_lane(ctx, sid, spec, diag, close_hints):
    st = ctx.st
    sym, tf = spec["symbol"], spec["timeframe"]
    step, min_qty, tick, min_notional = ctx.filt.get(sym, (0.0, 0.0, 0.0, 0.0))
    df = ctx.klines_for(sym, tf, 400)
    funding_ok = True
    if qr_core.funding_required(spec):
        df = attach_funding(df, sym, emit=ctx.emit)
        if "funding" in df.columns and df["funding"].isna().all():
            funding_ok = False
    last_close = float(df["close"].iloc[-2])
    period = INTERVAL_MS[tf]
    d, av, bar_t = signal_for(spec, df)
    pos = st["pos"].get(sid)
    sig_txt = "funding_unavailable" if not funding_ok else \
              ("LONG" if d == 1 else "SHORT" if d == -1 else "flat")
    diag[sid] = {"bar": bar_t, "close": round(last_close, 6),
                 "cur_close": round(float(df["close"].iloc[-1]), 6),
                 "signal": sig_txt, "atr_ok": av is not None, "in_pos": bool(pos)}

    if pos:
        pos, abort = _manage_position(ctx, sid, spec, pos, df, last_close, bar_t, period,
                                      (step, min_qty, tick), close_hints)
        if abort:
            return

    n_open = sum(1 for k, v in st["pos"].items() if isinstance(v, dict))
    if (not pos) and d != 0 and av and n_open < MAX_OPEN and funding_ok:
        _try_entry(ctx, sid, spec, d, av, bar_t, last_close, (step, min_qty, tick, min_notional))


def _ls_flag(guards, mode):
    return listing_short.flag_on(guards, mode)


def _ls_active(guards, mode, st):
    return _ls_flag(guards, mode) or listing_short.needs_tick(st)


def _ls_pos_view(st):
    try:
        return {**listing_short.position_view(st), **soxl_b1.position_view(st),
                **soxl_avg.position_view(st)}
    except Exception:
        return {}


def _ls_bot_day_add(ctx, pnl, day_key=None):
    st, guards = ctx.st, ctx.guards
    if not (guards.get("bot_daily_loss_limit_usdt") or guards.get("bot_daily_loss_limit_pct")):
        return False, None
    bd = st.setdefault("bot_day", {"key": pt_guards.day_key(), "realized": 0.0, "unreal_open": 0.0})
    if day_key is not None and bd.get("key") != day_key:
        return False, bd.get("key")
    bd["realized"] = float(bd.get("realized", 0.0)) + float(pnl)
    return True, bd.get("key")


def _ls_stats_event(ctx, kind, pnl=0.0, fund_usdt=0.0, tag=listing_short.LANE_TAG):
    s = ctx.st.setdefault("stats", {}).setdefault(
        tag, {"closed": 0, "wins": 0, "losses": 0, "realized": 0.0, "funding": 0.0})

    def _dec(k):
        if int(s.get(k, 0) or 0) > 0:
            s[k] = int(s[k]) - 1
    if kind == "pending":
        s["pending"] = int(s.get("pending", 0) or 0) + 1
        return
    if kind == "unknown":
        _dec("pending")
        s["unknown"] = int(s.get("unknown", 0) or 0) + 1
        return
    if kind == "final_from_pending":
        _dec("pending")
    elif kind == "final_from_unknown":
        _dec("unknown")
    s["closed"] = int(s.get("closed", 0)) + 1
    s["wins" if pnl > 0 else "losses"] = int(s.get("wins" if pnl > 0 else "losses", 0)) + 1
    s["realized"] = float(s.get("realized", 0.0)) + float(pnl)
    s["funding"] = float(s.get("funding", 0.0)) + float(fund_usdt)


def _ls_api():
    return types.SimpleNamespace(
        FAPI=FAPI, public_get=_public_get, discord_push=discord_push,
        now_ms=lambda ctx: _srv_now_ms(ctx.bx), srv_now_ms=_srv_now_ms, iso_age_s=_iso_age_s,
        emit_throttled=_emit_throttled, save_state=lambda ctx: save_state(ctx.state_path, ctx.st),
        sleep=time.sleep, StaleOrderError=StaleOrderError,
        pre_trade_check=pt_guards.pre_trade_check, make_client_id=pt_guards.make_client_id,
        is_own_client_id=pt_guards.is_own_client_id, is_benign_cancel_err=pt_guards.is_benign_cancel_err,
        open_with_bracket=open_with_bracket, cancel_bot_algos=_cancel_bot_algos,
        retry=_retry, retry_idem=_retry_idem, probe_order=_probe_order,
        fmt=_fmt, rs=_rs, ROUND_DOWN=ROUND_DOWN, ROUND_HALF_UP=ROUND_HALF_UP,
        CLOSE_DEADLINE_S=CLOSE_DEADLINE_S, STOP_DEADLINE_S=STOP_DEADLINE_S,
        mark_prices=lambda ctx: _cached_mark_prices(ctx.bx),
        bot_day_add=_ls_bot_day_add, stats_event=_ls_stats_event)


def _b1_active(guards, mode, st):
    return soxl_b1.flag_on(guards, mode) or (mode == "real" and soxl_b1.needs_tick(st))


def _b1_api():
    api = _ls_api()
    api.ENTRY_DEADLINE_S = ENTRY_DEADLINE_S
    api.stats_event = lambda ctx, kind, pnl=0.0, fund=0.0: _ls_stats_event(ctx, kind, pnl, fund, tag=soxl_b1.LANE_TAG)
    return api


def _avg_active(guards, mode, st):
    return soxl_avg.flag_on(guards, mode) or (mode == "real" and soxl_avg.needs_tick(st))


def _avg_api():
    api = _ls_api()
    api.stats_event = lambda ctx, kind, pnl=0.0, fund=0.0: _ls_stats_event(ctx, kind, pnl, fund, tag=soxl_avg.LANE_TAG)
    api.yahoo = soxl_avg.yahoo_get
    return api


def _b1_yields(ctx):
    return ctx.mode == "real" and soxl_avg.holding(ctx.st) and not soxl_b1.needs_tick(ctx.st)


def _sleep_s(ctxs, interval_s):
    s = interval_s
    for ctx in ctxs:
        try:
            slow = bool(ctx.st.get("settle_pending") or (ctx.st.get("ls") or {}).get("algo_cleanup"))
            if _b1_active(ctx.guards, ctx.mode, ctx.st):
                s = min(s, soxl_b1.next_wake_s(ctx.st, ctx.guards, ctx.mode, _srv_now_ms(ctx.bx), interval_s, slow))
            if _avg_active(ctx.guards, ctx.mode, ctx.st):
                s = min(s, soxl_avg.next_wake_s(ctx.st, ctx.guards, ctx.mode, _srv_now_ms(ctx.bx), interval_s, slow))
        except Exception:
            pass
    return s


def _write_heartbeat(ctx, diag):
    try:
        st = ctx.st
        sb = {sid: {**s, "win_rate": round(s["wins"] / s["closed"], 3) if s["closed"] else None,
                    "ev_per_trade": round(s["realized"] / s["closed"], 4) if s["closed"] else None}
              for sid, s in st.get("stats", {}).items()}
        eq_ts = st.get("equity_ts")
        eq_src = st.get("equity_src") or ("paper_sim" if ctx.mode != "real" else None)
        hb = {"ts": now_iso(), "mode": ctx.mode, "acct": getattr(ctx, "acct_tag", "") or "main",
              "equity": round(st.get("equity", 0), 2),
              "equity_ts": eq_ts, "equity_src": eq_src, "equity_age_s": _iso_age_s(eq_ts),
              "day_start_equity": st.get("day_start_equity"),
              "day_pnl_pct": (round(ctx.day_pnl, 3) if ctx.day_pnl is not None else None),
              "kill_switch_tripped": bool(getattr(ctx, "ks_tripped", False)),
              **({"day_transfer_net": st.get("day_transfer_net")}
                 if ctx.guards.get("kill_switch_transfer_aware") else {}),
              "bot_day_pnl_usdt": (round(ctx.bot_day_pnl, 4) if ctx.bot_day_pnl is not None else None),
              "bot_day_limit_usdt": getattr(ctx, "bot_day_limit", None),
              "bot_kill_switch_tripped": bool(getattr(ctx, "bot_ks_tripped", False)),
              "reserved_symbols": sorted(ctx.reserved_symbols),
              "reserved_sides": {s: sorted(v) for s, v in sorted(ctx.reserved_sides.items())},
              "open": [k for k, v in st["pos"].items() if isinstance(v, dict)],
              "scoreboard": sb,
              "lanes": diag,
              **({"listing_short": ctx.ls_diag} if getattr(ctx, "ls_diag", None) is not None else {}),
              **({"soxl_b1": ctx.b1_diag} if getattr(ctx, "b1_diag", None) is not None else {}),
              **({"soxl_avg": ctx.avg_diag} if getattr(ctx, "avg_diag", None) is not None else {}),
              "fingerprint": ctx.fp}
        json.dump(hb, open(ctx.hb_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    except Exception:
        pass


def _print_proof_of_life(ctx, diag):
    try:
        st = ctx.st
        active = [k for k, v in diag.items() if isinstance(v, dict) and v.get("signal") in ("LONG", "SHORT")]
        errs = [k for k, v in diag.items() if isinstance(v, dict) and "error" in v]
        nopen = len([k for k, v in st["pos"].items() if isinstance(v, dict)])
        eq = st.get("equity", 0)
        _pt = ctx.mode + (f":{ctx.acct_tag}" if getattr(ctx, "acct_tag", "") else "")
        if ctx.mode == "paper" and nopen:
            realized = st.get("realized_equity", eq)
            upnl = eq - realized
            sign = "+" if upnl >= 0 else ""
            line = f"[{now_iso()[11:19]}] {_pt}: {len(ctx.lanes)} lanes evaluated, {nopen} open, eq={eq:.2f}(unreal {sign}{upnl:.2f})"
        else:
            line = f"[{now_iso()[11:19]}] {_pt}: {len(ctx.lanes)} lanes evaluated, {nopen} open, eq={eq:.2f}"
        if ctx.mode == "real":
            age = _iso_age_s(st.get("equity_ts"))
            if st.get("equity_src") != "api" or age is None or age > EQUITY_FRESH_S:
                line += f"(非即時:{st.get('equity_src') or '來源不明'}" + \
                        (f",{int(age)}s 前)" if age is not None else ",時間不明)")
        if active:
            line += " | SIGNAL: " + ", ".join(active)
        if errs:
            line += " | ERR: " + ", ".join(errs)
        _lsd = getattr(ctx, "ls_diag", None)
        if _lsd is not None:
            line += f" | 新上市做空 {len(_lsd.get('open') or [])} 倉/觀察 {len(_lsd.get('watch') or [])}"
        _b1d = getattr(ctx, "b1_diag", None)
        if _b1d is not None:
            _day = _b1d.get("day")
            _held = [s for s, g in ((_day or {}).get("own") or {}).items() if g["qty"] > 0]
            line += " | SOXL B1 " + ("持倉 " + "/".join(_held) if _held else
                                     f"已掛單 {_day['U']}/{_day['L']}" if _day else f"待機(上次 {_b1d.get('last_day')} {_b1d.get('last_result')})")
        _avd = getattr(ctx, "avg_diag", None)
        if _avd is not None:
            _hold = [f"{s} {g['qty']:g}" for s, g in (_avd.get("book") or {}).items() if g["qty"] > 0]
            line += " | SOXL AVG " + (f"停機 {_avd['halt']}" if _avd.get("halt") else _avd.get("note") or
                                      ("持倉 " + "/".join(_hold) if _hold else "空手") + f"(上次決策 {_avd.get('last_ok')})")
        print(line, flush=True)
    except Exception:
        pass


def _tick(ctx):
    diag = {}
    ctx.day_pnl = None
    ctx.ks_tripped = False
    _drain_bot_commands(ctx)
    close_hints = _drain_userstream(ctx)
    _refresh_clock_offset(ctx)
    _reconcile_pending(ctx)
    _refresh_equity(ctx)
    _check_kill_switch(ctx)
    _check_bot_kill_switch(ctx)
    for sid, spec in ctx.lanes.items():
        try:
            _run_lane(ctx, sid, spec, diag, close_hints)
        except Exception as e:
            diag[sid] = {"error": f"{type(e).__name__}: {e}"}
            if _emit_throttled(ctx, {"type": "error", "lane": sid, "err": f"{type(e).__name__}: {e}"}):
                print(f"[{sid}] err {type(e).__name__}: {e}")
    if _ls_active(ctx.guards, ctx.mode, ctx.st):
        try:
            listing_short.tick(ctx, _ls_api())
        except Exception as e:
            if _emit_throttled(ctx, {"type": "error", "lane": listing_short.LANE_TAG, "err": f"{type(e).__name__}: {e}"}):
                print(f"[{listing_short.LANE_TAG}] err {type(e).__name__}: {e}")
    elif getattr(ctx, "ls_diag", None) is not None:
        ctx.ls_diag = None
    if _b1_active(ctx.guards, ctx.mode, ctx.st) and not _b1_yields(ctx):
        try:
            soxl_b1.tick(ctx, _b1_api())
        except Exception as e:
            if _emit_throttled(ctx, {"type": "error", "lane": soxl_b1.LANE_TAG, "err": f"{type(e).__name__}: {e}"}):
                print(f"[{soxl_b1.LANE_TAG}] err {type(e).__name__}: {e}")
    elif getattr(ctx, "b1_diag", None) is not None:
        ctx.b1_diag = None
    if _avg_active(ctx.guards, ctx.mode, ctx.st):
        try:
            soxl_avg.tick(ctx, _avg_api())
        except Exception as e:
            if _emit_throttled(ctx, {"type": "error", "lane": soxl_avg.LANE_TAG, "err": f"{type(e).__name__}: {e}"}):
                print(f"[{soxl_avg.LANE_TAG}] err {type(e).__name__}: {e}")
    elif getattr(ctx, "avg_diag", None) is not None:
        ctx.avg_diag = None
    _refresh_equity_paper(ctx, diag)
    _write_heartbeat(ctx, diag)
    save_state(ctx.state_path, ctx.st)
    _print_proof_of_life(ctx, diag)


def run(specs, mode, webhook, key, secret, interval_s=60, portfolio_path=None, accounts=None):
    if not accounts:
        ctxs = [_bootstrap(specs, mode, webhook, key, secret, portfolio_path)]
    else:
        ctxs, shared = [], None
        for i, a in enumerate(accounts):
            try:
                ctx = _bootstrap(specs, mode, a.get("webhook") or webhook, a["key"], a["secret"],
                                 portfolio_path, acct_tag=("" if i == 0 else a["tag"]),
                                 risk_scale=a.get("risk_scale", 1.0), shared=shared)
            except Exception as e:
                if i == 0:
                    raise
                msg = f"🛑 帳戶 [{a['tag']}] bootstrap 失敗({type(e).__name__}: {str(e)[:120]})→ 本次啟動跳過該帳戶,其餘照跑"
                print(f"  [accounts] {msg}")
                discord_push(a.get("webhook") or webhook, msg)
                if ctxs:
                    try:
                        ctxs[0].emit({"type": "acct_bootstrap_error", "acct": a["tag"],
                                      "err": f"{type(e).__name__}: {str(e)[:200]}"})
                    except Exception:
                        pass
                continue
            if shared is None:
                shared = types.SimpleNamespace(filt=ctx.filt, wsk=ctx.wsk)
            ctxs.append(ctx)
    multi = len(ctxs) > 1
    if multi:
        for ctx in ctxs:
            ctx.cmd_broadcast_only = True
    while True:
        _bump_tick_seq()
        cmd_obj = _read_bot_command(ctxs[0].cmd_path) if multi else None
        for ctx in ctxs:
            if cmd_obj is not None:
                ctx.pending_cmd = cmd_obj
            try:
                _tick(ctx)
            except Exception as e:
                if not multi and not _b1_active(ctx.guards, ctx.mode, ctx.st) and not _avg_active(ctx.guards, ctx.mode, ctx.st):
                    raise
                _atag = ctx.acct_tag or "main"
                print(f"[{_atag}] tick err {type(e).__name__}: {e}")
                try:
                    ctx.emit({"type": "tick_error", "acct": _atag,
                              "err": f"{type(e).__name__}: {e}"})
                except Exception:
                    pass
                if not getattr(ctx, "tick_err_pushed", False):
                    ctx.tick_err_pushed = True
                    discord_push(ctx.webhook, f"🛑 [{_atag}] tick 連續失敗中(首報):{type(e).__name__}: {str(e)[:120]}")
                continue
            if getattr(ctx, "tick_err_pushed", False):
                ctx.tick_err_pushed = False
                discord_push(ctx.webhook, f"🟢 [{ctx.acct_tag or 'main'}] tick 已恢復")
        time.sleep(_sleep_s(ctxs, interval_s))


def _read_bot_command(cmd_path):
    if not os.path.exists(cmd_path):
        return None
    try:
        with open(cmd_path, encoding="utf-8") as f:
            obj = json.load(f)
        os.remove(cmd_path)
        return obj
    except Exception:
        return None


def _close_notify(emit, webhook, st, sid, sym, pos, reason, pnl, fund=0.0, actual=False, pending=False, masked=False, notional=0.0,
                  tid=None, booked=True, acct="", slip_used=None):
    roi = (st["equity"] / st["start_equity"] - 1.0) * 100 if st.get("start_equity") else 0.0
    side_txt = "LONG" if pos["dir"] == 1 else "SHORT"
    _atag = f"[{acct}]" if acct else ""
    label = "已實現損益" if actual else ("估計損益(待對帳)" if pending else "估計損益")
    extra = {} if booked else {"booked": False}
    if tid:
        extra["tid"] = tid
    if slip_used is not None:
        extra["slip_used"] = slip_used
    emit({"type": "close", "lane": sid, "symbol": sym, "reason": reason, "pnl_actual": bool(actual),
          ("pnl" if actual else "pnl_est"): round(pnl, 4), "funding": round(fund, 4), "equity": round(st["equity"], 2),
          "notional": round(float(notional), 2), **extra})
    if masked:
        discord_push(webhook, _atag + pt_guards.mask_close_push(sym, side_txt, reason, pnl, pos.get("notional") or 0.0, roi, True))
        discord_push(webhook, f"{_atag}💰 ROI {roi:+.2f}%(自起始)")
    else:
        discord_push(webhook, f"{_atag}📕 [CLOSE] {sym} {side_txt} {reason} | {label} {pnl:+.2f} USDT(含資費 {fund:+.3f})")
        discord_push(webhook, f"{_atag}💰 帳戶總權益 {st['equity']:.2f} USDT | ROI {roi:+.2f}%(自起始)")


def load_specs(path):
    obj = json.load(open(path, encoding="utf-8"))
    return obj.get("portfolio", obj if isinstance(obj, list) else [])


def validate_champion_specs(specs, emit, guards=None, weekend_lane_ids=None):
    for s in specs:
        sid = s.get("id", s.get("strategy", "?"))
        try:
            qr_core.assert_spec_keys(s)
        except Exception as e:
            emit({"type": "champion_spec_warn", "lane": sid, "check": "spec_keys", "err": str(e)[:200]})
        try:
            qr_core.assert_exit_parity(s)
        except Exception as e:
            emit({"type": "champion_spec_warn", "lane": sid, "check": "exit_parity", "err": str(e)[:200]})
        try:
            rp = float(s.get("risk_pct", 0.005))
            if rp > MAX_RISK_PCT:
                emit({"type": "champion_spec_warn", "lane": sid, "check": "risk_pct_clamped",
                      "original": rp, "clamped_to": MAX_RISK_PCT})
                s["risk_pct"] = MAX_RISK_PCT
        except (TypeError, ValueError) as e:
            emit({"type": "champion_spec_warn", "lane": sid, "check": "risk_pct_invalid",
                  "err": str(e)[:200]})
        dz = s.get("dead_zone_calendar")
        if dz:
            if dz != "us_weekend":
                emit({"type": "champion_spec_warn", "lane": sid, "check": "dead_zone_unknown_value",
                      "value": str(dz)[:50]})
            if not _QR_HAS_DZ:
                emit({"type": "champion_spec_warn", "lane": sid, "check": "dead_zone_qr_core_stale",
                      "err": "research checkout 缺 held_live_bars/is_weekend_dead_zone_ms → 此 lane 退回舊式計時"})
            if guards is not None and not guards.get("weekend_no_new"):
                emit({"type": "champion_spec_warn", "lane": sid, "check": "dead_zone_entry_asymmetry",
                      "err": "帶 dead_zone_calendar 但 guards.weekend_no_new=OFF → 回測擋週末進場、實盤沒擋"})
            if weekend_lane_ids and sid in weekend_lane_ids:
                emit({"type": "champion_spec_warn", "lane": sid, "check": "dead_zone_on_weekend_lane",
                      "err": "週末專用 lane 帶死區 key=在唯一交易窗凍結 hold 計時,必為誤設"})


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--portfolio", default=os.path.join(RESEARCH_DIR, "research_out", "stock_portfolio.json"))
    ap.add_argument("--mode", choices=["paper", "real"], default="paper")
    ap.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()
    accounts, webhook = load_accounts()
    key, secret = accounts[0]["key"], accounts[0]["secret"]
    if args.mode == "real" and (not key or not secret):
        print("real mode needs config.ini api_key/api_secret; abort."); sys.exit(1)
    specs = load_specs(args.portfolio)
    multi = accounts if (args.mode == "real" and len(accounts) > 1) else None
    if multi:
        _parts = [a["tag"] + (f"(x{a['risk_scale']})" if a["risk_scale"] != 1.0 else "") for a in multi]
        print(f"[accounts] 多帳戶鏡像:{', '.join(_parts)}")
    run(specs, args.mode, webhook, key, secret, args.interval, portfolio_path=args.portfolio,
        accounts=multi)


if __name__ == "__main__":
    main()
