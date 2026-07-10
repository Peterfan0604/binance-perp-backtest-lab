# -*- coding: utf-8 -*-
import json
import socket
import threading
import time
from collections import deque

FSTREAM = "wss://fstream.binance.com/ws/"


def on_idle_timeout(ws):
    try:
        ws.ping()
        return "continue"
    except Exception:
        return "reconnect"


def reduce_event(raw):
    try:
        e = raw.get("e")
        if e == "ORDER_TRADE_UPDATE":
            o = raw.get("o", {})
            return {"kind": "order", "symbol": o.get("s"), "client_id": o.get("c"),
                    "status": o.get("X"), "exec_type": o.get("x"), "side": o.get("S"),
                    "position_side": o.get("ps"), "order_type": o.get("o"),
                    "filled_qty": float(o.get("z", 0) or 0), "avg_price": float(o.get("ap", 0) or 0),
                    "realized_pnl": float(o.get("rp", 0) or 0), "ts": raw.get("E")}
        if e == "ACCOUNT_UPDATE":
            a = raw.get("a", {})
            pos = [{"symbol": p.get("s"), "position_side": p.get("ps"),
                    "amt": float(p.get("pa", 0) or 0), "entry": float(p.get("ep", 0) or 0)}
                   for p in a.get("P", [])]
            return {"kind": "account", "reason": a.get("m"), "positions": pos, "ts": raw.get("E")}
        if e == "listenKeyExpired":
            return {"kind": "expired", "ts": raw.get("E")}
        return None
    except Exception as ex:
        return {"kind": "parse_error", "err": f"{type(ex).__name__}: {ex}"}


def lane_close_hint(rec, tracked_symbol_sides):
    if not rec or rec.get("kind") != "order" or rec.get("status") != "FILLED":
        return None
    if rec.get("order_type") not in ("STOP_MARKET", "TAKE_PROFIT_MARKET", "LIMIT", "STOP", "TAKE_PROFIT"):
        return None
    key = (rec.get("symbol"), rec.get("position_side") or "BOTH")
    return key if key in tracked_symbol_sides else None


def get_listen_key(bx):
    d = bx._req("POST", "/fapi/v1/listenKey", {}, signed=False, api_key=True)
    return d.get("listenKey")


def keepalive_listen_key(bx):
    return bx._req("PUT", "/fapi/v1/listenKey", {}, signed=False, api_key=True)


class UserStream:

    def __init__(self, bx, emit, connect_timeout=10.0, read_timeout=65.0):
        self.bx, self.emit = bx, emit
        self.events = deque(maxlen=2000)
        self._stop = threading.Event()
        self._thread = None
        self._last_keepalive = 0.0
        self.listen_key = None
        self.connect_timeout = float(connect_timeout)
        self.read_timeout = float(read_timeout)

    def start(self):
        try:
            import websocket
        except ImportError:
            raise ImportError("userstream=on 需要 `pip install websocket-client`;"
                              "未安裝 → 維持輪詢模式(行為同旗標 OFF)")
        self.listen_key = get_listen_key(self.bx)
        if not self.listen_key:
            raise RuntimeError("listenKey 取得失敗")
        self._last_keepalive = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True, name="pt_userstream")
        self._thread.start()
        return self.listen_key

    def maybe_keepalive(self, every_s=1800):
        if self.listen_key and time.time() - self._last_keepalive >= every_s:
            try:
                keepalive_listen_key(self.bx)
                self._last_keepalive = time.time()
                self.emit({"type": "userstream_keepalive"})
            except Exception as e:
                self.emit({"type": "userstream_keepalive_err", "err": str(e)[:160]})

    def drain(self):
        out = []
        while self.events:
            out.append(self.events.popleft())
        return out

    def stop(self):
        self._stop.set()

    def _run(self):
        import websocket
        backoff = 1.0
        while not self._stop.is_set():
            try:
                ws = websocket.create_connection(FSTREAM + self.listen_key, timeout=self.connect_timeout)
                ws.settimeout(self.read_timeout)
                self.emit({"type": "userstream_connected"})
                backoff = 1.0
                while not self._stop.is_set():
                    try:
                        msg = ws.recv()
                    except (websocket.WebSocketTimeoutException, socket.timeout):
                        if on_idle_timeout(ws) == "continue":
                            continue
                        raise
                    rec = reduce_event(json.loads(msg))
                    if rec is None:
                        continue
                    if rec["kind"] == "expired":
                        self.emit({"type": "userstream_expired"})
                        try:
                            self.listen_key = get_listen_key(self.bx) or self.listen_key
                        except Exception:
                            pass
                        break
                    self.events.append(rec)
            except Exception as e:
                if self._stop.is_set():
                    break
                self.emit({"type": "userstream_reconnect", "err": f"{type(e).__name__}: {str(e)[:120]}",
                           "sleep_s": round(backoff, 1)})
                time.sleep(backoff)
                backoff = min(60.0, backoff * 2)


def selftest():
    import sys
    ok = []
    otu = {"e": "ORDER_TRADE_UPDATE", "E": 1,
           "o": {"s": "MUUSDT", "c": "pt-ab-1-sl", "X": "FILLED", "x": "TRADE", "S": "SELL",
                 "ps": "LONG", "o": "STOP_MARKET", "z": "10", "ap": "99.5", "rp": "-12.3"}}
    r = reduce_event(otu)
    ok.append(("order reduce", r["kind"] == "order" and r["client_id"] == "pt-ab-1-sl"
               and r["filled_qty"] == 10.0 and r["realized_pnl"] == -12.3))
    ok.append(("close hint hit", lane_close_hint(r, {("MUUSDT", "LONG")}) == ("MUUSDT", "LONG")))
    ok.append(("close hint side-miss", lane_close_hint(r, {("MUUSDT", "SHORT")}) is None))
    r_new = reduce_event({"e": "ORDER_TRADE_UPDATE", "E": 1, "o": {**otu["o"], "o": "MARKET", "X": "FILLED"}})
    ok.append(("entry not close-hint", lane_close_hint(r_new, {("MUUSDT", "LONG")}) is None))
    r_partial = reduce_event({"e": "ORDER_TRADE_UPDATE", "E": 1, "o": {**otu["o"], "X": "PARTIALLY_FILLED"}})
    ok.append(("partial not hint", lane_close_hint(r_partial, {("MUUSDT", "LONG")}) is None))
    acc = reduce_event({"e": "ACCOUNT_UPDATE", "E": 2, "a": {"m": "ORDER",
                        "P": [{"s": "MUUSDT", "ps": "LONG", "pa": "0", "ep": "0"}]}})
    ok.append(("account reduce", acc["kind"] == "account" and acc["positions"][0]["amt"] == 0.0))
    ok.append(("expired", reduce_event({"e": "listenKeyExpired", "E": 3})["kind"] == "expired"))
    ok.append(("ignore other", reduce_event({"e": "MARGIN_CALL"}) is None))
    ok.append(("parse_error fail-visible", reduce_event({"e": "ORDER_TRADE_UPDATE", "o": {"z": "abc"}})["kind"] == "parse_error"))
    class _WSAlive:
        def ping(self):
            return None

    class _WSDead:
        def ping(self):
            raise OSError("socket dead")

    ok.append(("idle_timeout ping-ok->continue", on_idle_timeout(_WSAlive()) == "continue"))
    ok.append(("idle_timeout ping-fail->reconnect (fail-inject)", on_idle_timeout(_WSDead()) == "reconnect"))
    neg = (lane_close_hint(r, {("MUUSDT", "LONG")}) is not None)
    npass = sum(1 for _l, o in ok if o)
    for label, o in ok:
        if not o:
            print(f"  [FAIL] {label}")
    total = len(ok) + 1
    print(f"pt_userstream selftest: {npass + (1 if neg else 0)}/{total} 通過")
    print("  結論:", "OK [OK]" if (npass == len(ok) and neg) else "FAILED [X]")
    return 0 if (npass == len(ok) and neg) else 1


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(selftest())
