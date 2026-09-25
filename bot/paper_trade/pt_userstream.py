# -*- coding: utf-8 -*-
import json
import re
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


LISTENKEY_GONE_CODE = "-1125"

KEEPALIVE_ESCALATE_N = 3


def is_listenkey_gone(err_text):
    return re.search(re.escape(LISTENKEY_GONE_CODE) + r"(?!\d)", str(err_text or "")) is not None


class UserStream:

    def __init__(self, bx, emit, connect_timeout=10.0, read_timeout=65.0, keepalive_retry_s=300.0):
        self.bx, self.emit = bx, emit
        self.events = deque(maxlen=2000)
        self._stop = threading.Event()
        self._thread = None
        self._last_keepalive = 0.0
        self.listen_key = None
        self.connect_timeout = float(connect_timeout)
        self.read_timeout = float(read_timeout)
        self.keepalive_retry_s = float(keepalive_retry_s)
        self.keepalive_fail_n = 0
        self._reconnect_requested = threading.Event()

    @property
    def keepalive_degraded(self):
        return self.keepalive_fail_n >= KEEPALIVE_ESCALATE_N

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

    def maybe_keepalive(self, every_s=1800, now=None):
        if not self.listen_key:
            return
        now = time.time() if now is None else float(now)
        if now - self._last_keepalive < every_s:
            return
        try:
            keepalive_listen_key(self.bx)
        except Exception as e:
            self._on_keepalive_fail(e, now, every_s)
            return
        self._last_keepalive = now
        self.keepalive_fail_n = 0
        self.emit({"type": "userstream_keepalive"})

    def _on_keepalive_fail(self, err, now, every_s):
        err_s = str(err)[:160]
        renew_err = None
        if is_listenkey_gone(str(err)):
            try:
                new_key = get_listen_key(self.bx)
                renew_err = None if new_key else "empty listenKey"
            except Exception as e2:
                new_key, renew_err = None, str(e2)[:120]
            if new_key:
                self.listen_key = new_key
                self._reconnect_requested.set()
                self._last_keepalive = now
                self.emit({"type": "userstream_listenkey_renewed", "err": err_s,
                           "retries_before": self.keepalive_fail_n})
                self.keepalive_fail_n = 0
                return
        self.keepalive_fail_n += 1
        self._last_keepalive = now - every_s + self.keepalive_retry_s
        ev = {"type": "userstream_keepalive_err", "err": err_s, "retries": self.keepalive_fail_n,
              "retry_in_s": round(self.keepalive_retry_s, 1),
              "escalate": self.keepalive_degraded}
        if renew_err:
            ev["renew_err"] = renew_err
        self.emit(ev)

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
                self._reconnect_requested.clear()
                ws = websocket.create_connection(FSTREAM + self.listen_key, timeout=self.connect_timeout)
                ws.settimeout(self.read_timeout)
                self.emit({"type": "userstream_connected"})
                backoff = 1.0
                while not self._stop.is_set():
                    if self._reconnect_requested.is_set():
                        self.emit({"type": "userstream_rebind", "reason": "listenkey_renewed"})
                        try:
                            ws.close()
                        except Exception:
                            pass
                        break
                    try:
                        msg = ws.recv()
                    except (websocket.WebSocketTimeoutException, socket.timeout):
                        if self._reconnect_requested.is_set():
                            continue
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
                        except Exception as e:
                            self.emit({"type": "userstream_expired_renew_err", "err": str(e)[:160]})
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
    global LISTENKEY_GONE_CODE, KEEPALIVE_ESCALATE_N
    import os
    import sys
    import types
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

    ERR_1125 = RuntimeError('HTTP 400 PUT /fapi/v1/listenKey -> {"code":-1125,"msg":"This listenKey does not exist"}')
    ERR_503 = RuntimeError("HTTP 503 PUT /fapi/v1/listenKey -> <html>Service Unavailable</html>")

    class FakeBx:
        def __init__(self, put_errs=(), post_keys=()):
            self.calls, self.put_errs, self.post_keys = [], list(put_errs), list(post_keys)

        def _req(self, method, path, params, signed=False, api_key=False):
            self.calls.append((method, path))
            if method == "PUT":
                r = self.put_errs.pop(0) if self.put_errs else None
                if isinstance(r, Exception):
                    raise r
                return {}
            if method == "POST":
                r = self.post_keys.pop(0) if self.post_keys else "kNEW"
                if isinstance(r, Exception):
                    raise r
                return {"listenKey": r} if r else {}
            return {}

        def n(self, m):
            return sum(1 for c in self.calls if c[0] == m)

    def _mk(put_errs=(), post_keys=(), **kw):
        ev = []
        us = UserStream(FakeBx(put_errs, post_keys), ev.append, **kw)
        us.listen_key, us._last_keepalive = "k0", 0.0
        return us, us.bx, ev

    T0 = 1_000_000.0
    ok.append(("gone: exact/with-space/boundary", is_listenkey_gone(str(ERR_1125))
               and is_listenkey_gone('{"code": -1125, "msg": "x"}')
               and not is_listenkey_gone("-11250") and not is_listenkey_gone("") and not is_listenkey_gone(None)))
    us, bx, ev = _mk(put_errs=[ERR_1125], post_keys=["k1"])
    us.maybe_keepalive(now=T0)
    ok.append(("-1125 -> POST called", bx.calls == [("PUT", "/fapi/v1/listenKey"), ("POST", "/fapi/v1/listenKey")]))
    ok.append(("-1125 -> listen_key updated", us.listen_key == "k1"))
    ok.append(("-1125 -> renewed event only", [e["type"] for e in ev] == ["userstream_listenkey_renewed"]))
    ok.append(("-1125 -> reconnect flag set + retries 0", us._reconnect_requested.is_set() and us.keepalive_fail_n == 0))
    us.maybe_keepalive(now=T0 + 1799)
    ok.append(("-1125 -> next keepalive not before every_s", bx.n("PUT") == 1))
    us.maybe_keepalive(now=T0 + 1800)
    ok.append(("-1125 -> next keepalive at every_s", bx.n("PUT") == 2 and ev[-1]["type"] == "userstream_keepalive"))
    us, bx, ev = _mk(put_errs=[ERR_1125], post_keys=["k1"])
    seen = {}
    _orig_set = us._reconnect_requested.set

    def _spy_set():
        seen["key_at_set"] = us.listen_key
        _orig_set()

    us._reconnect_requested.set = _spy_set
    us.maybe_keepalive(now=T0)
    ok.append(("-1125 -> listen_key assigned BEFORE flag set (thread order)",
               seen.get("key_at_set") == "k1" and us._reconnect_requested.is_set()))
    _src = open(os.path.abspath(__file__), encoding="utf-8").read()
    _ord_old = "                self.listen_key = new_key\n                self._reconnect_requested.set()\n"
    _ord_new = "                self._reconnect_requested.set()\n                self.listen_key = new_key\n"
    _swapped = types.ModuleType("pt_userstream_swapped")
    exec(compile(_src.replace(_ord_old, _ord_new), "pt_userstream_swapped", "exec"), _swapped.__dict__)
    us2 = _swapped.UserStream(FakeBx([ERR_1125], ["k1"]), lambda e: None)
    us2.listen_key, us2._last_keepalive = "k0", 0.0
    seen2 = {}
    _orig_set2 = us2._reconnect_requested.set

    def _spy_set2():
        seen2["key_at_set"] = us2.listen_key
        _orig_set2()

    us2._reconnect_requested.set = _spy_set2
    us2.maybe_keepalive(now=T0)
    ok.append(("fail-inject: swapped order -> spy sees OLD key (thread-order test bites)",
               _src.count(_ord_old) == 1 and seen2.get("key_at_set") == "k0" and us2.listen_key == "k1"))
    us, bx, ev = _mk(put_errs=[ERR_503, ERR_503, ERR_503])
    us.maybe_keepalive(now=T0)
    ok.append(("503 -> err event retries=1", bx.n("PUT") == 1 and ev[-1]["type"] == "userstream_keepalive_err"
               and ev[-1].get("retries") == 1 and ev[-1].get("retry_in_s") == 300.0))
    ok.append(("503 -> retries=1 emitted but escalate=False", ev[-1].get("escalate") is False and not us.keepalive_degraded))
    for dt in (60, 120, 180, 240, 299):
        us.maybe_keepalive(now=T0 + dt)
    ok.append(("503 -> no PUT within 5 min", bx.n("PUT") == 1 and len(ev) == 1))
    us.maybe_keepalive(now=T0 + 300)
    ok.append(("503 -> retry at +300 retries=2", bx.n("PUT") == 2 and ev[-1].get("retries") == 2))
    ok.append(("503 -> retries=2 emitted but escalate=False", ev[-1].get("escalate") is False and not us.keepalive_degraded))
    us.maybe_keepalive(now=T0 + 600)
    ok.append(("503 -> retries=3 still emitted", bx.n("PUT") == 3 and ev[-1].get("retries") == 3 and len(ev) == 3))
    ok.append(("503 -> retries=3 escalate=True + keepalive_degraded", ev[-1].get("escalate") is True and us.keepalive_degraded))
    us.maybe_keepalive(now=T0 + 900)
    ok.append(("503 -> success resets retries", bx.n("PUT") == 4 and ev[-1]["type"] == "userstream_keepalive"
               and us.keepalive_fail_n == 0 and us._last_keepalive == T0 + 900))
    ok.append(("503 -> success clears keepalive_degraded", not us.keepalive_degraded))
    us.maybe_keepalive(now=T0 + 900 + 1799)
    us.maybe_keepalive(now=T0 + 900 + 1800)
    ok.append(("503 -> schedule back to every_s after success", bx.n("PUT") == 5 and bx.n("POST") == 0))
    us, bx, ev = _mk(put_errs=[ERR_503], keepalive_retry_s=100)
    us.maybe_keepalive(now=T0)
    us.maybe_keepalive(now=T0 + 99)
    n99 = bx.n("PUT")
    us.maybe_keepalive(now=T0 + 100)
    ok.append(("custom retry_s=100 honored; default=300", n99 == 1 and bx.n("PUT") == 2
               and UserStream(FakeBx(), ev.append).keepalive_retry_s == 300.0))
    us, bx, ev = _mk(put_errs=[ERR_1125, ERR_1125], post_keys=[RuntimeError("HTTP 503 POST /fapi/v1/listenKey -> x"), None])
    us.maybe_keepalive(now=T0)
    ok.append(("-1125 + POST raises -> general path", us.listen_key == "k0" and not us._reconnect_requested.is_set()
               and ev[-1]["type"] == "userstream_keepalive_err" and ev[-1].get("retries") == 1
               and "503" in str(ev[-1].get("renew_err", ""))))
    us.maybe_keepalive(now=T0 + 299)
    us.maybe_keepalive(now=T0 + 300)
    ok.append(("-1125 + POST empty -> general path retries=2", bx.n("PUT") == 2 and bx.n("POST") == 2
               and us.listen_key == "k0" and ev[-1].get("retries") == 2 and ev[-1].get("renew_err") == "empty listenKey"))
    us, bx, ev = _mk()
    us.maybe_keepalive()
    ok.append(("maybe_keepalive() no-arg uses wall clock", bx.n("PUT") == 1 and ev[-1]["type"] == "userstream_keepalive"))
    _saved_code = LISTENKEY_GONE_CODE
    LISTENKEY_GONE_CODE = "-999999"
    try:
        us, bx, ev = _mk(put_errs=[ERR_1125], post_keys=["k1"])
        us.maybe_keepalive(now=T0)
        neg_1125 = not (us.listen_key == "k1")
        ok.append(("fail-inject: no-match -> falls to general path", neg_1125 and bx.n("POST") == 0
                   and ev[-1]["type"] == "userstream_keepalive_err" and ev[-1].get("retries") == 1))
    finally:
        LISTENKEY_GONE_CODE = _saved_code
    ok.append(("fail-inject restored", is_listenkey_gone(str(ERR_1125))))
    _saved_n = KEEPALIVE_ESCALATE_N
    KEEPALIVE_ESCALATE_N = 999
    try:
        us, bx, ev = _mk(put_errs=[ERR_503] * 3)
        for dt in (0, 300, 600):
            us.maybe_keepalive(now=T0 + dt)
        ok.append(("fail-inject: threshold 999 -> retries=3 NOT escalated", ev[-1].get("retries") == 3
                   and ev[-1].get("escalate") is False and not us.keepalive_degraded))
    finally:
        KEEPALIVE_ESCALATE_N = _saved_n
    ok.append(("fail-inject restored: default threshold 3", KEEPALIVE_ESCALATE_N == 3))
    us, bx, ev = _mk(put_errs=[ERR_503, ERR_503, ERR_503, ERR_1125], post_keys=["k1"])
    for dt in (0, 300, 600, 900):
        us.maybe_keepalive(now=T0 + dt)
    ok.append(("degraded -> -1125 renew clears keepalive_degraded", us.keepalive_degraded is False
               and ev[-1]["type"] == "userstream_listenkey_renewed" and ev[-1].get("retries_before") == 3
               and us.listen_key == "k1" and bx.n("POST") == 1))


    class _FakeTimeout(Exception):
        pass

    class _FakeWS:
        def __init__(self, url, script):
            self.url, self.closed, self.script = url, False, script

        def settimeout(self, t):
            pass

        def ping(self):
            pass

        def recv(self):
            if self.script:
                return self.script.pop(0)
            time.sleep(0.005)
            raise _FakeTimeout()

        def close(self, *a, **k):
            self.closed = True

    conns, scripts = [], {}

    def _fake_connect(url, timeout=None):
        ws = _FakeWS(url, scripts.pop(url.rsplit("/", 1)[-1], []))
        conns.append(ws)
        return ws

    def _wait(cond, timeout=2.0):
        t_end = time.time() + timeout
        while time.time() < t_end:
            if cond():
                return True
            time.sleep(0.005)
        return cond()

    _saved_mod = sys.modules.get("websocket")
    sys.modules["websocket"] = types.SimpleNamespace(create_connection=_fake_connect, WebSocketTimeoutException=_FakeTimeout)
    try:
        rev = []
        rus = UserStream(FakeBx(post_keys=[RuntimeError("HTTP 503 POST /fapi/v1/listenKey -> x")]), rev.append, read_timeout=0.05)
        rus.listen_key = "kA"
        scripts["kA"] = [json.dumps({"e": "listenKeyExpired", "E": 3})]
        th = threading.Thread(target=rus._run, daemon=True)
        th.start()
        _wait(lambda: len(conns) >= 2)
        ok.append(("reader expired + renew-fail -> fail-visible, reconnect same key", len(conns) == 2
                   and conns[1].url.endswith("/kA") and rus.listen_key == "kA"
                   and any(e["type"] == "userstream_expired_renew_err" for e in rev)))
        time.sleep(0.1)
        ok.append(("reader no rebind without flag (neg)", len(conns) == 2 and not conns[1].closed))
        rus.listen_key = "kB"
        rus._reconnect_requested.set()
        _wait(lambda: len(conns) >= 3)
        ok.append(("reader rebind -> old closed, new key, flag cleared", len(conns) == 3 and conns[1].closed
                   and conns[2].url.endswith("/kB") and not rus._reconnect_requested.is_set()
                   and any(e["type"] == "userstream_rebind" for e in rev)))
        time.sleep(0.1)
        ok.append(("reader rebind exactly once, not an error reconnect", len(conns) == 3
                   and not any(e["type"] == "userstream_reconnect" for e in rev)))
        rus.stop()
        th.join(2.0)
        ok.append(("reader stops", not th.is_alive()))
    finally:
        if _saved_mod is None:
            sys.modules.pop("websocket", None)
        else:
            sys.modules["websocket"] = _saved_mod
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
