# -*- coding: utf-8 -*-
import json
import socket
import threading
import time
from collections import deque

FSTREAM = "wss://fstream.binance.com/ws/"

KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time"]


def on_idle_timeout(ws):
    try:
        ws.ping()
        return "continue"
    except Exception:
        return "reconnect"


def reduce_kline_event(raw):
    try:
        if raw.get("e") != "kline":
            return None
        k = raw.get("k", {})
        bar = {
            "open_time": int(k["t"]),
            "open": float(k["o"]),
            "high": float(k["h"]),
            "low": float(k["l"]),
            "close": float(k["c"]),
            "volume": float(k["v"]),
            "close_time": int(k["T"]),
        }
        return {"symbol": raw.get("s") or k.get("s"), "interval": k.get("i"),
                "closed": bool(k.get("x")), "bar": bar}
    except Exception as ex:
        return {"kind": "parse_error", "err": f"{type(ex).__name__}: {ex}"}


def merge_closed_bar(buf, bar, maxlen=400):
    if not bar:
        return buf, False
    ot = bar["open_time"]
    out = list(buf)
    if out and ot == out[-1]["open_time"]:
        if out[-1] == bar:
            return out, False
        out[-1] = bar
        return out, True
    if out and ot < out[-1]["open_time"]:
        for i, b in enumerate(out):
            if b["open_time"] == ot:
                if out[i] == bar:
                    return out, False
                out[i] = bar
                return out, True
        return out, False
    out.append(bar)
    if len(out) > maxlen:
        out = out[-maxlen:]
    return out, True


def is_fresh(last_ts, now, stale_after):
    if last_ts is None:
        return False
    return (now - last_ts) <= stale_after


def bars_to_df(buf):
    import pandas as pd
    if not buf:
        return pd.DataFrame(columns=KLINE_COLS)
    df = pd.DataFrame(buf, columns=KLINE_COLS).copy()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    return df


def parity_check(ws_df, rest_df, cols=None):
    cols = cols or KLINE_COLS
    ws_by = {int(r["open_time"]): r for _, r in ws_df.iterrows()} if len(ws_df) else {}
    rest_by = {int(r["open_time"]): r for _, r in rest_df.iterrows()} if len(rest_df) else {}
    common = sorted(set(ws_by) & set(rest_by))
    mism = []
    for ot in common:
        w, r = ws_by[ot], rest_by[ot]
        for c in cols:
            wv, rv = w[c], r[c]
            if c in ("open_time", "close_time"):
                eq = int(wv) == int(rv)
            else:
                eq = float(wv) == float(rv)
            if not eq:
                mism.append({"open_time": ot, "col": c, "ws": wv, "rest": rv})
    return {"ok": (len(mism) == 0 and len(common) > 0), "compared": len(common), "mismatches": mism}


def stream_name(symbol, interval):
    return f"{symbol.lower()}@kline_{interval}"


class WSKlineManager:

    def __init__(self, pairs, rest_fetch, emit=None, maxlen=400, stale_after=90.0,
                 connect_timeout=10.0, read_timeout=65.0):
        self.pairs = list(pairs)
        self.rest_fetch = rest_fetch
        self.emit = emit or (lambda o: None)
        self.maxlen = maxlen
        self.stale_after = float(stale_after)
        self.connect_timeout = float(connect_timeout)
        self.read_timeout = float(read_timeout)
        self._lock = threading.Lock()
        self._buf = {}
        self._forming = {}
        self._last_msg = {}
        self._stop = threading.Event()
        self._threads = []
        self._seeded = set()

    def seed(self):
        for sym, itv in self.pairs:
            try:
                df = self.rest_fetch(sym, itv, self.maxlen)
                bars = [
                    {"open_time": int(r.open_time), "open": float(r.open), "high": float(r.high),
                     "low": float(r.low), "close": float(r.close), "volume": float(r.volume),
                     "close_time": int(r.close_time)}
                    for r in df.itertuples(index=False)
                ]
                with self._lock:
                    self._buf[(sym, itv)] = bars[-self.maxlen:]
                    self._seeded.add((sym, itv))
                self.emit({"type": "wsk_seeded", "symbol": sym, "interval": itv, "bars": len(bars)})
            except Exception as e:
                self.emit({"type": "wsk_seed_err", "symbol": sym, "interval": itv, "err": str(e)[:160]})

    def start(self):
        try:
            import websocket
        except ImportError:
            raise ImportError("kline_source=ws 需要 `pip install websocket-client`;"
                              "未安裝 → 維持 REST K 線(行為同 kline_source=rest)")
        self.seed()
        for sym, itv in self.pairs:
            t = threading.Thread(target=self._run_pair, args=(sym, itv), daemon=True,
                                 name=f"pt_wsk-{sym}-{itv}")
            t.start()
            self._threads.append(t)
        return True

    def stop(self):
        self._stop.set()

    def get_klines_df(self, symbol, interval, limit=400, now=None):
        now = time.monotonic() if now is None else now
        key = (symbol, interval)
        with self._lock:
            buf = list(self._buf.get(key, []))
            forming = self._forming.get(key)
            last_ts = self._last_msg.get(key)
        if not is_fresh(last_ts, now, self.stale_after):
            return None
        if len(buf) < 2:
            return None
        if forming and (not buf or forming["open_time"] > buf[-1]["open_time"]):
            buf = buf + [forming]
        df = bars_to_df(buf[-limit:])
        return df

    def _run_pair(self, sym, itv):
        import websocket
        backoff = 1.0
        url = FSTREAM + stream_name(sym, itv)
        while not self._stop.is_set():
            try:
                ws = websocket.create_connection(url, timeout=self.connect_timeout)
                ws.settimeout(self.read_timeout)
                self.emit({"type": "wsk_connected", "symbol": sym, "interval": itv})
                try:
                    df = self.rest_fetch(sym, itv, self.maxlen)
                    with self._lock:
                        for r in df.itertuples(index=False):
                            bar = {"open_time": int(r.open_time), "open": float(r.open),
                                   "high": float(r.high), "low": float(r.low), "close": float(r.close),
                                   "volume": float(r.volume), "close_time": int(r.close_time)}
                            nb, _ = merge_closed_bar(self._buf.get((sym, itv), []), bar, self.maxlen)
                            self._buf[(sym, itv)] = nb
                except Exception as e:
                    self.emit({"type": "wsk_reseed_err", "symbol": sym, "interval": itv, "err": str(e)[:120]})
                backoff = 1.0
                while not self._stop.is_set():
                    try:
                        msg = ws.recv()
                    except (websocket.WebSocketTimeoutException, socket.timeout):
                        if on_idle_timeout(ws) == "continue":
                            continue
                        raise
                    rec = reduce_kline_event(json.loads(msg))
                    if not rec or rec.get("kind") == "parse_error":
                        if rec and rec.get("kind") == "parse_error":
                            self.emit({"type": "wsk_parse_error", "symbol": sym, "err": rec.get("err")})
                        continue
                    bar = rec["bar"]
                    key = (sym, itv)
                    with self._lock:
                        self._last_msg[key] = time.monotonic()
                        if rec["closed"]:
                            nb, changed = merge_closed_bar(self._buf.get(key, []), bar, self.maxlen)
                            self._buf[key] = nb
                            f = self._forming.get(key)
                            if f and f["open_time"] <= bar["open_time"]:
                                self._forming.pop(key, None)
                            if changed:
                                self.emit({"type": "wsk_closed_bar", "symbol": sym, "interval": itv,
                                           "open_time": bar["open_time"], "close": bar["close"]})
                        else:
                            self._forming[key] = bar
            except Exception as e:
                if self._stop.is_set():
                    break
                self.emit({"type": "wsk_reconnect", "symbol": sym, "interval": itv,
                           "err": f"{type(e).__name__}: {str(e)[:120]}", "sleep_s": round(backoff, 1)})
                time.sleep(backoff)
                backoff = min(60.0, backoff * 2)


def selftest():
    ok = []
    closed = reduce_kline_event({"e": "kline", "s": "MUUSDT",
                                 "k": {"t": 1000, "T": 1899, "i": "15m", "o": "10", "h": "12",
                                       "l": "9", "c": "11", "v": "100", "x": True}})
    ok.append(("reduce closed", closed["closed"] is True and closed["bar"]["close"] == 11.0
               and closed["bar"]["open_time"] == 1000 and closed["bar"]["close_time"] == 1899))
    forming = reduce_kline_event({"e": "kline", "s": "MUUSDT",
                                  "k": {"t": 2000, "T": 2899, "i": "15m", "o": "11", "h": "13",
                                        "l": "10", "c": "12", "v": "50", "x": False}})
    ok.append(("reduce forming", forming["closed"] is False))
    ok.append(("ignore non-kline", reduce_kline_event({"e": "aggTrade"}) is None))
    ok.append(("parse_error visible", reduce_kline_event({"e": "kline", "k": {"o": "x"}})["kind"] == "parse_error"))

    b1 = {"open_time": 100, "open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 10, "close_time": 199}
    b2 = {"open_time": 200, "open": 1.5, "high": 2.5, "low": 1.4, "close": 2.0, "volume": 12, "close_time": 299}
    buf, ch = merge_closed_bar([], b1); ok.append(("merge append1", ch and len(buf) == 1))
    buf, ch = merge_closed_bar(buf, b2); ok.append(("merge append2", ch and len(buf) == 2))
    buf, ch = merge_closed_bar(buf, b2); ok.append(("merge dup no-change", (not ch) and len(buf) == 2))
    b2b = dict(b2, close=9.9)
    buf, ch = merge_closed_bar(buf, b2b); ok.append(("merge overwrite tail", ch and buf[-1]["close"] == 9.9))
    stale = {"open_time": 50, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1, "close_time": 99}
    buf, ch = merge_closed_bar(buf, stale); ok.append(("merge ignore stale", (not ch) and len(buf) == 2))
    big = []
    for i in range(10):
        big, _ = merge_closed_bar(big, {"open_time": i, "open": 1, "high": 1, "low": 1,
                                        "close": i, "volume": 1, "close_time": i}, maxlen=5)
    ok.append(("merge maxlen", len(big) == 5 and big[0]["open_time"] == 5))

    ok.append(("is_fresh recent→True", is_fresh(100.0, 150.0, 90.0) is True))
    ok.append(("is_fresh boundary→True", is_fresh(100.0, 190.0, 90.0) is True))
    ok.append(("is_fresh over→False", is_fresh(100.0, 191.0, 90.0) is False))
    ok.append(("is_fresh never(None)→False", is_fresh(None, 999.0, 90.0) is False))
    ok.append(("is_fresh neg-control (very old stale)", is_fresh(100.0, 9999.0, 90.0) is False))
    mgrf = WSKlineManager([("MUUSDT", "15m")], lambda s, i, l: None, maxlen=5)
    mgrf._buf[("MUUSDT", "15m")] = [dict(b1), dict(b2)]
    ok.append(("gkdf never-connected→None", mgrf.get_klines_df("MUUSDT", "15m", now=1000.0) is None))
    mgrf._last_msg[("MUUSDT", "15m")] = 800.0
    ok.append(("gkdf stale→None (REST fallback)", mgrf.get_klines_df("MUUSDT", "15m", now=1000.0) is None))
    mgrf._last_msg[("MUUSDT", "15m")] = 990.0
    try:
        import pandas as _pd
        ok.append(("gkdf fresh→df", mgrf.get_klines_df("MUUSDT", "15m", now=1000.0) is not None))
    except ImportError:
        ok.append(("gkdf fresh (pandas absent, skipped)", True))

    try:
        import pandas as pd
        wsdf = bars_to_df([b1, dict(b2, close=2.0)])
        restdf = bars_to_df([b1, dict(b2, close=2.0)])
        pc = parity_check(wsdf, restdf)
        ok.append(("parity ok identical", pc["ok"] and pc["compared"] == 2))
        restdf2 = bars_to_df([b1, dict(b2, close=2.0000001)])
        pc2 = parity_check(wsdf, restdf2)
        ok.append(("parity detects mismatch", (not pc2["ok"]) and len(pc2["mismatches"]) == 1))
        pc3 = parity_check(bars_to_df([]), restdf)
        ok.append(("parity empty→not ok", pc3["ok"] is False))
    except ImportError:
        ok.append(("parity (pandas absent, skipped)", True))

    ok.append(("stream_name", stream_name("MUUSDT", "15m") == "muusdt@kline_15m"))

    class _WSAlive:
        def ping(self):
            return None

    class _WSDead:
        def ping(self):
            raise OSError("socket dead")

    ok.append(("idle_timeout ping-ok->continue", on_idle_timeout(_WSAlive()) == "continue"))
    ok.append(("idle_timeout ping-fail->reconnect (fail-inject)", on_idle_timeout(_WSDead()) == "reconnect"))
    neg = (merge_closed_bar([], b1)[1] is not False)
    npass = sum(1 for _l, o in ok if o)
    for label, o in ok:
        if not o:
            print(f"  [FAIL] {label}")
    total = len(ok) + 1
    allok = (npass == len(ok)) and neg
    print(f"pt_wsklines selftest: {npass + (1 if neg else 0)}/{total} 通過")
    print("  結論:", "OK [OK]" if allok else "FAILED [X]")
    return 0 if allok else 1


def parity_selftest():
    try:
        import pandas as pd
    except ImportError:
        print("parity 自檢需要 pandas(未安裝)→ 跳過,無法放行 ws"); return 1
    rest_df = pd.DataFrame(
        [[1_700_000_000_000, "100.5", "101.2", "100.1", "100.9", "1234.5", 1_700_000_899_999,
          "x", "x", "x", "x", "x"]],
        columns=["open_time", "open", "high", "low", "close", "volume", "close_time",
                 "qv", "n", "tb", "tq", "ig"])
    rest_df = rest_df[["open_time", "open", "high", "low", "close", "volume", "close_time"]].copy()
    for c in ["open", "high", "low", "close", "volume"]:
        rest_df[c] = rest_df[c].astype(float)
    rest_df["open_time"] = rest_df["open_time"].astype("int64")
    rest_df["close_time"] = rest_df["close_time"].astype("int64")
    ev = reduce_kline_event({"e": "kline", "s": "MUUSDT",
                             "k": {"t": 1_700_000_000_000, "T": 1_700_000_899_999, "i": "15m",
                                   "o": "100.5", "h": "101.2", "l": "100.1", "c": "100.9",
                                   "v": "1234.5", "x": True}})
    buf, _ = merge_closed_bar([], ev["bar"])
    ws_df = bars_to_df(buf)
    pc = parity_check(ws_df, rest_df)
    ok = pc["ok"] and pc["compared"] == 1 and not pc["mismatches"]
    bad_df = rest_df.copy(); bad_df.loc[0, "close"] = 100.9000001
    pc_bad = parity_check(ws_df, bad_df)
    neg_ok = (not pc_bad["ok"]) and len(pc_bad["mismatches"]) == 1
    print(f"parity 自檢(WS 已收盤 bar vs REST-shape bar):比對 {pc['compared']} 根,mismatches={pc['mismatches']}")
    print(f"  負控(改 1 tick close 必被抓):{'OK' if neg_ok else 'FAIL'}")
    allok = ok and neg_ok
    print("  CI-1#1 parity 閘門:", "PASS [OK] → 位元一致,可考慮切 ws(仍須 paper A/B)" if allok
          else "FAIL [X] → 不得切 ws")
    return 0 if allok else 1


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if "--parity" in sys.argv:
        sys.exit(parity_selftest())
    sys.exit(selftest())
