# -*- coding: utf-8 -*-
import io, json, os, re, shutil, socket, sys, tempfile, urllib.error, urllib.parse, urllib.request
from datetime import date, datetime, timedelta, timezone
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _nonet(*a, **k):
    raise AssertionError("network blocked")


socket.socket.connect = _nonet
socket.create_connection = _nonet
PT = os.environ["PT_DIR"]
TMP = os.environ.get("REVIEW_TMP") or tempfile.gettempdir()
sys.path.insert(0, PT)
import numpy as np
import live_trader as lt
import pt_guards as G
import pt_rategate as RG
import soxl_b1 as B
import soxl_avg as A
import listing_short as LS

S, MIN, DAY_MS = "SOXLUSDT", 60_000, 86_400_000
SIDES, ENTER, EXIT = ("LONG", "SHORT"), {"LONG": "BUY", "SHORT": "SELL"}, {"LONG": "SELL", "SHORT": "BUY"}
REAL_SAVE, REAL_ADVICE, REAL_LOAD, REAL_HB = lt.save_state, A.advice, lt.load_state, lt._write_heartbeat
GUARDS = {**G.DEFAULTS, "idempotent_orders": True, "cancel_own_orders_only": True, "pretrade_risk": True, "daily_loss_limit_pct": 10.0,
          "kill_switch_flatten": True, "bot_daily_loss_limit_pct": 6.0, "max_symbol_notional_pct": 300.0, "max_total_notional_pct": 500.0,
          "max_position_leverage": 4.0, "startup_reconcile": True, "reconcile_cancel_orphan_algos": False, "clock_check": True,
          "clock_autofix": True, "live_equity_refresh": True, "soxl_avg": True, "soxl_b1": False, "err_throttle_s": 600.0}


CUR = {"rig": None}


class Stop(BaseException):
    pass


class Crash(BaseException):
    pass


def E(code, msg="x", http=400):
    return (http, json.dumps({"code": code, "msg": msg}))


class Resp(io.BytesIO):
    def __init__(self, data, headers):
        super().__init__(data)
        self.headers = headers

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


WEIGHT = {"/fapi/v2/positionRisk": 5, "/fapi/v2/account": 5, "/fapi/v1/userTrades": 5, "/fapi/v1/income": 30, "/fapi/v1/positionSide/dual": 30,
          "/fapi/v1/premiumIndex": 2.5, ("POST", "/fapi/v1/order"): 0, ("POST", "/fapi/v1/algoOrder"): 0}
CID_RE = re.compile(r"^[.A-Z:/a-z0-9_-]{1,36}$")


def ses_of(d):
    try:
        return B.session(d)
    except ValueError:
        return None


def open_ts(d):
    return (B._utc_ms(d) - B.ny_offset_h(d) * 3_600_000 + 570 * MIN) // 1000


def trading_days_before(day, n):
    out, d = [], day
    while len(out) < n:
        d -= timedelta(days=1)
        if (ses_of(d) is not None) if d.year in G.US_HOLIDAY_YEARS else d.weekday() < 5:
            out.append(d)
    return out[::-1]


def make_hist(first_day, n=1300, seed=1, soxx_last=250.0, soxl_last=45.0, vol=0.02, ar=-0.10, vix0=18.0):
    rng = np.random.RandomState(seed)
    r = rng.standard_normal(n) * vol + 0.0004
    for k in range(1, n):
        r[k] += ar * r[k - 1]
    c = np.exp(np.cumsum(r)); c *= soxx_last / c[-1]
    hi, lo = c * (1 + np.abs(rng.standard_normal(n)) * 0.008), c * (1 - np.abs(rng.standard_normal(n)) * 0.008)
    v = np.empty(n); v[0] = vix0
    for k in range(1, n):
        v[k] = min(70.0, max(10.0, v[k - 1] + 0.1 * (19.0 - v[k - 1]) - 70 * r[k] + rng.standard_normal() * 0.8))
    l = np.exp(np.cumsum(3 * r)); l *= soxl_last / l[-1]
    return [dict(d=d.isoformat(), h=float(hi[k]), l=float(lo[k]), c=float(c[k]), v=float(v[k]), s=float(l[k]))
            for k, d in enumerate(trading_days_before(first_day, n))]


def minute_path(t0, prices):
    P, n = [float(x) for x in prices], len(prices)

    def f(t):
        x = (t - t0) / MIN
        if x <= 0:
            return P[0]
        i = int(x)
        if i >= n - 1:
            return P[-1]
        return round(P[i] + (P[i + 1] - P[i]) * (x - i), 4)
    return f


class FX:
    def __init__(self, start, end, path, hist, equity=1000.0, hook=None, rtt=80, limit=0.10):
        self.now, self.end, self.path, self.hist, self.equity0, self.hook, self.rtt, self.limit = int(start), int(end), path, hist, equity, hook, rtt, limit
        self.px = path(self.now)
        self.pos = {"LONG": [0.0, 0.0], "SHORT": [0.0, 0.0]}
        self.algos, self.orders, self.trades, self.funding, self.nid, self.cash = {}, {}, [], [], 1000, 0.0
        self.sess = {}
        self.vix_today = {}
        self.soxx_skew = 0.0
        self.step, self.tick_sz, self.min_notional, self.min_on_close = 0.01, 0.01, 5.0, False
        self.lev, self.margin = "20", "cross"
        self.px_age = 300
        self.mark_lag = 0
        self.band_fill = 0.0
        self.stop_cap = None
        self.margin_ok = True
        self.child_plan, self.pending = [], []
        self.lag = {"pos": 0, "ord": 0, "algo": 0, "trades": 0}
        self.us_sink = None
        self.req_min, self.listen_keys = {}, 0
        self.req_all, self.w_all, self.post10 = {}, {}, {}
        self.snap = []
        self.bad_params, self.weights, self.writes, self.yf_reqs, self.all_reqs, self.keep_all = [], {}, [], [], [], False
        self.empty_pos_when_flat = False
        self.n_pt, self.crash_at, self.crash_name = 0, None, None
        self.save_hook = None
        self.naked, self.naked_max, self.naked_at = {s: 0 for s in SIDES}, 0, None
        self.under, self.under_max = {s: 0 for s in SIDES}, 0
        self.need_mult = 1.3
        self.series = []
        self.stoplog = []
        self.yf_rtt = 400
        self._ses_until, self._ses = -1, None
        self.both_max = 0.0
        self.fine = False
        self.no_trigger = False
        self.over_stop = None
        self.b1 = None
        self.m1 = {}
        self._mark()
        self._session_tick()

    def point(self, name):
        self.n_pt += 1
        if self.crash_at is not None and self.n_pt == self.crash_at:
            self.crash_name = name
            raise Crash(name)

    def advance(self, ms):
        left = int(ms)
        while left > 0:
            live = [a for a in self.algos.values() if a["st"] == "NEW"]
            near = self.pending or self.fine or any(abs(self.px / a["trig"] - 1.0) < 0.03 for a in live)
            held = self.pos["LONG"][0] > 0 or self.pos["SHORT"][0] > 0
            d = min(1000 if near or self.b1 else 5000 if (held or live) else 15_000, left)
            left -= d
            self.now += d
            self.px = self.path(self.now)
            self._session_tick()
            if self.b1:
                b = self.m1.setdefault(self.now // MIN * MIN, [self.px] * 4)
                b[1], b[2], b[3] = max(b[1], self.px), min(b[2], self.px), self.px
            for a in live:
                if a["st"] == "NEW" and not self.no_trigger and (self.px >= a["trig"] if a["side"] == "BUY" else self.px <= a["trig"]):
                    have = self.pos[a["ps"]][0]
                    if self.over_stop and a["qty"] > have + 1e-9:
                        if self.over_stop == "reject_algo":
                            a.update(st="REJECTED", oid=""); self._mark()
                            continue
                        if self.over_stop == "reject_child":
                            self.nid += 1
                            self.orders[self.nid] = {"orderId": self.nid, "clientOrderId": f"x{self.nid}", "symbol": S, "side": a["side"], "positionSide": a["ps"],
                                                     "origQty": a["qty"], "status": "EXPIRED", "executedQty": 0.0, "avgPrice": 0.0, "time": self.now}
                            a.update(st="FINISHED", oid=str(self.nid)); self._mark()
                            continue
                        if self.over_stop == "filled" and have > 0:
                            oid = self._child(a["side"], a["ps"], have, None)
                            a.update(st="FINISHED", oid=str(oid)); self._mark()
                            continue
                    oid = self._child(a["side"], a["ps"], a["qty"], None)
                    a.update(st="FINISHED", oid=str(oid)); self._mark()
            for p in list(self.pending):
                if self.now >= p["at"]:
                    self.pending.remove(p)
                    self._fill(p["oid"], p["fill"], p["final"])
            self._track(d)
            if self.now >= self.end:
                raise Stop()

    def _session_tick(self):
        if self.now >= self._ses_until:
            t = datetime.fromtimestamp(self.now / 1000.0, tz=timezone.utc)
            nyd = (t + timedelta(hours=B.ny_offset_h(t.date()))).date()
            self._ses = ses_of(nyd)
            nxt = B._utc_ms(nyd + timedelta(days=1)) - B.ny_offset_h(nyd + timedelta(days=1)) * 3_600_000
            self._ses_until = nxt
        ses = self._ses
        if not ses or self.now < ses["open_ms"]:
            return
        g = self.sess.get(ses["date"])
        if g is None:
            prev = self.rows()[-1]
            g = self.sess[ses["date"]] = dict(d=ses["date"], h=0.0, l=1e18, c=0.0, v=self.vix_today.get(ses["date"], prev["v"]), s=self.px,
                                             prev_x=prev["c"], prev_l=prev["s"], open_ms=ses["open_ms"], close_ms=ses["close_ms"], frozen=False)
        if g["frozen"]:
            return
        if self.now >= ses["close_ms"]:
            g["frozen"] = True
            if g["c"] > 0:
                return
        x = g["prev_x"] * (1 + (self.px / g["prev_l"] - 1) / 3) * (1 + self.soxx_skew)
        g.update(h=max(g["h"], x), l=min(g["l"], x), c=x, s=self.px)

    def rows(self):
        return self.hist + [self.sess[k] for k in sorted(self.sess)]

    def _track(self, d):
        eq = self.equity()
        L, Sh = self.pos["LONG"][0], self.pos["SHORT"][0]
        self.both_max = max(self.both_max, min(L, Sh))
        for s in SIDES:
            q = self.pos[s][0]
            if q <= 1e-9:
                self.naked[s] = self.under[s] = 0
                continue
            w = q * self.px / eq if eq > 0 else 99.0
            stop = sum(a["qty"] for a in self.algos.values() if a["st"] == "NEW" and a["ps"] == s and a["side"] == EXIT[s])
            need = w > self.need_mult * self.limit
            if need and s == "SHORT" and self.stop_cap:
                need = w > self.need_mult * self.limit / max(1e-9, self.stop_cap[0] - 1.0)
            self.naked[s] = self.naked[s] + d if need and stop <= 1e-9 else 0
            self.under[s] = self.under[s] + d if need and stop < q - 1e-9 else 0
            if self.naked[s] > self.naked_max:
                self.naked_max, self.naked_at = self.naked[s], self.now
            self.under_max = max(self.under_max, self.under[s])

    def mark_px(self):
        return self.path(self.now - self.mark_lag) if self.mark_lag else self.px

    def _child(self, side, ps, qty, cid):
        self.nid += 1
        oid = self.nid
        self.orders[oid] = {"orderId": oid, "clientOrderId": cid or f"x{oid}", "symbol": S, "side": side, "positionSide": ps, "origQty": qty,
                            "status": "NEW", "executedQty": 0.0, "avgPrice": 0.0, "time": self.now}
        plan = self.child_plan.pop(0) if self.child_plan else {}
        if not plan and self.mark_lag:
            m = self.mark_px()
            if (side == "BUY" and self.px > m * 1.03) or (side == "SELL" and self.px < m * 0.97):
                plan = {"fill": self.band_fill, "final": "EXPIRED"}
        if plan.get("delay"):
            self.pending.append({"at": self.now + plan["delay"], "oid": oid, "fill": plan.get("fill", 1.0), "final": plan.get("final")})
        else:
            self._fill(oid, plan.get("fill", 1.0), plan.get("final"))
        return oid

    def _fill(self, oid, frac, final):
        o = self.orders[oid]
        q = round(int(o["origQty"] * frac / self.step + 1e-9) * self.step, 8)
        p, opens = self.pos[o["positionSide"]], o["side"] == ENTER[o["positionSide"]]
        if not opens:
            q = min(q, p[0])
        if q > 0:
            if opens:
                p[1] = (p[0] * p[1] + q * self.px) / (p[0] + q)
            else:
                self.cash += (1 if o["positionSide"] == "LONG" else -1) * (self.px - p[1]) * q
            p[0] = round(p[0] + (q if opens else -q), 8)
            if p[0] <= 1e-9:
                p[0], p[1] = 0.0, 0.0
            self._trade(oid, o["side"], o["positionSide"], q)
        o.update(executedQty=q, avgPrice=self.px if q else 0.0, status="FILLED" if abs(q - o["origQty"]) < 1e-9 else (final or "EXPIRED"))
        self._us(oid, o["side"], o["positionSide"], q, o["status"], "STOP_MARKET" if str(o["clientOrderId"]).startswith("x") else "MARKET", o["clientOrderId"])
        self._mark()

    def _us(self, oid, side, ps, q, status, otype, cid):
        if not self.us_sink:
            return
        self.us_sink({"e": "ORDER_TRADE_UPDATE", "E": self.now, "o": {"s": S, "c": cid, "S": side, "o": otype, "x": "TRADE" if q else "EXPIRED", "X": status, "ps": ps,
                                                                    "i": oid, "z": str(q), "ap": str(self.px), "rp": "0"}})
        self.us_sink({"e": "ACCOUNT_UPDATE", "E": self.now, "a": {"m": "ORDER", "P": [{"s": S, "ps": k, "pa": str(v[0] * (1 if k == "LONG" else -1)), "ep": str(v[1])}
                                                                               for k, v in self.pos.items()]}})

    def _trade(self, oid, side, ps, q):
        fee = 0.0005 * q * self.px
        self.cash -= fee
        self.trades.append({"symbol": S, "id": len(self.trades) + 1, "orderId": oid, "side": side, "positionSide": ps, "qty": str(q), "price": str(self.px),
                            "commission": str(fee), "commissionAsset": "USDT", "time": self.now})

    def force_close(self, ps, frac=1.0):
        q = round(int(self.pos[ps][0] * frac / self.step + 1e-9) * self.step, 8)
        if q > 0:
            self.nid += 1
            p = self.pos[ps]
            self.cash += (1 if ps == "LONG" else -1) * (self.px - p[1]) * q
            p[0] = round(p[0] - q, 8)
            if p[0] <= 1e-9:
                p[0], p[1] = 0.0, 0.0
            self._trade(self.nid, EXIT[ps], ps, q)
            self._mark()

    def equity(self):
        return self.equity0 + self.cash + sum((1 if s == "LONG" else -1) * q * (self.px - e) for s, (q, e) in self.pos.items())

    def _mark(self):
        self.snap.append((self.now, json.dumps([self.pos, {str(k): v for k, v in self.algos.items()}, {str(k): v for k, v in self.orders.items()}])))
        self.snap = self.snap[-80:]
        self.series.append((self.now, self.pos["LONG"][0], self.pos["SHORT"][0], self.px, round(self.equity(), 6)))

    def view(self, kind):
        lag = self.lag[kind]
        lag = lag(self) if callable(lag) else (lag or 0)
        i = {"pos": 0, "algo": 1, "ord": 2}[kind]
        if not lag:
            return (self.pos, {str(k): v for k, v in self.algos.items()}, {str(k): v for k, v in self.orders.items()})[i]
        snap = self.snap[0][1]
        for at, s in self.snap:
            if at <= self.now - lag:
                snap = s
        return json.loads(snap)[i]

    def urlopen(self, req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else req
        u = urllib.parse.urlsplit(url)
        p = dict(urllib.parse.parse_qsl(u.query or (getattr(req, "data", None) or b"").decode()))
        m = req.get_method() if hasattr(req, "get_method") else "GET"
        yahoo = u.netloc == "query1.finance.yahoo.com"
        assert yahoo or u.netloc == "fapi.binance.com", url
        if yahoo:
            hd = {k.lower(): v for k, v in req.header_items()}
            self.yf_reqs.append((self.now, url, hd, timeout))
        self.advance(self.yf_rtt if yahoo else self.rtt)
        if not yahoo:
            k = self.now // MIN
            self.req_all[k] = self.req_all.get(k, 0) + 1
            self.w_all[k] = self.w_all.get(k, 0) + WEIGHT.get((m, u.path), WEIGHT.get(u.path, 1)) * (4 if u.path == "/fapi/v1/premiumIndex" and "symbol" not in p else 1)
            if m == "POST" and u.path in ("/fapi/v1/order", "/fapi/v1/algoOrder"):
                self.post10[self.now // 10_000] = self.post10.get(self.now // 10_000, 0) + 1
        self.point(f"<{m} {u.path}")
        act = self.hook(self, m, u.path, p) if self.hook else None
        if act and act[0] == "delay":
            self.advance(int(act[1]))
            act = None
        if act and act[0] == "pre":
            self._raise(url, act[1], timeout)
        if act and act[0] == "ret":
            out = act[1]
        else:
            out = self.yahoo(u.path, p) if yahoo else self.handle(m, u.path, p)
            if act and act[0] == "edit":
                out = act[1](out)
        self.point(f">{m} {u.path}")
        if act and act[0] == "post":
            self._raise(url, act[1], timeout)
        if isinstance(out, tuple):
            self._raise(url, out, timeout)
        data = out if isinstance(out, bytes) else json.dumps(out).encode()
        return Resp(data, {"X-MBX-USED-WEIGHT-1M": str(self.weights.get(self.now // MIN, 0))})

    def _raise(self, url, e, timeout=None):
        if isinstance(e, BaseException):
            if isinstance(e, (TimeoutError, socket.timeout)) or "timed out" in str(e):
                self.advance(int((timeout or 15) * 1000))
            raise e
        raise urllib.error.HTTPError(url, e[0], "err", {}, io.BytesIO(e[1].encode()))

    def w(self, n):
        self.weights[self.now // MIN] = self.weights.get(self.now // MIN, 0) + n

    def yahoo(self, path, p):
        t = urllib.parse.unquote(path.rsplit("/", 1)[-1])
        assert t in ("SOXX", "^VIX", "SOXL"), path
        assert p.get("interval") == "1d" and int(p["period2"]) <= self.now // 1000 + 5, p
        ts, o, h, l, c = [], [], [], [], []
        for r in self.rows():
            d = date.fromisoformat(r["d"])
            live = r.get("open_ms") and not r.get("frozen")
            ts.append(self.now // 1000 if live else (r["close_ms"] // 1000 if r.get("open_ms") and False else open_ts(d)))
            if t == "SOXX":
                v = (r["c"], r["h"], r["l"], r["c"])
            elif t == "SOXL":
                v = (r["s"],) * 4
            else:
                v = (r["v"],) * 4
            for a, b in zip((o, h, l, c), v):
                a.append(b)
        lo = int(p["period1"])
        keep = [i for i, x in enumerate(ts) if x >= lo]
        q = {k: [v[i] for i in keep] for k, v in (("open", o), ("high", h), ("low", l), ("close", c))}
        q["volume"] = [1000] * len(keep)
        return {"chart": {"result": [{"meta": {"symbol": t, "currency": "USD"}, "timestamp": [ts[i] for i in keep],
                                      "indicators": {"quote": [q], "adjclose": [{"adjclose": q["close"]}]}}], "error": None}}

    def handle(self, m, path, p):
        k = {a: b for a, b in p.items() if a not in ("timestamp", "signature", "recvWindow")}
        if m != "GET":
            self.writes.append((self.now, m, path, k))
        if self.keep_all:
            self.all_reqs.append((self.now, m, path, k))
        self.req_min[self.now // MIN] = self.req_min.get(self.now // MIN, 0) + 1
        signed = path not in ("/fapi/v1/time", "/fapi/v1/exchangeInfo", "/fapi/v1/klines", "/fapi/v1/premiumIndex", "/fapi/v1/fundingRate",
                              "/fapi/v1/ticker/price", "/fapi/v1/fundingInfo", "/fapi/v1/listenKey")
        if path == "/fapi/v1/listenKey":
            self.w(1)
            if m == "POST":
                self.listen_keys += 1
                return {"listenKey": f"fakekey{self.listen_keys}"}
            return {}
        if signed:
            assert p.get("signature") and p.get("timestamp"), (path, p)
            if abs(int(p["timestamp"]) - self.now) > 5000:
                return E(-1021, "Timestamp for this request is outside of the recvWindow.")
        if path == "/fapi/v1/time":
            self.w(1); return {"serverTime": self.now}
        if path == "/fapi/v1/exchangeInfo":
            self.w(1)
            return {"symbols": [{"symbol": S, "status": "TRADING", "filters": [
                {"filterType": "LOT_SIZE", "stepSize": str(self.step), "minQty": str(self.step)}, {"filterType": "PRICE_FILTER", "tickSize": str(self.tick_sz)},
                {"filterType": "MIN_NOTIONAL", "notional": str(self.min_notional)}]}]}
        if path == "/fapi/v1/premiumIndex":
            self.w(10 if "symbol" not in p else 1)
            return [{"symbol": S, "markPrice": str(self.mark_px())}, {"symbol": "BNBUSDT", "markPrice": "500"}]
        if path == "/fapi/v1/ticker/price":
            self.w(1)
            assert k == {"symbol": S}, k
            return {"symbol": S, "price": str(self.px), "time": self.now - (self.px_age(self) if callable(self.px_age) else self.px_age)}
        if path == "/fapi/v1/fundingInfo":
            self.w(1); return []
        if path == "/fapi/v2/account":
            self.w(5); return {"totalMarginBalance": str(self.equity()), "totalWalletBalance": str(self.equity0 + self.cash)}
        if path == "/fapi/v1/income":
            self.w(30); return []
        if path == "/fapi/v1/positionSide/dual":
            self.w(30); return {"dualSidePosition": True}
        if path == "/fapi/v1/openOrders":
            self.w(1); return []
        if path == "/fapi/v2/positionRisk":
            self.w(5)
            pos = self.view("pos")
            rows = [{"symbol": S, "positionSide": s, "positionAmt": str(q * (1 if s == "LONG" else -1)), "entryPrice": str(e), "leverage": self.lev,
                     "marginType": self.margin} for s, (q, e) in pos.items()]
            if self.empty_pos_when_flat and all(q == 0 for q, _ in pos.values()):
                return []
            return rows
        if path == "/fapi/v1/leverage":
            self.w(1); self.lev = str(k.get("leverage")); return {"leverage": int(k["leverage"]), "symbol": S}
        if path == "/fapi/v1/marginType":
            self.w(1)
            if self.margin == "cross":
                return E(-4046, "No need to change margin type.")
            self.margin = "cross"; return {"code": 200, "msg": "success"}
        if path == "/fapi/v1/klines":
            self.w(2); return self.klines(p["interval"], int(p["startTime"]), int(p.get("limit", 500))) if self.b1 else []
        if path == "/fapi/v1/fundingRate":
            self.w(1); return [f for f in self.funding if int(p["startTime"]) <= f["fundingTime"] <= int(p["endTime"])]
        if path == "/fapi/v1/userTrades":
            self.w(5)
            if int(p["endTime"]) - int(p["startTime"]) > 7 * DAY_MS:
                return E(-4166, "Search window is restricted to recent 90 days only / 7 days")
            tl = self.lag.get("trades", 0)
            tl = tl(self) if callable(tl) else (tl or 0)
            return [r for r in self.trades if int(p["startTime"]) <= r["time"] <= int(p["endTime"]) and r["time"] <= self.now - tl][:int(p["limit"])]
        if path == "/fapi/v1/openAlgoOrders":
            self.w(1 if p.get("symbol") else 40)
            return [self.algo_row(a) for a in self.view("algo").values() if a["st"] == "NEW"]
        if path == "/fapi/v1/algoOrder" and m == "GET":
            self.w(1)
            if set(k) - {"algoId", "clientAlgoId"}:
                self.bad_params.append((m, path, k))
            for a in self.view("algo").values():
                if a["cid"] == p.get("clientAlgoId") or str(a["id"]) == p.get("algoId"):
                    return self.algo_row(a)
            return E(-2013, "Order does not exist.")
        if path == "/fapi/v1/algoOrder" and m == "DELETE":
            self.w(1)
            a = self.algos.get(int(p["algoId"]))
            if not a or a["st"] != "NEW":
                return E(-2011, "Unknown order sent.")
            a["st"] = "CANCELED"; self._mark()
            return {"algoId": a["id"], "code": "200", "msg": "success"}
        if path == "/fapi/v1/algoOrder" and m == "POST":
            ok = (set(k) == {"algoType", "symbol", "side", "type", "triggerPrice", "clientAlgoId", "positionSide", "quantity"} and k["algoType"] == "CONDITIONAL"
                  and k["type"] == "STOP_MARKET" and k["symbol"] == S and k["side"] in ("BUY", "SELL") and k["positionSide"] in SIDES
                  and CID_RE.match(k["clientAlgoId"]) and self.mult(k["triggerPrice"], self.tick_sz) and self.mult(k["quantity"], self.step))
            if not ok:
                self.bad_params.append((m, path, k)); return E(-1102, "bad param")
            trig, q = float(k["triggerPrice"]), float(k["quantity"])
            if (self.px >= trig) if k["side"] == "BUY" else (self.px <= trig):
                return E(-2021, "Order would immediately trigger.")
            if self.stop_cap and k["side"] == "BUY" and trig > self.stop_cap[0] * self.px:
                return E(self.stop_cap[1], "Stop price out of range.")
            if any(a["cid"] == k["clientAlgoId"] for a in self.algos.values()):
                return E(-4116, "ClientOrderId is duplicated.")
            self.nid += 1
            self.algos[self.nid] = {"id": self.nid, "cid": k["clientAlgoId"], "side": k["side"], "ps": k["positionSide"], "trig": trig, "qty": q, "st": "NEW", "oid": "",
                                    "t": self.now}
            self.stoplog.append((self.now, k["positionSide"], k["side"], trig, q, self.px, round(self.equity(), 6), self.pos[k["positionSide"]][0]))
            self._mark()
            return {"algoId": self.nid, "clientAlgoId": k["clientAlgoId"], "algoStatus": "NEW"}
        if path == "/fapi/v1/order" and m == "GET":
            self.w(1)
            for o in self.view("ord").values():
                if str(o["orderId"]) == p.get("orderId") or o["clientOrderId"] == p.get("origClientOrderId"):
                    return {**o, "executedQty": str(o["executedQty"]), "avgPrice": str(o["avgPrice"])}
            return E(-2013, "Order does not exist.")
        if path == "/fapi/v1/order" and m == "POST":
            ok = (set(k) == {"symbol", "side", "type", "quantity", "newClientOrderId", "positionSide"} and k["type"] == "MARKET" and k["symbol"] == S
                  and k["side"] in ("BUY", "SELL") and k["positionSide"] in SIDES and CID_RE.match(k["newClientOrderId"]) and self.mult(k["quantity"], self.step))
            if not ok:
                self.bad_params.append((m, path, k)); return E(-1102, "bad param")
            q, ps = float(k["quantity"]), k["positionSide"]
            opens = k["side"] == ENTER[ps]
            if any(o["clientOrderId"] == k["newClientOrderId"] for o in self.orders.values()):
                return E(-4116, "ClientOrderId is duplicated.")
            if not opens and q > self.pos[ps][0] + 1e-9:
                return E(-2022, "ReduceOnly Order is rejected.")
            if (opens or self.min_on_close) and q * self.px < self.min_notional:
                return E(-4164, "Order's notional must be no smaller than 5 (unless you choose reduce only).")
            if opens and not self.margin_ok:
                return E(-2019, "Margin is insufficient.")
            oid = self._child(k["side"], ps, q, k["newClientOrderId"])
            return {"orderId": oid, "status": "NEW", "clientOrderId": k["newClientOrderId"]}
        raise AssertionError((m, path, p))

    def klines(self, iv, start, lim):
        out = []
        if iv == "1m":
            for t in sorted(self.m1):
                if t >= start and len(out) < lim:
                    b = self.m1[t]
                    out.append([t, *map(str, b), "1", t + MIN - 1, "1", 1, "0", "0", "0"])
            return out
        t = -(-start // B.BAR15) * B.BAR15
        mv = self.b1["sigma"] * 14 / 13
        last = self.b1["day"] - timedelta(days=1)
        while B.session(last) is None:
            last -= timedelta(days=1)
        px0 = self.b1.get("px0", 45.0)
        while t <= self.now and len(out) < lim:
            d = datetime.fromtimestamp(t / 1000, timezone.utc)
            ny = d + timedelta(hours=B.ny_offset_h(d.date()))
            flat = last == ny.date()
            o = c = px0
            if (ny.hour, ny.minute) in ((15, 45), (12, 45)) and not flat:
                c = px0 * (1 + mv)
            out.append([t, str(o), str(max(o, c)), str(min(o, c)), str(c), "1", t + B.BAR15 - 1, "1", 1, "0", "0", "0"])
            t += B.BAR15
        return out

    @staticmethod
    def mult(v, step):
        from decimal import Decimal
        return re.match(r"^\d+(\.\d+)?$", v) and Decimal(v) % Decimal(str(step)) == 0 and Decimal(v) > 0

    def algo_row(self, a):
        return {"algoId": a["id"], "clientAlgoId": a["cid"], "algoType": "CONDITIONAL", "orderType": "STOP_MARKET", "symbol": S, "side": a["side"],
                "positionSide": a["ps"], "quantity": str(a["qty"]), "algoStatus": a["st"], "triggerPrice": str(a["trig"]), "actualOrderId": a["oid"]}

    def live_algos(self):
        return [a for a in self.algos.values() if a["st"] == "NEW"]


class _FastJson:
    loads, load, dumps, JSONDecodeError = json.loads, json.load, json.dumps, json.JSONDecodeError

    @staticmethod
    def dump(obj, f, **kw):
        kw.pop("indent", None)
        f.write(json.dumps(obj, **kw))


class Clock:
    def __init__(self, fx):
        self.fx, self.sleeps, self.skew = fx, [], 0

    def time(self):
        return (self.fx.now + self.skew) / 1000.0

    def monotonic(self):
        return self.fx.now / 1000.0

    def sleep(self, s):
        self.sleeps.append((self.fx.now, float(s)))
        self.fx.advance(float(s) * 1000)


class Rig:

    def __init__(self, fx, guards=None, specs=None, mode="real", targets=None, stub=False, interval=60, fast_json=True, mem=False):
        self.mem, self.mem_state = mem, {}
        self.fx, self.guards, self.specs, self.mode = fx, {**GUARDS, **(guards or {})}, specs or [], mode
        self.fast_json = fast_json
        self.targets, self.stub, self.interval = targets, stub, interval
        self.dir = tempfile.mkdtemp(prefix="g10rev_", dir=TMP)
        self.pushes, self.clock, self.n_adv = [], Clock(fx), 0

    @property
    def state_path(self):
        return os.path.join(self.dir, f"live_{self.mode}_state.json")

    def state(self):
        try:
            if self.mem:
                return json.loads(self.mem_state[self.state_path])
            return json.load(open(self.state_path, encoding="utf-8"))
        except Exception:
            return {}

    def avg(self):
        return self.state().get("avg") or {}

    def install(self):
        lt.LOG_DIR = self.dir
        lt.time = self.clock
        lt.json = _FastJson if self.fast_json else json
        fx, rig = self.fx, self

        class DT(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.fromtimestamp((fx.now + rig.clock.skew) / 1000.0, tz)
        lt.datetime = DT
        lt.pt_guards.day_key = lambda ts=None: datetime.fromtimestamp(ts if ts else self.clock.time(), timezone.utc).strftime("%Y-%m-%d")
        lt.pt_guards.load_guards = lambda path: (dict(self.guards), [])
        lt.discord_push = lambda wh, m: self.pushes.append((self.fx.now, m))
        urllib.request.urlopen = fx.urlopen
        lt._PUBLIC_GATE = RG.RateGate(clock=self.clock.monotonic)
        _orig = lt.Binance.__init__

        CUR["rig"] = self

        def _init(bx, key, secret, _o=_orig):
            _o(bx, key, secret)
            bx.gate = RG.RateGate(clock=CUR["rig"].clock.monotonic)
        if not getattr(lt.Binance, "_rev_patched", False):
            lt.Binance.__init__ = _init
            lt.Binance._rev_patched = True
            lt.Binance._rev_rig = None
        LS._CACHE.update(xinfo=None, xinfo_ms=0, finfo=None, finfo_ms=0)
        lt._MARKS_CACHE.update(seq=None, data=None)
        A._YF.clear()

        def save(path, st):
            fx.point("<save")
            if fx.save_hook:
                e = fx.save_hook(fx)
                if e:
                    raise e
            if rig.mem:
                rig.mem_state[path] = json.dumps(st, ensure_ascii=False)
                r = None
            else:
                r = REAL_SAVE(path, st)
            fx.point(">save")
            return r
        lt.save_state = save
        lt.load_state = (lambda path: json.loads(rig.mem_state[path]) if path in rig.mem_state else {}) if self.mem else REAL_LOAD
        lt._write_heartbeat = (lambda ctx, diag: None) if self.mem else REAL_HB
        if self.targets is not None:
            tg, rig_ = self.targets, self

            def adv(x, vix):
                iso = x.index[-1].date().isoformat()
                rig_.n_adv += 1
                base = (dict(day=x.index[-1], c=float(x.close.iloc[-1]), vix=float(vix.reindex(x.index).ffill().iloc[-1]), a=0.0, b=0.0, sd=0.05, ac=0.0,
                             stop=False, prev=0.0) if rig_.stub else REAL_ADVICE(x, vix))
                t = tg(iso) if callable(tg) else tg.get(iso, 0.0)
                return {**base, "target": float(t)}
            A.advice = adv
        else:
            A.advice = REAL_ADVICE

    def run(self, quiet=True):
        self.install()
        out, so = io.StringIO(), sys.stdout
        if quiet:
            sys.stdout = out
        try:
            lt.run([dict(s) for s in self.specs], self.mode, "", "k", "s", interval_s=self.interval, accounts=getattr(self, "accounts", None))
            return "RETURNED"
        except (Stop, Crash) as e:
            return type(e).__name__
        except SystemExit as e:
            return f"EXIT {e.code}"
        except Exception as e:
            import traceback
            self.tb = traceback.format_exc()
            return f"EXC {type(e).__name__}: {e}"
        finally:
            sys.stdout = so
            self.out = out.getvalue()

    def events(self, *types_):
        p = os.path.join(self.dir, f"live_{self.mode}_log.jsonl")
        if not os.path.exists(p):
            return []
        rows = [json.loads(x) for x in open(p, encoding="utf-8")]
        return [r for r in rows if not types_ or r["type"] in types_]

    def cmd(self, name):
        json.dump({"cmd": name, "user": "reviewer"}, open(os.path.join(self.dir, "bot_cmd.json"), "w", encoding="utf-8"))

    def done(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def T_of(d):
    ses = B.session(d)
    return ses["close_ms"] - 60_000, ses


def flat_path(px):
    return lambda t: px


def opens(fx):
    return [(t, k) for t, m, p, k in fx.writes if p == "/fapi/v1/order" and k.get("side") == ENTER[k.get("positionSide")]]


def closes(fx):
    return [(t, k) for t, m, p, k in fx.writes if p == "/fapi/v1/order" and k.get("side") == EXIT[k.get("positionSide")]]


def stops(fx):
    return [(t, k) for t, m, p, k in fx.writes if p == "/fapi/v1/algoOrder" and m == "POST"]


def cancels(fx):
    return [(t, k) for t, m, p, k in fx.writes if m == "DELETE"]


def hhmm(ms):
    t = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
    t += timedelta(hours=B.ny_offset_h(t.date()))
    return t.strftime("%m-%d %H:%M:%S")
