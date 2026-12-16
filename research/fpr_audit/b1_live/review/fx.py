# -*- coding: utf-8 -*-
import io, json, os, random, re, shutil, socket, sys, tempfile, types, urllib.error, urllib.parse, urllib.request
from datetime import date, datetime, timedelta, timezone
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _nonet(*a, **k):
    raise AssertionError("network blocked")


socket.socket.connect = _nonet
socket.create_connection = _nonet
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("PT_DIR") or os.path.join(HERE, "pt_copy"))
import live_trader as lt
import pt_guards as G
import pt_rategate as RG
import soxl_b1 as B
import listing_short as LS

S, MIN = "SOXLUSDT", 60_000
DAY = date(2026, 12, 16)
SES = B.session(DAY)
OPEN, CLOSE = SES["open_ms"], SES["close_ms"]
GUARDS = {**G.DEFAULTS, "idempotent_orders": True, "cancel_own_orders_only": True, "pretrade_risk": True, "startup_reconcile": True,
          "reconcile_cancel_orphan_algos": True, "clock_check": True, "clock_autofix": True, "live_equity_refresh": True,
          "bot_daily_loss_limit_pct": 6.0, "daily_loss_limit_pct": 5.0, "soxl_b1": True, "err_throttle_s": 600.0}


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


CID_RE = re.compile(r"^[.A-Z:/a-z0-9_-]{1,36}$")


class FX:
    def __init__(self, path, now=OPEN - 40 * MIN, end=CLOSE + 40 * MIN, equity=1000.0, sigma=0.04, hook=None, rtt=80, day=DAY, skew=0):
        self.now, self.end, self.path, self.equity0, self.hook, self.rtt, self.day, self.skew = now, end, path, equity, hook, rtt, day, skew
        self.px = path(now)
        self.pos = {"LONG": [0.0, 0.0], "SHORT": [0.0, 0.0]}
        self.algos, self.orders, self.trades, self.funding, self.nid = {}, {}, [], [], 1000
        self.m1, self.sigma = {}, sigma
        self.bad_params, self.weights, self.reqs, self.order_count = [], {}, [], {}
        self.child_plan = []
        self.pending = []
        self.maxpos, self.naked, self.naked_max, self.naked_at = 0.0, 0, 0, None
        self.stale = None
        self.hist = []
        self.crash_at, self.n_http = None, 0
        self.step, self.tick_sz = 0.01, 0.01
        self._mark()

    def advance(self, ms):
        left = int(ms)
        while left > 0:
            d = min(1000, left)
            left -= d
            self.now += d
            self.px = self.path(self.now)
            b = self.m1.setdefault(self.now // MIN * MIN, [self.px] * 4)
            b[1], b[2], b[3] = max(b[1], self.px), min(b[2], self.px), self.px
            for a in list(self.algos.values()):
                if a["st"] == "NEW" and (self.px >= a["trig"] if a["side"] == "BUY" else self.px <= a["trig"]):
                    oid = self._child(a["side"], a["ps"], a["qty"], None)
                    a.update(st="FINISHED", oid=str(oid)); self._mark()
            for p in list(self.pending):
                if self.now >= p["at"]:
                    self.pending.remove(p)
                    self._fill(p["oid"], p["fill"], p["final"])
            net = {s: self.pos[s][0] for s in self.pos}
            unc = 0.0
            for s in net:
                if net[s] > 0:
                    other = "SHORT" if s == "LONG" else "LONG"
                    stop = sum(a["qty"] for a in self.algos.values() if a["st"] == "NEW" and a["ps"] == s and a["side"] == B.EXIT[s])
                    hedge = net[other] + sum(a["qty"] for a in self.algos.values() if a["st"] == "NEW" and a["ps"] == other and a["side"] == B.ENTER[other])
                    unc = max(unc, net[s] - stop - hedge)
            self.naked = self.naked + d if unc > 1e-9 else 0
            if self.naked > self.naked_max:
                self.naked_max, self.naked_at = self.naked, self.now
            if self.now >= self.end:
                raise Stop()

    def _child(self, side, ps, qty, cid):
        self.nid += 1
        oid = self.nid
        self.orders[oid] = {"orderId": oid, "clientOrderId": cid or f"x{oid}", "symbol": S, "side": side, "positionSide": ps, "origQty": qty,
                            "status": "NEW", "executedQty": 0.0, "avgPrice": 0.0}
        plan = self.child_plan.pop(0) if self.child_plan else {}
        if plan.get("delay"):
            self.pending.append({"at": self.now + plan["delay"], "oid": oid, "fill": plan.get("fill", 1.0), "final": plan.get("final")})
        else:
            self._fill(oid, plan.get("fill", 1.0), plan.get("final"))
        return oid

    def _fill(self, oid, frac, final):
        o = self.orders[oid]
        q = round(o["origQty"] * frac, 2)
        p, opens = self.pos[o["positionSide"]], o["side"] == B.ENTER[o["positionSide"]]
        if not opens:
            q = min(q, p[0])
        if q > 0:
            if opens:
                p[1] = (p[0] * p[1] + q * self.px) / (p[0] + q)
            p[0] = round(p[0] + (q if opens else -q), 8)
            self._trade(oid, o["side"], o["positionSide"], q)
        o.update(executedQty=q, avgPrice=self.px if q else 0.0, status="FILLED" if abs(q - o["origQty"]) < 1e-9 else (final or "EXPIRED"))
        self.maxpos = max(self.maxpos, self.pos["LONG"][0], self.pos["SHORT"][0])
        self._mark()

    def _trade(self, oid, side, ps, q):
        self.trades.append({"symbol": S, "id": len(self.trades) + 1, "orderId": oid, "side": side, "positionSide": ps, "qty": str(q), "price": str(self.px),
                            "commission": str(0.0005 * q * self.px), "commissionAsset": "USDT", "time": self.now})

    def force_close(self, ps, frac=1.0):
        q = round(self.pos[ps][0] * frac, 2)
        if q > 0:
            self.nid += 1
            self.pos[ps][0] = round(self.pos[ps][0] - q, 8)
            self._trade(self.nid, B.EXIT[ps], ps, q)
            self._mark()

    def truth(self):
        cash = sum((1 if r["side"] == "SELL" else -1) * float(r["qty"]) * float(r["price"]) - float(r["commission"]) for r in self.trades)
        fund = 0.0
        for f in self.funding:
            net = sum((1 if r["side"] == "BUY" else -1) * float(r["qty"]) for r in self.trades if r["time"] <= f["fundingTime"])
            fund -= net * float(f["markPrice"]) * float(f["fundingRate"])
        return cash + fund

    def _mark(self):
        self.hist.append((self.now, json.dumps([self.pos, {str(k): v for k, v in self.algos.items()}, {str(k): v for k, v in self.orders.items()}])))
        self.hist = self.hist[-60:]

    def view(self):
        lag = self.stale(self) if callable(self.stale) else (self.stale or 0)
        if not lag:
            return self.pos, {str(k): v for k, v in self.algos.items()}, {str(k): v for k, v in self.orders.items()}
        snap = self.hist[0][1]
        for at, s in self.hist:
            if at <= self.now - lag:
                snap = s
        return json.loads(snap)

    def urlopen(self, req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else req
        u = urllib.parse.urlsplit(url)
        assert u.netloc == "fapi.binance.com", url
        p = dict(urllib.parse.parse_qsl(u.query or (req.data or b"").decode()))
        m = req.get_method()
        self.n_http += 1
        self.advance(self.rtt)
        if self.crash_at and self.n_http == self.crash_at:
            raise Crash("before send")
        act = self.hook(self, m, u.path, p) if self.hook else None
        if act and act[0] == "pre":
            self._raise(url, act[1])
        if act and act[0] == "ret":
            out = act[1]
        else:
            out = self.handle(m, u.path, p)
        if self.crash_at and -self.n_http == self.crash_at:
            raise Crash("after send")
        if act and act[0] == "post":
            self._raise(url, act[1])
        if isinstance(out, tuple):
            self._raise(url, out)
        return Resp(json.dumps(out).encode(), {"X-MBX-USED-WEIGHT-1M": str(self.weights.get(self.now // MIN, 0))})

    def _raise(self, url, e):
        if isinstance(e, BaseException):
            raise e
        raise urllib.error.HTTPError(url, e[0], "err", {}, io.BytesIO(e[1].encode()))

    def w(self, n):
        self.weights[self.now // MIN] = self.weights.get(self.now // MIN, 0) + n

    def handle(self, m, path, p):
        self.reqs.append((self.now, m, path, {k: v for k, v in p.items() if k not in ("timestamp", "signature", "recvWindow")}))
        signed = not (path in ("/fapi/v1/time", "/fapi/v1/exchangeInfo", "/fapi/v1/klines", "/fapi/v1/premiumIndex", "/fapi/v1/fundingRate"))
        if signed:
            assert p.get("signature") and p.get("timestamp"), (path, p)
            if abs(int(p["timestamp"]) - self.now) > 5000:
                return E(-1021, "Timestamp outside recvWindow")
        known = {"timestamp", "recvWindow", "signature"}
        k = {a: b for a, b in p.items() if a not in known}
        pos, algos, orders = self.view()
        if path == "/fapi/v1/time":
            self.w(1); return {"serverTime": self.now}
        if path == "/fapi/v1/exchangeInfo":
            self.w(1)
            return {"symbols": [{"symbol": S, "status": "TRADING", "filters": [
                {"filterType": "LOT_SIZE", "stepSize": str(self.step), "minQty": str(self.step)}, {"filterType": "PRICE_FILTER", "tickSize": str(self.tick_sz)},
                {"filterType": "MIN_NOTIONAL", "notional": "5"}]}]}
        if path == "/fapi/v1/premiumIndex":
            self.w(10 if "symbol" not in p else 1)
            return [{"symbol": S, "markPrice": str(self.px)}, {"symbol": "BNBUSDT", "markPrice": "500"}]
        if path == "/fapi/v2/account":
            self.w(5); return {"totalMarginBalance": str(self.equity())}
        if path == "/fapi/v1/income":
            self.w(30); return []
        if path == "/fapi/v2/positionRisk":
            self.w(5)
            rows = [{"symbol": S, "positionSide": s, "positionAmt": str(q * (1 if s == "LONG" else -1)), "entryPrice": str(e), "leverage": "20",
                     "marginType": "cross"} for s, (q, e) in pos.items()]
            return rows
        if path == "/fapi/v1/leverage":
            self.w(1); return {}
        if path == "/fapi/v1/klines":
            lim = int(p.get("limit", 500)); self.w(1 if lim < 100 else 2 if lim < 500 else 5 if lim <= 1000 else 10)
            return self.klines(p["interval"], int(p["startTime"]), lim)
        if path == "/fapi/v1/fundingRate":
            self.w(1); return [f for f in self.funding if int(p["startTime"]) <= f["fundingTime"] <= int(p["endTime"])]
        if path == "/fapi/v1/userTrades":
            self.w(5)
            if int(p["endTime"]) - int(p["startTime"]) > 7 * 86_400_000:
                return E(-4166, "Search window is restricted to recent 90 days only / 7 days")
            return [r for r in self.trades if int(p["startTime"]) <= r["time"] <= int(p["endTime"])][:int(p["limit"])]
        if path == "/fapi/v1/openAlgoOrders":
            self.w(1 if p.get("symbol") else 40)
            return [self.algo_row(a) for a in algos.values() if a["st"] == "NEW"]
        if path == "/fapi/v1/algoOrder" and m == "GET":
            self.w(1)
            if set(k) - {"algoId", "clientAlgoId"}:
                self.bad_params.append((m, path, k))
            for a in algos.values():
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
            self.oc()
            ok = (set(k) == {"algoType", "symbol", "side", "type", "triggerPrice", "clientAlgoId", "positionSide", "quantity"} and k["algoType"] == "CONDITIONAL"
                  and k["type"] == "STOP_MARKET" and k["symbol"] == S and k["side"] in ("BUY", "SELL") and k["positionSide"] in ("LONG", "SHORT")
                  and CID_RE.match(k["clientAlgoId"]) and self.mult(k["triggerPrice"], self.tick_sz) and self.mult(k["quantity"], self.step))
            if not ok:
                self.bad_params.append((m, path, k)); return E(-1102, "bad param")
            trig, q = float(k["triggerPrice"]), float(k["quantity"])
            if (self.px >= trig) if k["side"] == "BUY" else (self.px <= trig):
                return E(-2021, "Order would immediately trigger.")
            if any(a["cid"] == k["clientAlgoId"] for a in self.algos.values() if a["st"] == "NEW"):
                return E(-4116, "ClientOrderId is duplicated.")
            self.nid += 1
            self.algos[self.nid] = {"id": self.nid, "cid": k["clientAlgoId"], "side": k["side"], "ps": k["positionSide"], "trig": trig, "qty": q, "st": "NEW", "oid": ""}
            self._mark()
            return {"algoId": self.nid, "clientAlgoId": k["clientAlgoId"], "algoStatus": "NEW"}
        if path == "/fapi/v1/order" and m == "GET":
            self.w(1)
            for o in orders.values():
                if str(o["orderId"]) == p.get("orderId") or o["clientOrderId"] == p.get("origClientOrderId"):
                    return {**o, "executedQty": str(o["executedQty"]), "avgPrice": str(o["avgPrice"])}
            return E(-2013, "Order does not exist.")
        if path == "/fapi/v1/order" and m == "POST":
            self.oc()
            ok = (set(k) == {"symbol", "side", "type", "quantity", "newClientOrderId", "positionSide"} and k["type"] == "MARKET" and k["symbol"] == S
                  and k["side"] == B.EXIT[k["positionSide"]] and CID_RE.match(k["newClientOrderId"]) and self.mult(k["quantity"], self.step))
            if not ok:
                self.bad_params.append((m, path, k)); return E(-1102, "bad param")
            if float(k["quantity"]) > self.pos[k["positionSide"]][0] + 1e-9:
                return E(-2022, "ReduceOnly Order is rejected.")
            oid = self._child(k["side"], k["positionSide"], float(k["quantity"]), k["newClientOrderId"])
            return {"orderId": oid, "status": "NEW"}
        raise AssertionError((m, path, p))

    def oc(self):
        self.order_count[self.now // 10_000] = self.order_count.get(self.now // 10_000, 0) + 1

    @staticmethod
    def mult(v, step):
        from decimal import Decimal
        return re.match(r"^\d+(\.\d+)?$", v) and Decimal(v) % Decimal(str(step)) == 0 and Decimal(v) > 0

    def algo_row(self, a):
        return {"algoId": a["id"], "clientAlgoId": a["cid"], "algoType": "CONDITIONAL", "orderType": "STOP_MARKET", "symbol": S, "side": a["side"],
                "positionSide": a["ps"], "quantity": str(a["qty"]), "algoStatus": a["st"], "triggerPrice": str(a["trig"]), "actualOrderId": a["oid"]}

    def equity(self):
        up = sum((1 if s == "LONG" else -1) * q * (self.px - e) for s, (q, e) in self.pos.items())
        cash = sum((1 if r["side"] == "SELL" else -1) * float(r["qty"]) * float(r["price"]) - float(r["commission"]) for r in self.trades)
        open_cost = sum((1 if s == "LONG" else -1) * q * e for s, (q, e) in self.pos.items())
        return self.equity0 + cash + open_cost + up

    def klines(self, iv, start, lim):
        out = []
        if iv == "1m":
            for t in sorted(self.m1):
                if t >= start and len(out) < lim:
                    b = self.m1[t]
                    out.append([t, *map(str, b), "1", t + MIN - 1, "1", 1, "0", "0", "0"])
            return out
        t = -(-start // B.BAR15) * B.BAR15
        mv = self.sigma * 14 / 13
        prev = B.session(self.day - timedelta(days=1)) if hasattr(self, "day") else None
        while t <= self.now and len(out) < lim:
            d = datetime.fromtimestamp(t / 1000, timezone.utc)
            ny = d + timedelta(hours=B.ny_offset_h(d.date()))
            flat = self.last_session() == ny.date()
            o = c = 100.0
            if (ny.hour, ny.minute) in ((15, 45), (12, 45)) and not flat:
                c = 100.0 * (1 + mv)
            out.append([t, str(o), str(max(o, c)), str(min(o, c)), str(c), "1", t + B.BAR15 - 1, "1", 1, "0", "0", "0"])
            t += B.BAR15
        return out

    def last_session(self):
        d = self.day - timedelta(days=1)
        while B.session(d) is None:
            d -= timedelta(days=1)
        return d


class Clock:
    def __init__(self, fx):
        self.fx, self.sleeps = fx, []

    def time(self):
        return (self.fx.now + self.fx.skew) / 1000.0

    def monotonic(self):
        return self.fx.now / 1000.0

    def sleep(self, s):
        self.sleeps.append((self.fx.now, float(s)))
        self.fx.advance(float(s) * 1000)


class Rig:

    def __init__(self, fx, guards=None, specs=None, mode="real"):
        self.fx, self.guards, self.specs, self.mode = fx, {**GUARDS, **(guards or {})}, specs or [], mode
        self.dir = tempfile.mkdtemp(prefix="b1rev_", dir=HERE)
        self.pushes, self.clock = [], Clock(fx)

    @property
    def state_path(self):
        return os.path.join(self.dir, f"live_{self.mode}_state.json")

    def state(self):
        try:
            return json.load(open(self.state_path, encoding="utf-8"))
        except Exception:
            return {}

    def install(self):
        lt.LOG_DIR = self.dir
        lt.time = self.clock
        fx = self.fx

        class DT(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.fromtimestamp((fx.now + fx.skew) / 1000.0, tz)
        lt.datetime = DT
        lt.pt_guards.day_key = lambda ts=None: datetime.fromtimestamp(ts if ts else self.clock.time(), timezone.utc).strftime("%Y-%m-%d")
        lt.pt_guards.load_guards = lambda path: (dict(self.guards), [])
        lt.discord_push = lambda wh, m: self.pushes.append((self.fx.now, m))
        urllib.request.urlopen = fx.urlopen
        gate = RG.RateGate(clock=self.clock.monotonic)
        lt._PUBLIC_GATE = gate
        LS._CACHE.update(xinfo=None, xinfo_ms=0, finfo=None, finfo_ms=0)
        lt._MARKS_CACHE.update(seq=None, data=None)

    def run(self, quiet=True):
        self.install()
        out, so = io.StringIO(), sys.stdout
        if quiet:
            sys.stdout = out
        try:
            lt.run([dict(s) for s in self.specs], self.mode, "", "k", "s", interval_s=60)
        except (Stop, Crash) as e:
            return type(e).__name__
        except Exception as e:
            return f"EXC {type(e).__name__}: {e}"
        finally:
            sys.stdout = so
            self.out = out.getvalue()

    def b1(self):
        return self.state().get("b1") or {}

    def events(self, *types_):
        p = os.path.join(self.dir, f"live_{self.mode}_log.jsonl")
        if not os.path.exists(p):
            return []
        rows = [json.loads(x) for x in open(p, encoding="utf-8")]
        return [r for r in rows if not types_ or r["type"] in types_]

    def done(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def steps(*pts):
    pts = [(OPEN + int(m * MIN), p) for m, p in pts]

    def f(t):
        if t <= pts[0][0]:
            return pts[0][1]
        for (a, pa), (b, pb) in zip(pts, pts[1:]):
            if a <= t < b:
                return round(pa + (pb - pa) * (t - a) / (b - a), 2)
        return pts[-1][1]
    return f
