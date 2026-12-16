# -*- coding: utf-8 -*-
import contextlib, io, json, os, random, sys, types
from datetime import date, datetime, timedelta, timezone
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import live_trader as lt
import pt_guards as G
import soxl_b1 as B

CASES = []


def chk(label, got, exp):
    CASES.append((label, got == exp, f"got={got!r} exp={exp!r}"))


S, MIN = B.SYM, 60_000
DAY = date(2026, 12, 16)
SES = B.session(DAY)
OPEN, CLOSE = SES["open_ms"], SES["close_ms"]
GUARDS = {**G.DEFAULTS, "idempotent_orders": True, "cancel_own_orders_only": True, "pretrade_risk": True,
          "kill_switch_flatten": True, "soxl_b1": True}


class FakeTime:
    def __init__(self, w):
        self.w = w

    def time(self):
        return self.w.now / 1000.0

    def sleep(self, s):
        self.w.now += int(float(s) * 1000)

    monotonic = time


class World:

    def __init__(self, now=OPEN - 40 * MIN, px=100.0, move=0.04, equity=1000.0):
        self.now, self.px, self.equity = now, px, equity
        self.pos = {"LONG": [0.0, 0.0], "SHORT": [0.0, 0.0]}
        self.phist = {k: [(0, (0.0, 0.0))] for k in self.pos}
        self.algos, self.ahist, self.ohist, self.by_cid, self.accepted = {}, {}, {}, {}, {}
        self.calls, self.trades, self.funding, self.trades_on, self.forced = [], [], [], (lambda r: True), False
        self.next_id, self.fail, self.lag = 1, {}, (lambda: 0)
        self.child, self.no_child, self.slow_child, self.slow_part, self.hide, self.hidden = [], 0, 0, 0, 0, set()
        self.m1, self.daymove = {}, move * 14 / 13
        self.history_gap, self.fee_asset = None, "USDT"

    def move(self, px, ms=1000):
        self.now += ms
        self.px = px
        t = self.now // MIN * MIN
        b = self.m1.setdefault(t, [px, px, px, px])
        b[1], b[2], b[3] = max(b[1], px), min(b[2], px), px
        for aid in sorted(self.algos):
            a = self.algos.get(aid)
            if a and (px >= a["trig"] if a["side"] == "BUY" else px <= a["trig"]):
                self._fire(aid)

    def _id(self):
        self.next_id += 1
        return self.next_id

    def _alog(self, a, status, oid=""):
        self.ahist.setdefault(a["clientAlgoId"], []).append((self.now, {
            "algoId": a["algoId"], "clientAlgoId": a["clientAlgoId"], "algoStatus": status, "actualOrderId": oid}))

    def _fire(self, aid):
        a = self.algos.pop(aid)
        oid = self._id()
        self._order(oid, None, a["side"], a["positionSide"], a["quantity"], self.child.pop(0) if self.child else 1.0)
        if self.no_child > 0:
            self.no_child -= 1
            self._alog(a, "TRIGGERED", "")
        else:
            self._alog(a, "FINISHED", str(oid))

    def _order(self, oid, cid, side, ps, q, frac=1.0):
        done = self._trade(side, ps, round(q * frac, 2), oid)
        st = "FILLED" if abs(done - q) < 1e-9 else "EXPIRED" if done else "REJECTED"
        row = {"orderId": oid, "status": st, "executedQty": str(done), "avgPrice": str(self.px if done else 0)}
        hist = self.ohist.setdefault(oid, [])
        if self.slow_child:
            part = round(done * self.slow_part, 2)
            hist.append((self.now, {**row, "status": "PARTIALLY_FILLED" if part else "NEW", "executedQty": str(part), "avgPrice": str(self.px if part else 0)}))
        hist.append((self.now + self.slow_child, row))
        if cid:
            self.by_cid[cid] = oid

    def _trade(self, side, ps, q, oid=None):
        p, opens = self.pos[ps], (side == "BUY") == (ps == "LONG")
        if q <= 0 or not opens and q > p[0] + 1e-9:
            return 0.0
        if opens:
            p[1] = (p[0] * p[1] + q * self.px) / (p[0] + q)
        p[0] = round(p[0] + (q if opens else -q), 8)
        self.phist[ps].append((self.now, tuple(p)))
        if ps:
            self.forced, oid = self.forced or oid is None, oid or self._id()
            fee = 0.0005 * q * self.px
            self.trades.append({"orderId": oid, "side": side, "positionSide": ps, "qty": str(q), "price": str(self.px), "time": self.now,
                                "commission": str(fee if self.fee_asset == "USDT" else fee / 500.0), "commissionAsset": self.fee_asset})
        return q

    def truth(self):
        cash = sum((1 if r["side"] == "SELL" else -1) * float(r["qty"]) * float(r["price"]) for r in self.trades)
        fee = sum(0.0005 * float(r["qty"]) * float(r["price"]) for r in self.trades)
        fund = 0.0
        for f in self.funding:
            net = sum((1 if r["side"] == "BUY" else -1) * float(r["qty"]) for r in self.trades if r["time"] <= f["fundingTime"])
            fund -= net * float(f["markPrice"]) * float(f["fundingRate"])
        return cash - fee + fund

    def public_get(self, url, p):
        self._maybe_fail("klines")
        if url.endswith("/fundingRate"):
            return [f for f in self.funding if p["startTime"] <= f["fundingTime"] <= p["endTime"]]
        if p["interval"] == "1m":
            return [[t, *map(str, b), "1", 0, "1"] for t, b in sorted(self.m1.items()) if t >= p["startTime"]][:p["limit"]]
        out, t = [], p["startTime"] // (15 * MIN) * 15 * MIN
        while t <= self.now and len(out) < p["limit"]:
            ny = datetime.fromtimestamp(t / 1000, timezone.utc) + timedelta(hours=B.ny_offset_h(datetime.fromtimestamp(t / 1000, timezone.utc).date()))
            hm = ny.hour * 60 + ny.minute
            o = 100.0 if hm < 720 else 100.0 * (1 + self.daymove)
            c = 100.0 if hm < 720 else (100.0 * (1 + self.daymove) if ny.date() != DAY - timedelta(days=1) else 100.0)
            if t != self.history_gap:
                out.append([t, str(o), str(max(o, c)), str(min(o, c)), str(c), "1", 0, "1"])
            t += 15 * MIN
        return out

    def _maybe_fail(self, name):
        f = self.fail.get(name)
        e = f() if callable(f) else (f.pop(0) if f else None)
        if e:
            raise RuntimeError(e)

    def _view(self, hist):
        t, got = self.now - self.lag(), None
        for at, snap in hist or []:
            if at <= t:
                got = snap
        return got

    def _req(self, method, path, params, **k):
        if path == "/fapi/v2/positionRisk":
            self._maybe_fail("position")
            rows = [{"symbol": S, "positionSide": "BOTH", "positionAmt": "0", "entryPrice": "0", "marginType": "cross", "leverage": "3"}]
            for ps in self.pos:
                q, e = self._view(self.phist[ps])
                rows.append({"symbol": S, "positionSide": ps, "positionAmt": str(q * (1 if ps == "LONG" else -1)), "entryPrice": str(e),
                             "marginType": "cross", "leverage": "3"})
            return rows
        if path == "/fapi/v1/algoOrder" and method == "GET":
            self._maybe_fail("algo_query")
            cid = params["clientAlgoId"]
            r = None if cid in self.hidden else self._view(self.ahist.get(cid))
        elif path == "/fapi/v1/order" and method == "GET":
            self._maybe_fail("query")
            r = self._view(self.ohist.get(params.get("orderId") or self.by_cid.get(params.get("origClientOrderId"))))
        elif path == "/fapi/v1/userTrades":
            self._maybe_fail("trades")
            return [dict(r) for r in self.trades if params["startTime"] <= r["time"] <= params["endTime"] and self.trades_on(r)]
        else:
            raise AssertionError((method, path))
        if r is None:
            raise RuntimeError('HTTP 400 GET x -> {"code":-2013,"msg":"Order does not exist."}')
        return dict(r)

    def open_algos(self, sym, strict=False):
        self._maybe_fail("algos")
        return [dict(v) for v in map(self._view, self.ahist.values()) if v and v["algoStatus"] == "NEW"]

    def place_stop(self, sym, side, trig, ps=None, qty=None, client_id=None):
        self.calls.append(("place_stop", side, trig, ps, qty))
        self._maybe_fail("place")
        trig, q = float(trig), float(qty)
        if any(a["clientAlgoId"] == client_id for a in self.algos.values()):
            raise RuntimeError('HTTP 400 POST -> {"code":-4015,"msg":"Client order id is duplicated"}')
        if (self.px >= trig) if side == "BUY" else (self.px <= trig):
            raise RuntimeError('HTTP 400 POST /fapi/v1/algoOrder -> {"code":-2021,"msg":"Order would immediately trigger."}')
        a = {"algoId": self._id(), "symbol": S, "side": side, "positionSide": ps, "trig": trig, "quantity": q, "clientAlgoId": client_id}
        self.algos[a["algoId"]] = a
        self.accepted[client_id] = self.accepted.get(client_id, 0) + 1
        self._alog(a, "NEW")
        if self.hide > 0:
            self.hide -= 1; self.hidden.add(client_id)
        self._maybe_fail("place_after")
        return {"algoId": a["algoId"]}

    def cancel_algo(self, aid):
        self.calls.append(("cancel", aid))
        self._maybe_fail("cancel")
        if aid not in self.algos:
            raise RuntimeError('HTTP 400 DELETE -> {"code":-2011,"msg":"Unknown order sent."}')
        self._alog(self.algos.pop(aid), "CANCELED")
        self._maybe_fail("cancel_after")

    def close_market(self, sym, side, qty, ps=None, client_id=None):
        self.calls.append(("close_market", side, qty, ps))
        self._maybe_fail("close")
        if float(qty) > self.pos[ps][0] + 1e-9:
            raise RuntimeError('HTTP 400 POST /fapi/v1/order -> {"code":-2022,"msg":"ReduceOnly Order is rejected."}')
        self.accepted[client_id] = self.accepted.get(client_id, 0) + 1
        oid = self._id()
        self._order(oid, client_id, side, ps, float(qty), self.child.pop(0) if self.child else 1.0)
        self._maybe_fail("close_after")
        return {"orderId": oid}

    def set_leverage(self, sym, lev):
        self.calls.append(("leverage", lev))

    def account_equity(self):
        self._maybe_fail("equity")
        return self.equity


class Bot:
    def __init__(self, w, guards=None, **ctx_kw):
        self.w, self.pushes, self.events = w, [], []
        self.ctx = types.SimpleNamespace(mode="real", st={"pos": {}}, guards={**GUARDS, **(guards or {})}, bx=w, emit=self.events.append,
                                         webhook="", filt={S: (0.01, 0.01, 0.01, 5.0)}, hedge=True, entries_paused=False,
                                         ks_tripped=False, bot_ks_tripped=False, lanes={}, day_pnl=None, risk_scale=1.0, acct_tag="")
        for k, v in ctx_kw.items():
            setattr(self.ctx, k, v)
        self.stats = []

    def tick(self):
        lt.time = FakeTime(self.w)
        api = lt._b1_api()
        api.public_get, api.discord_push = self.w.public_get, lambda wh, m: self.pushes.append(m)
        api.now_ms = api.srv_now_ms = lambda _c: self.w.now
        api.save_state, api.emit_throttled = (lambda c: (self.w._maybe_fail("save"), json.dumps(c.st))), (lambda c, e: c.emit(e) or False)
        api.mark_prices, api.sleep = (lambda c: {S: self.w.px, "BNBUSDT": 500.0}), (lambda s: None)
        base = api.stats_event
        api.stats_event = lambda c, k, p=0.0, f=0.0: (self.stats.append(k), base(c, k, p, f))
        if lt._b1_active(self.ctx.guards, self.ctx.mode, self.ctx.st):
            B.tick(self.ctx, api)
        self.ctx.st = json.loads(json.dumps(self.ctx.st))

    def run(self, px, seconds=60, every=15):
        for _ in range(max(1, seconds // every)):
            self.w.move(px, every * 1000)
            self.tick()

    @property
    def b1(self):
        return self.ctx.st.get("b1") or {}

    @property
    def day(self):
        return self.b1.get("day")


def armed(**kw):
    gk = {k: kw.pop(k) for k in ("guards", "ctx") if k in kw}
    w = World(**kw)
    b = Bot(w, gk.get("guards"), **gk.get("ctx", {}))
    b.tick()
    w.now = OPEN
    w.move(100.0, 100)
    b.tick()
    return w, b


def to_close(w, b, px, close=CLOSE):
    w.now = close
    b.run(px, 45)


def clean(w):
    return w.pos["LONG"][0] == 0 and w.pos["SHORT"][0] == 0 and not w.algos


def closes(w):
    return [c for c in w.calls if c[0] == "close_market"]


try:
    from zoneinfo import ZoneInfo
    ny, bad, d = ZoneInfo("America/New_York"), 0, date(2026, 1, 1)
    while d < date(2028, 1, 1):
        ses = B.session(d)
        if ses:
            a, b = (datetime.fromtimestamp(ses[k] / 1000, ny) for k in ("open_ms", "close_ms"))
            bad += (a.date(), a.hour, a.minute) != (d, 9, 30) or (b.hour, b.minute) != ((13, 0) if d.isoformat() in B.US_HALF_DAYS else (16, 0))
        d += timedelta(days=1)
    chk("日曆:兩年每個交易日的開收盤都等於紐約 9:30 / 16:00(半日市 13:00)", bad, 0)
except Exception as e:
    print("略過時區對照:", e)
chk("日曆:週末、感恩節、聖誕節休市", [B.session(date(2026, 12, 19)), B.session(date(2026, 11, 26)), B.session(date(2026, 12, 25))], [None] * 3)
try:
    B.session(date(2028, 1, 3)); chk("日曆:假日表沒涵蓋的年份要拒絕", "沒拒絕", "ValueError")
except ValueError:
    chk("日曆:假日表沒涵蓋的年份要拒絕", "ValueError", "ValueError")
chk("邊界:跳空往上用今開、往下用前收", tuple(round(v, 6) for v in B.bands(110, 100, 0.05)), (115.5, 95.0))
_bars, _d, _n = {}, date(2026, 11, 30), 0
_x = date(2026, 11, 1)
while _x < _d:
    _s = B.session(_x)
    if _s:
        _bars[_s["open_ms"]] = (100.0, 1.0); _bars[_s["close_ms"] - 15 * MIN] = (1.0, 102.0 if _x != date(2026, 11, 27) else 90.0)
    _x += timedelta(days=1)
_got = B.sigma_prev_close(_bars, _d)
chk("σ:14 天平均、前收取半日市 12:45 那根", (round(_got[0], 10), _got[1]), (round((13 * 0.02 + 0.10) / 14, 10), 90.0))
del _bars[B.session(date(2026, 11, 20))["open_ms"]]
chk("σ:缺一根就不算", B.sigma_prev_close(_bars, _d), None)
chk("旗標:只有實盤模式生效", [B.flag_on({"soxl_b1": True}, m) for m in ("real", "paper")] + [B.flag_on({}, "real")], [True, False, False])

w, b = armed()
chk("掛單:兩張觸價市價單,方向 / 價格 / 數量正確", [c for c in w.calls if c[0] == "place_stop"],
    [("place_stop", "BUY", "104", "LONG", "1"), ("place_stop", "SELL", "96", "SHORT", "1")])
b.run(103.9, 600); b.run(96.1, 600)
chk("沒碰到就不動作", (len(w.algos), b.day["own"]["LONG"]["filled"], closes(w)), (2, 0.0, []))
b.run(104.2, 15)
STOP_L, STOP_S = [("SELL", "LONG", 96.0, 1.0)], [("BUY", "SHORT", 104.0, 1.0)]
resting = lambda w: [(a["side"], a["positionSide"], a["trig"], a["quantity"]) for a in w.algos.values()]
places = lambda w: len([c for c in w.calls if c[0] == "place_stop"])
chk("做多成交 → 停損放下緣、對面進場單撤掉", resting(w), STOP_L)
w.funding.append({"fundingTime": w.now + 1800_000, "fundingRate": "0.0004", "markPrice": "108"})
b.run(108.0, 3600)
chk("盤中不重複掛、不平倉", (len(w.algos), closes(w), w.pos["LONG"][0]), (1, [], 1.0))
w.now = CLOSE - 5000; b.run(109.0, 1, 1)
chk("收盤前不平倉", w.pos["LONG"][0], 1.0)
w.now = CLOSE; b.run(110.0, 15)
chk("收盤第一輪就平倉、撤停損、結帳", (clean(w), closes(w), b.day, b.b1["last_result"]), (True, [("close_market", "SELL", "1", "LONG")], None, "close"))
b.run(110.0, 120)
rec = b.b1["closed"][0]
chk("對帳:價差 − 手續費 + 資金費 = 成交紀錄", (rec["final"], rec["src"], round(rec["pnl_usdt"], 8), round(rec["fund_usdt"], 6), b.b1["wins"]),
    (True, "trades", round(w.truth(), 8), -0.0432, 1))
chk("計分板:先 pending 再定案", b.stats, ["pending", "final_from_pending"])
chk("收盤後不再進場", (len(w.algos), b.day), (0, None))

w, b = armed()
b.run(95.5, 15)
chk("做空成交 → 停損放上緣", resting(w), STOP_S)
b.run(104.5, 15); b.run(90.0, 300)
chk("停損後結束,同一天不再進場", (clean(w), b.b1["last_result"], places(w), closes(w)), (True, "stop", 3, []))
chk("停損是虧損、等於真實損益", (b.b1["n_closed"], b.b1["wins"], round(b.b1["cum_pnl"], 8)), (1, 0, round(w.truth(), 8)))

w, b = armed(); to_close(w, b, 101.0)
chk("整天沒碰到 → 撤單收工、沒有交易", (clean(w), b.day, b.b1["last_result"], b.b1["closed"]), (True, None, "no_trade", []))

w, b = armed(); w.move(104.1); w.move(95.9); b.run(95.9, 15)
chk("兩輪之間兩邊都碰到 → 兩邊都平掉", (clean(w), b.b1["last_result"], len(closes(w))), (True, "both", 2))
b.run(95.9, 120); chk("兩邊都碰到的損益約等於停損距離", (-8.5 < b.b1["cum_pnl"] < -8.1, round(b.b1["cum_pnl"] - w.truth(), 8)), (True, 0.0))

hd = B.session(date(2026, 12, 24))
chk("半日市 13:00 收盤", (hd["close_ms"] - hd["open_ms"]) / MIN, 210.0)

w = World(); b = Bot(w); w.now = OPEN; w.move(100.0, 100); w.move(104.5, 60_000); w.move(101.0, 60_000); b.tick()
chk("晚到而且已經碰過 → 放棄", (b.b1["last_result"], w.algos), ("touched", {}))
w = World(); b = Bot(w); w.now = OPEN; w.move(100.0, 100)
for _ in range(90):
    w.move(101.0, 60_000)
b.tick()
chk("晚到但都沒碰過 → 照掛", (len(w.algos), b.day["U"]), (2, 104.0))
w = World(); b = Bot(w); w.now = OPEN; w.move(100.0, 100); w.now = CLOSE - 2 * MIN; b.tick()
chk("收盤前 5 分鐘內 → 不掛", b.b1["last_result"], "too_late")
w = World(); b = Bot(w); w.now = OPEN + 11 * MIN; w.move(100.0, 100); b.tick()
chk("9:30 那根一直讀不到 → 放棄並記錄", b.b1["last_result"], "no_open_bar")
for label, kw, ck, exp in (("權益 0", {"equity": 0.0}, {}, "equity_unreadable"), ("權益太小", {"equity": 40.0}, {}, "below_min_notional"),
                           ("單向持倉模式", {}, {"hedge": False}, "one_way_mode"), ("當日虧損已到上限", {}, {"day_pnl": -11.0}, "風控:kill_switch_daily_loss"),
                           ("有 SOXL 的 lane", {}, {"lanes": {"X": {"symbol": S}}}, "lane_conflict")):
    w, b = armed(ctx=ck, **kw)
    chk(f"{label} → 不進場", (b.b1["last_result"], w.algos), (exp, {}))
w, b = armed(guards={"reserved_symbols": ["SOXLUSDT"]}); chk("保留清單 → 不進場", (b.b1["last_result"], w.algos), ("reserved", {}))
w = World(now=OPEN - 20 * MIN); w.history_gap = B.session(date(2026, 12, 9))["open_ms"]; b = Bot(w); b.tick()
chk("歷史 K 線缺一根 → 不進場", b.b1["last_result"], "history_incomplete")
for k in ("entries_paused", "bot_ks_tripped"):
    w, b = armed(ctx={k: True}); chk(f"{k} → 不掛單", (w.algos, b.day), ({}, None))
    setattr(b.ctx, k, False); b.run(101.0, 15); chk(f"{k} 解除、仍沒碰到 → 補掛", len(w.algos), 2)
b.ctx.entries_paused = True; b.run(101.0, 15); chk("掛單後暫停 → 撤單收工", (w.algos, b.b1["last_result"]), ({}, "paused"))
w = World(now=OPEN + 3 * 86_400_000 + 60 * MIN); b = Bot(w); b.tick(); chk("週六 → 沒事", (b.day, w.calls), (None, []))
w, b = armed(guards={"soxl_b1": False}); chk("旗標關 → 完全不建狀態", (b.ctx.st, w.calls), ({"pos": {}}, []))
w, b = armed(); b.ctx.st["b1"] = None; b.run(100.0, 15, 5)
chk("狀態檔遺失、舊掛單還在 → 先撤掉再重掛,不會有四張", (len(w.algos), places(w), b.day is not None), (2, 4, True))

E503, E2021, EHARD = "HTTP 503 x -> timed out", 'HTTP 400 -> {"code":-2021,"msg":"Order would immediately trigger."}', 'HTTP 400 -> {"code":-4061,"msg":"boom"}'
ERESET = "<urlopen error [WinError 10054] 遠端主機已強制關閉一個現存的連線。>"


def opening(hide=0, **fail):
    w = World(); w.hide = hide; b = Bot(w); b.tick(); w.now = OPEN; w.move(100.0, 100); w.fail.update(fail); b.tick()
    return w, b


w, b = opening(place=[None, E2021]); b.run(100.0, 30)
chk("第二張掛單被拒(-2021)→ 第一張撤掉、今天不做", (clean(w), b.b1["last_result"]), (True, "touched_at_arm"))
for e in (E503, ERESET):
    w, b = opening(place_after=[e]); b.run(100.0, 60)
    chk(f"掛單回覆遺失但其實成功 → 查到、不重送({e[:12]})", (len(w.algos), places(w), b.day["halt"]), (2, 2, None))
    w, b = opening(place=[e]); b.run(100.0, 60)
    chk(f"掛單真的沒送到 → 不重送、收工({e[:12]})", (clean(w), places(w), b.b1["last_result"]), (True, 2, "entry_gone"))
w, b = opening(place_after=[E503]); w.move(104.2); w.move(100.0); b.run(100.0, 30)
chk("回覆遺失的進場單在查詢前就成交 → 認得、只有一份", (w.pos["LONG"][0], resting(w), max(w.accepted.values())), (1.0, STOP_L, 1))
w, b = opening(place=["HTTP 429 slow", None, None]); chk("限速 → 同一個單號重送", (len(w.algos), places(w)), (2, 3))
w, b = opening(place=['HTTP 400 -> {"code":-1007,"msg":"Timeout waiting for response"}'], place_after=[]); b.run(100.0, 10, 5)
chk("交易所說結果未知(-1007)→ 先不當成失敗", (b.day["halt"], places(w)), (None, 2))
w, b = opening(place_after=[E503], algo_query=lambda: E503); b.run(100.0, 90); w.fail.clear(); b.run(100.0, 15)
chk("查詢失敗不等於查無這張單 → 查得到之後照常", (len(w.algos), b.day["halt"]), (2, None))
w = World(); b = Bot(w); b.tick(); w.now = OPEN; w.move(100.0, 100); w.fail["place_after"] = [E503]; w.lag = lambda: 20_000; b.tick()
b.ctx.entries_paused = True; b.run(100.0, 5, 5); n1 = b.day is not None; b.run(100.0, 15, 5); w.lag = lambda: 0; b.run(100.0, 30, 5)
chk("有單還沒查到結果 → 掛單清單是空的也不收工", (n1, clean(w), b.day), (True, True, None))
w, b = opening(hide=1, place_after=[E503]); b.run(100.0, 60)
chk("送出結果不明、又一直查不到 → 收工前把殘留的單撤掉", (clean(w), b.day, b.b1["last_result"]), (True, None, "entry_gone"))
w, b = opening(hide=1, place_after=[E503]); w.move(104.2); b.run(104.2, 120)
chk("查不到的那張成交了 → 當天不結束、接手那個部位、補停損", (w.pos["LONG"][0], resting(w), b.b1["last_result"]), (1.0, STOP_L, "armed"))
to_close(w, b, 106.0); chk("接手的部位收盤照平", (clean(w), b.b1["last_result"]), (True, "close"))
w, b = opening(hide=1); w.move(104.2); b.run(104.2, 120); b.run(104.2, 600)
chk("交易所收過、但一直查不到的單成交了 → 接手一次,之後不重複計", (b.day["own"]["LONG"]["qty"], b.day["ext"]["LONG"], resting(w)), (1.0, 0.0, STOP_L))
w, b = opening(save=[None, "disk full"]); b.run(100.0, 30)
chk("單號存不進磁碟 → 那張進場單不送、今天不做", (clean(w), places(w), b.b1["last_result"]), (True, 1, "entry_failed"))
w, b = armed(); w.cancel_algo(min(w.algos)); b.run(100.0, 15)
chk("一張進場單被交易所撤掉 → 另一張也撤、收工", (clean(w), b.b1["last_result"]), (True, "entry_gone"))
w, b = armed(); w.move(104.2); w.fail["place"] = [EHARD] * 3; b.run(104.2, 60)
chk("停損連續 3 次掛不上 → 市價平倉", (clean(w), b.b1["last_result"], len(closes(w))), (True, "no_stop", 1))
w, b = armed(); w.move(104.2); w.fail["place"] = [EHARD]; b.run(104.2, 5, 5)
chk("停損還沒掛上 → 對面進場單不撤", resting(w), [("SELL", "SHORT", 96.0, 1.0)])
b.run(104.2, 5, 5); chk("下一輪補上停損、撤對面", resting(w), STOP_L)
w, b = armed(); w.move(104.2); w.fail["place_after"] = [ERESET]; b.run(104.2, 5, 5); n1 = resting(w); b.run(104.2, 15, 5)
chk("停損回覆遺失 → 查清楚前對面不撤,之後只有一張停損", (len(n1), resting(w)), (2, STOP_L))
w, b = armed(); w.move(104.2); w.fail["place_after"] = [ERESET]; w.hide = 1; b.run(104.2, 20, 5)
chk("停損送出結果不明又查不到 → 對面進場單一直留著", ("SELL", "SHORT", 96.0, 1.0) in resting(w), True)
b.run(104.2, 60, 5); w.move(95.0); b.run(95.0, 90); chk("多掛的那張停損不會造成反向部位、最後收乾淨", (clean(w), b.day), (True, None))
w, b = armed(); w.move(104.2); w.fail["place"] = [E2021]; b.run(104.2, 5, 5)
chk("停損價已越過 → 同一輪就平倉", (clean(w), b.b1["last_result"]), (True, "stop"))
w, b = armed(); w.move(104.2); w.fail["cancel"] = [EHARD]; b.run(104.2, 1, 1); w.move(95.0); b.run(95.0, 30)
chk("對面單撤不掉又被觸發 → 反向部位也平掉", (clean(w), b.day), (True, None))
w, b = armed(); w.move(104.2); w.fail["cancel_after"] = [ERESET]; b.run(104.2, 15); chk("撤單成功但回覆遺失 → 不影響", (resting(w), b.day["closing"]), (STOP_L, None))
w, b = armed(); b.run(104.2, 30); w.fail["close"] = [EHARD] * 2; w.now = CLOSE; b.run(106.0, 5, 5)
chk("收盤平倉被拒 → 停損還掛著", (w.pos["LONG"][0], resting(w)), (1.0, STOP_L))
b.run(106.0, 60); chk("重試後平掉", (clean(w), b.b1["last_result"]), (True, "close"))
for e in (E503, ERESET):
    w, b = armed(); b.run(104.2, 30); w.fail["close_after"] = [e]; to_close(w, b, 106.0); b.run(106.0, 60)
    chk(f"平倉回覆遺失但其實成功 → 不重複平({e[:12]})", (clean(w), len(closes(w)), b.b1["last_result"]), (True, 1, "close"))
    w, b = armed(); b.run(104.2, 30); w.fail["close"] = [e]; to_close(w, b, 106.0); b.run(106.0, 60)
    chk(f"平倉真的沒送到 → 查清楚後再送({e[:12]})", (clean(w), len(closes(w)), b.b1["last_result"]), (True, 2, "close"))
w, b = armed(); b.run(104.2, 30); w.fail["save"] = lambda: "disk full"; to_close(w, b, 106.0)
chk("存檔一直失敗 → 收盤照樣平倉、撤停損", clean(w), True)
w, b = armed(); w.move(104.2); w.fail["save"] = lambda: "disk full"; b.run(104.2, 15); chk("存檔一直失敗 → 停損照樣掛上", resting(w), STOP_L)
w, b = armed(); b.run(104.2, 30); w.fail["close"] = lambda: EHARD; w.now = CLOSE; b.run(106.0, 1800)
chk("平倉一直被拒 → 紀錄不會無限長大、有告警", (len(b.day["orders"]) < 12, any("平倉單被拒" in p for p in b.pushes)), (True, True))
w, b = armed(); b.run(104.2, 30); w.now = OPEN + 86_400_000 - 60 * MIN; b.run(107.0, 15)
chk("收盤時沒開機 → 重啟後第一輪平倉", (clean(w), b.b1["last_result"], b.b1["closed"][0]["date"]), (True, "close", "2026-12-16"))
w, b = armed(); w.move(104.2); w.now = OPEN + 86_400_000 - 60 * MIN; b.run(107.0, 15)
chk("成交後整天沒開機 → 重啟後認得、平掉、撤掉另一張", (clean(w), b.b1["last_result"]), (True, "close"))
w, b = armed(); b.run(104.2, 30); b.ctx.ks_tripped = True; b.run(103.0, 15)
chk("帳戶斷路器 → 平倉", (clean(w), b.b1["last_result"]), (True, "kill_switch"))
w, b = armed(); b.ctx.ks_tripped = True; b.run(100.0, 15); chk("帳戶斷路器 → 撤掛單", (clean(w), b.b1["last_result"]), (True, "kill_switch"))
w, b = armed(); b.ctx.guards["soxl_b1"] = False; b.run(100.0, 15); chk("關旗標 → 撤掛單", (clean(w), b.b1["last_result"]), (True, "flag_off"))
w, b = armed(); b.ctx.bot_ks_tripped = True; b.run(100.0, 15); chk("機器人日虧損斷路器 → 撤掛單", (clean(w), b.b1["last_result"]), (True, "bot_kill_switch"))
w, b = armed(); b.run(104.2, 30); b.ctx.guards["soxl_b1"] = False; b.run(105.0, 60)
chk("有部位時關旗標 → 續抱到收盤", (w.pos["LONG"][0], resting(w)), (1.0, STOP_L))
to_close(w, b, 106.0); b.run(106.0, 120); chk("關旗標後收盤照平、對完帳就不再運作", (clean(w), lt._b1_active(b.ctx.guards, "real", b.ctx.st)), (True, False))

for frac, label in ((0.4, "只成交 4 成"), (0.0, "觸發後被拒")):
    w, b = armed(); b.run(104.2, 30); w.child = [frac]; b.run(95.0, 15)
    chk(f"停損{label}、價格仍在停損價外 → 剩下的同一輪市價平掉", (clean(w), b.b1["last_result"]), (True, "stop"))
    b.run(95.0, 90); chk(f"停損{label}:損益對得上", round(b.b1["cum_pnl"] - w.truth(), 8), 0.0)
    w, b = armed(); b.run(104.2, 30); w.child = [frac]; w.move(95.0); b.run(98.0, 15)
    chk(f"停損{label}、價格已彈回 → 剩下的重掛停損", resting(w), [("SELL", "LONG", 96.0, round(1 - frac, 2))])
w, b = armed(); w.child = [0.3]; b.run(104.2, 15); chk("進場只成交 3 成 → 停損也是 3 成", resting(w), [("SELL", "LONG", 96.0, 0.3)])
w, b = armed(); w.child = [0.0]; b.run(104.2, 15); chk("進場觸發後被拒 → 收工", (clean(w), b.b1["last_result"]), (True, "entry_gone"))
w, b = armed(); b.run(104.2, 30); w.child = [0.6]; w.now = CLOSE; b.run(106.0, 15); chk("平倉只成交 6 成 → 同一輪補平", (clean(w), [c[2] for c in closes(w)]), (True, ["1", "0.4"]))
w, b = armed(); w.no_child = 1; b.run(104.2, 15); chk("已觸發但查不到子單 → 先不動、對面進場單留著", (len(w.algos), b.day["own"]["LONG"]["filled"]), (1, 0.0))
b.run(104.2, 90); chk("60 秒後改用部位讀數認定、補停損、告警", (resting(w), any("請到交易所核對" in p for p in b.pushes)), (STOP_L, True))

w, b = armed(); w.lag = lambda: 20_000; b.run(104.2, 15); b.run(104.2, 60, 5)
chk("查詢延遲 20 秒 → 最後只有一張停損、一份部位", (resting(w), w.pos["LONG"][0]), (STOP_L, 1.0))
w.now = CLOSE; b.run(106.0, 120, 5); chk("延遲下收盤 → 平乾淨、不重複平", (clean(w), len(closes(w)), b.day), (True, 1, None))
w, b = armed(); b.run(104.2, 30); w.slow_child = 8000; w.move(95.0); b.run(98.0, 5, 5)
chk("停損剛觸發、子單還是 NEW → 不當成停損還掛著,也不另外送單", (closes(w), places(w), b.day["closing"]), ([], 3, None))
b.run(98.0, 15, 5); chk("子單成交後結束", (clean(w), b.b1["last_result"]), (True, "stop"))
w, b = armed(); b.run(104.2, 30); w.slow_child, w.slow_part = 8000, 0.5; w.move(95.0); b.run(98.0, 5, 5)
chk("停損子單成交到一半 → 不急著補停損", (places(w), closes(w)), (3, []))
b.run(98.0, 15, 5); chk("子單全部成交後結束(只成交一半時)", (clean(w), b.b1["last_result"]), (True, "stop"))
w, b = armed(); b.run(104.2, 30); w.slow_child = 8000; w.now = CLOSE - 1000; w.move(95.0); w.child = [0.0]; b.run(95.0, 1, 1)
chk("收盤時停損剛觸發、還沒查到成交 → 不另外送平倉單", closes(w), [])
w, b = armed(); w.fail["cancel"] = [E503] * 4; w.now = CLOSE; b.run(100.0, 5, 5)
chk("收盤撤單失敗 → 當天不結束", (len(w.algos) > 0, b.day["halt"]), (True, "no_trade"))
b.run(100.0, 60); chk("撤掉之後才結束", (clean(w), b.day), (True, None))
w, b = armed(); w.now = CLOSE - 1000; w.move(104.2); w.lag = lambda: 10_000; b.run(104.2, 5, 5); w.lag = lambda: 0; b.run(104.2, 30)
chk("收盤那一刻剛觸發、讀數還沒更新 → 查到後平掉", (clean(w), b.b1["last_result"], len(closes(w))), (True, "close", 1))
w, b = armed(); b.run(104.2, 30); keep = w.phist["LONG"]; zero = [(0, (0.0, 0.0))]
for _ in range(2):
    w.phist["LONG"] = zero; b.run(104.2, 30, 15); w.phist["LONG"] = keep; b.run(104.2, 15)
chk("部位讀到零但不連續 50 秒 → 停損還在", (resting(w), b.day["ext"]["LONG"]), (STOP_L, 0.0))
w.phist["LONG"] = zero; b.run(104.2, 30, 15); w.fail["position"] = [E503]; b.run(104.2, 15); b.run(104.2, 30, 15); w.phist["LONG"] = keep; b.run(104.2, 15)
chk("中間有一次讀取失敗 → 重新計時", (resting(w), b.day["ext"]["LONG"]), (STOP_L, 0.0))

w, b = armed(); b.run(104.2, 30); w._trade("SELL", "LONG", 1.0); b.run(104.2, 30); chk("部位被交易所平掉 → 先確認 50 秒", resting(w), STOP_L)
b.run(104.2, 60); chk("確認後撤停損、結束", (w.algos, b.b1["last_result"], closes(w)), ({}, "external_close", []))
w, b = armed(); b.run(104.2, 30); w._trade("SELL", "LONG", 0.4); b.run(104.2, 90)
chk("被平掉一部分 → 停損改成剩下的數量", resting(w), [("SELL", "LONG", 96.0, 0.6)])
to_close(w, b, 106.0); chk("收盤平掉剩下的", (clean(w), [c[2] for c in closes(w)]), (True, ["0.6"]))
w, b = armed(); b.run(104.2, 30); w._trade("SELL", "LONG", 0.4); w.now = CLOSE; b.run(106.0, 15)
chk("收盤前一刻被平掉一部分 → 先送實際還在的量", closes(w)[0][2], "0.6")
b.run(106.0, 90); chk("之後乾淨結束、沒有假警報", (clean(w), b.day, any("平倉單被拒" in p for p in b.pushes)), (True, None, False))
w, b = armed(); b.run(104.2, 30); w.cancel_algo(max(w.algos)); b.run(104.2, 15); chk("停損單被交易所撤掉 → 補掛", resting(w), STOP_L)

STUCK = 10 ** 9
for part in (0, 0.5):
    w, b = armed(); b.run(104.2, 30); w.child, w.slow_child, w.slow_part = [0.0 if not part else 0.5], STUCK, 1 if part else 0
    w.move(95.0); w.slow_child = 0; b.run(98.0, 30, 5); n1 = places(w); b.run(98.0, 60, 5)
    chk(f"停損子單一直不到終態(已成交 {part})→ 先等,60 秒後重掛停損並告警", (n1, resting(w), any("超過 60 秒" in p for p in b.pushes)), (3, [("SELL", "LONG", 96.0, 1.0 - part)], True))
    to_close(w, b, 99.0); chk("收盤照樣平倉", (clean(w), b.b1["last_result"]), (True, "close"))
    b.run(99.0, 120); chk("損益對得上", (round(b.b1["cum_pnl"] - w.truth(), 8), b.b1["closed"][0]["src"]), (0.0, "trades"))
w, b = armed(); w.slow_child = STUCK; w.move(104.2); w.slow_child = 0; b.run(104.2, 180, 5)
chk("進場子單一直是 NEW、其實已成交 → 用部位讀數接手、補停損", resting(w), STOP_L)
w, b = armed(); b.run(104.2, 30); w.slow_child = STUCK; w.now = CLOSE; b.run(106.0, 5, 5); w.slow_child = 0; b.run(106.0, 180, 5)
chk("平倉單一直是 NEW、其實已成交 → 確認部位歸零後收工", (clean(w), b.day, b.b1["closed"][0]["reason"]), (True, None, "external_close"))
b.run(106.0, 120); chk("平倉單查不到成交也記對損益", (round(b.b1["cum_pnl"] - w.truth(), 8), b.b1["closed"][0]["src"]), (0.0, "trades"))

class Bad:
    def __init__(self, w, cid, err): self.w, self.cid, self.err = w, cid, err
    def __getattr__(self, k): return getattr(self.w, k)
    def _req(self, m, p, q, **k):
        if q.get("clientAlgoId") == self.cid or q.get("origClientOrderId") == self.cid: raise RuntimeError(self.err)
        return self.w._req(m, p, q, **k)


E4 = 'HTTP 400 GET x -> {"code":-1102,"msg":"boom"}'
for err in (E4, "HTTP 500 x -> oops"):
    w = World(); b = Bot(w); b.tick(); w.now = OPEN; w.move(100.0, 100); real_req = w._req
    w._req = lambda m, p, q, **k: (_ for _ in ()).throw(RuntimeError(err)) if str(q.get("clientAlgoId")) == min(w.ahist, default="", key=lambda c: w.ahist[c][0][1]["algoId"]) else real_req(m, p, q, **k)
    w.fail["place_after"] = [E503]; b.tick(); w.move(95.9); b.run(97.0, 15, 5)
    chk(f"做多進場單查詢一直失敗、做空成交 → 停損照樣馬上掛({err[:8]})", ("BUY", "SHORT", 104.0, 1.0) in resting(w), True)
    b.run(97.0, 120); w.now = CLOSE; b.run(97.0, 60)
    chk("收盤照樣平倉、不留單、不卡住", (clean(w), b.day), (True, None))
w, b = armed(); b.run(104.2, 30); w.fail["algo_query"] = lambda: E503; n0 = places(w); b.run(104.2, 240)
chk("條件單查詢端點掛掉 4 分鐘 → 停損還在就不動作", (places(w) - n0, resting(w), closes(w)), (0, STOP_L, []))
w.now = CLOSE; b.run(106.0, 15, 5); chk("端點還沒恢復也照樣收盤平倉", w.pos["LONG"][0], 0.0)
w.fail.clear(); b.run(106.0, 120); chk("恢復後收乾淨、損益正確", (clean(w), b.day, round(b.b1["cum_pnl"] - w.truth(), 8)), (True, None, 0.0))
w, b = armed(); w.fail["algo_query"] = lambda: E503; w.move(104.2); b.run(104.2, 90); n1 = resting(w); w.fail.clear(); b.run(104.2, 30)
chk("進場成交但查不到 → 用部位讀數接手補停損;查到後不重複計", (("SELL", "LONG", 96.0, 1.0) in n1, b.day["own"]["LONG"]["qty"], resting(w)), (True, 1.0, STOP_L))
w, b = armed(); b.run(104.2, 30); w.fail["algo_query"] = lambda: E503; w.move(95.9); b.run(99.0, 90); w.fail.clear(); b.run(99.0, 150)
chk("停損成交但查不到 → 以部位讀數認定;查到後損益不重複計", (clean(w), b.day, round(b.b1["cum_pnl"] - w.truth(), 8)), (True, None, 0.0))
w, b = armed(); b.run(104.2, 30); w.child = [0.4]; w.fail["algo_query"] = lambda: E503; w.move(95.9); b.run(99.0, 90); n1 = b.day["ext"]["LONG"]; w.fail.clear(); b.run(99.0, 15)
chk("停損只成交 4 成又查不到 → 先以部位讀數補記;查到後扣回,剩 6 成照管", (round(n1, 8), b.day["ext"]["LONG"], b.day["own"]["LONG"]["qty"], w.pos["LONG"][0]), (0.4, 0.0, 0.6, 0.6))
w, b = armed(); w.child, w.slow_child, w.slow_part = [1.0], 40_000, 0.8; w.move(104.2); w.slow_child = w.slow_part = 0; b.run(104.2, 15, 5); n1 = resting(w)
w.fail["query"] = lambda: E503; low = [(b.run(104.2, 5, 5), max([x[3] for x in resting(w) if x[1] == "LONG" and x[0] == "SELL"], default=0.0))[1] for _ in range(30)]
chk("進場先成交 8 成、之後查不到、又補 2 成 → 停損換成全額,途中不會縮小或消失", (n1[:1], min(low), resting(w)), ([("SELL", "LONG", 96.0, 0.8)], 0.8, STOP_L))
w, b = armed(); w.move(104.2); w.hide = 1; b.run(104.2, 90, 5); chk("停損回覆成功但交易所查不到 → 約 1 分鐘內重掛", (places(w), b.day["closing"]), (4, None))
w, b = armed(); b.run(104.2, 30); _rq = w._req; w._req = lambda m, p, q, **k: [] if p.endswith("positionRisk") else _rq(m, p, q, **k); b.run(104.2, 180)
chk("部位讀數回空清單 → 當成讀取失敗,不當成零部位", (resting(w), b.day["ext"]["LONG"]), (STOP_L, 0.0))

w, b = armed(); b.run(104.2, 30); b.ctx.st = {"pos": {}}; b.run(105.0, 15)
chk("盤中狀態檔遺失 → 先確認 50 秒,原本的停損留著", (b.day, resting(w)), (None, STOP_L))
b.run(105.0, 90); chk("接手:停損價與原本相同、只留一張、今天不再進場", (b.b1["last_result"], resting(w), places(w), b.b1["last_day"]), ("takeover", STOP_L, 4, "2026-12-16"))
to_close(w, b, 106.0); b.run(106.0, 120)
chk("接手的部位收盤平倉、損益正確", (clean(w), b.b1["n_closed"], round(b.b1["cum_pnl"] - w.truth(), 8)), (True, 1, 0.0))
w, b = armed(); w.move(104.2); b.ctx.st = {"pos": {}}; b.run(105.0, 90)
chk("剛成交就遺失狀態檔 → 接手後對面的舊進場單也撤掉", resting(w), STOP_L)
w, b = armed(); b.run(104.2, 30); b.ctx.st = {"pos": {}}; w.now = CLOSE + 60 * MIN; b.run(105.0, 120)
chk("狀態檔遺失、重啟時已收盤 → 直接平倉、撤停損", (clean(w), b.day, b.b1["last_result"]), (True, None, "close"))
b.run(105.0, 120); chk("盤外接手的損益也正確", (b.b1["closed"][0]["src"], round(b.b1["cum_pnl"] - w.truth(), 8)), ("trades", 0.0))
w, b = armed(); b.ctx.st = {"pos": {}}; w.now = CLOSE - 3 * MIN; b.run(100.0, 120)
chk("狀態檔遺失、收盤前 3 分鐘才重啟 → 殘留的進場單撤掉", (clean(w), b.b1["last_result"]), (True, "too_late"))
w, b = armed(); b.ctx.st = {"pos": {}}; w.now = CLOSE + 60 * MIN; b.run(100.0, 45); n1 = len(w.algos); b.run(100.0, 30)
chk("狀態檔遺失、收盤後才重啟 → 確認 50 秒後撤掉殘留的進場單", (n1, clean(w)), (2, True))
w, b = armed(); b.run(104.2, 30); b.ctx.st = {"pos": {}}; w.fail["klines"] = lambda: E503; b.run(105.0, 300); n1 = resting(w); b.run(105.0, 600)
chk("接手時行情一直讀不到 → 10 分鐘後直接平倉", (n1, clean(w)), (STOP_L, True))
for k, v in (("guards", {"reserved_symbols": ["SOXLUSDT"]}), ("ctx", {"lanes": {"X": {"symbol": S}}})):
    w = World(); w._trade("BUY", "LONG", 3.0); b = Bot(w, v if k == "guards" else None, **(v if k == "ctx" else {})); b.run(100.0, 120); w.now = OPEN; b.run(100.0, 180)
    chk(f"保留清單 / SOXL lane({k})→ 不接手", (w.pos["LONG"][0], closes(w)), (3.0, []))
w, b = armed(); b.run(104.2, 30); keep = w.phist["LONG"]; w.phist["LONG"] = [(0, (0.0, 0.0))]; b.run(104.2, 90); n1 = b.day; w.phist["LONG"] = keep; b.run(104.2, 120)
chk("部位讀數延遲 90 秒而提早收工 → 讀到後重新接手、補停損", (n1, resting(w)), (None, STOP_L))
b.run(95.0, 180)
chk("提早收工又接手 → 同一筆只記一次帳", (b.b1["n_closed"], len(b.b1["closed"]), round(b.b1["cum_pnl"] - w.truth(), 8), b.ctx.st["stats"]["SOXL_B1"]["pending"], b.ctx.st["stats"]["SOXL_B1"]["closed"]), (1, 1, 0.0, 0, 1))
w, b = armed(guards={"bot_daily_loss_limit_pct": 6.0}); b.run(104.2, 30); keep = w.phist["LONG"]; w.phist["LONG"] = [(0, (0.0, 0.0))]; b.run(104.2, 90); w.phist["LONG"] = keep; b.run(104.2, 120); b.run(95.0, 180)
chk("提早收工又接手 → 日虧損斷路器也只算一次", round(b.ctx.st["bot_day"]["realized"] - w.truth(), 8), 0.0)
w, b = armed(); b.run(104.2, 30); to_close(w, b, 106.0); b.run(106.0, 120); w._trade("BUY", "LONG", 1.0); b.run(107.0, 240)
chk("結完帳之後又出現部位 → 盤外直接平掉,前一筆不重複算", (clean(w), b.b1["n_closed"], round(b.b1["cum_pnl"] - w.truth(), 8)), (True, 2, 0.0))
w = World(); w._trade("BUY", "LONG", 1.0); b = Bot(w); w.now = OPEN; w.move(100.0, 100); b.tick(); n1 = places(w); b.run(100.0, 90)
chk("開盤時已有沒紀錄的部位 → 不掛進場單,確認後接手補停損", (n1, resting(w), places(w)), (0, STOP_L, 1))

w, b = armed(); b.run(104.2, 30); w.move(97.0); w._trade("SELL", "LONG", 1.0); b.run(104.0, 240)
chk("強制減倉 → 用交易所成交紀錄的價格,不用現價", (b.b1["last_result"], b.b1["closed"][0]["src"], round(b.b1["cum_pnl"] - w.truth(), 8)), ("external_close", "trades", 0.0))
w, b = armed(); b.run(104.2, 30); w.no_child = 1; w.move(95.9); b.run(99.0, 300)
w2, b2 = armed(); b2.run(104.2, 30); w2.no_child = 1; w2.trades_on = lambda r: r["side"] == "BUY"; w2.move(95.9); b2.run(99.0, 300); n1 = b2.b1["closed"][0]["final"]
w2.trades_on = lambda r: True; b2.run(99.0, 120); chk("成交紀錄只有進場那一半 → 不定案;到齊後才定案", (n1, round(b2.b1["cum_pnl"] - w2.truth(), 8)), (False, 0.0))
w2, b2 = armed(); w2.move(104.1); w2.move(95.9); w2.trades_on = lambda r: r["positionSide"] == "LONG"; b2.run(95.9, 180); n1 = b2.b1["closed"][0]["final"]
w2.trades_on = lambda r: True; b2.run(95.9, 120); chk("少了自己另一邊的成交 → 不定案;到齊後才定案", (n1, round(b2.b1["cum_pnl"] - w2.truth(), 8)), (False, 0.0))
chk("停損一直查不到子單號 → 損益仍是真值", (clean(w), b.b1["closed"][0]["src"], round(b.b1["cum_pnl"] - w.truth(), 8)), (True, "trades", 0.0))
w, b = armed(); w.trades_on = lambda r: False; b.run(104.2, 30); to_close(w, b, 106.0); b.run(106.0, 3600)
chk("成交紀錄還沒出現 → 不定案", (b.b1["n_closed"], b.b1["closed"][0]["final"]), (0, False))
w.now += 24 * 3_600_000; b.run(106.0, 15)
chk("24 小時後用估計值", (b.b1["n_closed"], b.b1["closed"][0]["src"], b.stats), (1, "estimate", ["pending", "unknown"]))
w, b = armed(guards={"bot_daily_loss_limit_pct": 6.0}); b.run(104.2, 30)
w.funding.append({"fundingTime": w.now + 1000, "fundingRate": "0.0004", "markPrice": "104"}); b.run(95.0, 120)
chk("日虧損斷路器的帳 = 定案後的真值", round(b.ctx.st["bot_day"]["realized"], 8), round(w.truth(), 8))
w, b = armed(); w.fee_asset = "BNB"; b.run(104.2, 30); to_close(w, b, 106.0); b.run(106.0, 90)
chk("手續費用 BNB 付 → 換算成 USDT", (round(b.b1["cum_pnl"], 8), b.b1["closed"][0]["fee_usdt"] > 0.1), (round(w.truth(), 8), True))
w, b = armed(); b.run(104.2, 30); b.ctx.st["b1"]["cum_ret"] = -0.70; to_close(w, b, 96.5); b.run(96.5, 120)
chk("累計回撤超過歷史最大 → 告警一次", sum("累計回撤" in p for p in b.pushes), 1)

w, b = armed(); st = b.ctx.st
chk("對帳視野:等觸發時兩邊都認得", sorted(v["ps"] for v in B.reconcile_view(st).values()), ["LONG", "SHORT"])
msgs = []; _dp, lt.discord_push = lt.discord_push, lambda wh, m: msgs.append(m)


class Rx:
    def _req(self, *a): return [r for r in w._req("GET", "/fapi/v2/positionRisk", {}) if float(r["positionAmt"])]
    def open_algos(self, s): return w.open_algos(s) if s == S else []
    def cancel_algo(self, aid): w.cancel_algo(aid)


g0 = {**GUARDS, "startup_reconcile": True, "reconcile_cancel_orphan_algos": True}
for specs in ([], [{"symbol": S}]):
    chk(f"開機對帳:自己的掛單不報孤兒、不被撤(SOXL lane {len(specs)} 條)", (lt._startup_reconcile(Rx(), st, specs, g0, "real", lambda e: None, "")["clean"], len(w.algos), msgs), (True, 2, []))
w.move(104.2)
chk("開機對帳:停機期間成交的部位不報未追蹤", lt._startup_reconcile(Rx(), st, [], g0, "real", lambda e: None, "")["clean"], True)
lt.discord_push = _dp
w, b = armed(); b.run(104.2, 30)
chk("風控視野:部位算進 bot 的帳", lt._ls_pos_view(b.ctx.st), {"SOXL_B1:LONG": {"symbol": S, "ps": "LONG", "dir": 1, "qty": 1.0, "entry": 104.2, "notional": 104.2}})
W = lambda st, now, g=GUARDS, m="real": round(B.next_wake_s(st, g, m, now, 60), 1)
chk("醒來時間:旗標關 / 模擬模式 = 原間隔", (W({}, OPEN - 5000, {}), W({}, OPEN - 5000, GUARDS, "paper")), (60, 60))
chk("醒來時間:開盤前準時、開盤後 5 秒一輪、持倉 15 秒、收盤準時", (W({}, OPEN - 10_000), W({}, OPEN + 2000), W(b.ctx.st, OPEN + 10 * MIN), W(b.ctx.st, CLOSE - 4000)), (11.7, 5.0, 15.0, 4.2))
chk("醒來時間:今天已結束 = 原間隔", W({"b1": {"last_day": "2026-12-16"}}, OPEN + 10 * MIN), 60.0)
_c = lambda g, st: [types.SimpleNamespace(guards=g, mode="real", st=st, bx=types.SimpleNamespace(clock_offset_ms=0, time_offset_ms=0))]
chk("主迴圈間隔:沒開 B1 完全不變", lt._sleep_s(_c(dict(G.DEFAULTS), {"settle_pending": [1]}), 60), 60)
_t = lt._srv_now_ms
for label, now, exp in (("平常", OPEN + 10 * MIN, 60.0), ("收盤前 5 秒", CLOSE - 5000, 5.2)):
    lt._srv_now_ms = lambda bx: now
    chk(f"別的策略有以輪數計的工作 → {label}", [round(lt._sleep_s(_c(GUARDS, {**b.ctx.st, **q}), 60), 1) for q in ({"settle_pending": [1]}, {"ls": {"algo_cleanup": [1]}})], [exp] * 2)
lt._srv_now_ms = _t

import tempfile, threading, time as _time
lt.time = _time
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "s.json"); lt.save_state(p, {"a": 1})
    if os.name == "nt":
        f = open(p, encoding="utf-8"); threading.Timer(0.5, f.close).start()
    lt.save_state(p, {"a": 2}); chk("狀態檔被別的程式開著 → 等它放開後存成功", json.load(open(p, encoding="utf-8")), {"a": 2})


class _Stop(BaseException): pass


def boot(fails, guards=None, st=None, err="timeout"):
    n, clk, push, keep = [0], [], [], {k: getattr(lt, k) for k in ("_init_equity_baseline", "_startup_clock_check", "_startup_reconcile", "symbol_filters", "Binance", "load_state", "discord_push", "time", "LOG_DIR")}

    def eq(*a):
        n[0] += 1
        if n[0] <= fails: raise RuntimeError(err)

    def rec(*a): raise _Stop()
    lt._init_equity_baseline, lt._startup_clock_check, lt._startup_reconcile = eq, (lambda *a: clk.append(n[0])), rec
    lt.symbol_filters, lt.Binance, lt.load_state = (lambda: {}), (lambda *a: types.SimpleNamespace()), (lambda p: json.loads(json.dumps(st or {})))
    lt.discord_push, lt.time = (lambda wh, m: push.append(m)), types.SimpleNamespace(sleep=lambda s: None, time=_time.time)
    g0 = lt._load_config_and_lanes
    lt._load_config_and_lanes = lambda sp, mode=None: ([], {**G.DEFAULTS, **(guards or {})}, [], set())
    try:
        with contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as lt.LOG_DIR:
            lt._bootstrap([], "real", "", "", "", "")
    except _Stop:
        r = "啟動"
    except RuntimeError:
        r = "退出"
    finally:
        lt._load_config_and_lanes = g0
        for k, v in keep.items(): setattr(lt, k, v)
    return r, n[0], bool(clk and clk[0] <= fails), len([m for m in push if "讀不到帳戶" in m])


HELD = {"b1": {"day": {"date": "2026-12-16"}}}
chk("開機讀帳戶失敗:B1 開 → 先校時再重試,約 2 分鐘後才退出", (boot(3, {"soxl_b1": True}), boot(99, {"soxl_b1": True})), (("啟動", 4, True, 0), ("退出", 12, True, 0)))
chk("開機讀帳戶失敗:還有掛單 / 部位 → 一直重試並推播一次(旗標已關也一樣)", (boot(60, {"soxl_b1": True}, HELD), boot(60, {}, HELD)), (("啟動", 61, True, 1), ("啟動", 61, True, 1)))
chk("開機讀帳戶失敗:沒用 B1 → 維持原本行為(退出)", boot(1), ("退出", 1, False, 0))


def loop(flag, rounds=3):
    n, keep = [0], {k: getattr(lt, k) for k in ("_bootstrap", "_tick", "_sleep_s", "discord_push", "time")}
    ctx = types.SimpleNamespace(guards={"soxl_b1": flag}, mode="real", st={}, bx=None, acct_tag="", emit=lambda e: None, webhook="")

    def tick(c):
        n[0] += 1
        if n[0] >= rounds: raise _Stop()
        raise OSError("disk full")
    lt._bootstrap, lt._tick, lt._sleep_s, lt.discord_push = (lambda *a, **k: ctx), tick, (lambda c, s: 0), (lambda *a: None)
    try:
        lt.run([], "real", "", "", "")
    except (_Stop, OSError):
        pass
    finally:
        for k, v in keep.items(): setattr(lt, k, v)
    return n[0]


chk("每輪出錯:B1 開 → 程式繼續跑;沒開 → 維持原本行為(退出)", (loop(True), loop(False)), (3, 1))

viol, kinds, checked = [], {}, 0
for seed in range(int(os.environ.get("B1_FUZZ", "400"))):
    rng = random.Random(seed)
    w = World(); b = Bot(w); b.tick(); w.now = OPEN
    p, lagmax, odd = rng.choice([0.0, 0.05, 0.2]), rng.choice([0, 0, 3000, 20_000]), rng.random() < 0.5
    on = [True]
    flaky = lambda errs: (lambda: rng.choice(errs) if on[0] and rng.random() < p else None)
    w.lag = lambda: rng.randint(0, lagmax) if on[0] and lagmax else 0
    for k in ("klines", "position", "algo_query", "algos", "trades", "equity", "query"):
        w.fail[k] = flaky([E503, "HTTP 429 slow", ERESET])
    for k in ("place", "cancel", "close"):
        w.fail[k] = flaky([E503, "HTTP 429 slow", EHARD, ERESET])
    for k in ("place_after", "close_after", "cancel_after", "save"):
        w.fail[k] = flaky([E503, ERESET])
    px, vol, naked, lost = 100.0, rng.choice([0.0015, 0.004, 0.01]), 0, False
    reset = False
    while w.now < CLOSE + 60 * MIN:
        if w.now >= CLOSE + 10 * MIN:
            on[0] = False
        step = int(B.next_wake_s(b.ctx.st, GUARDS, "real", w.now, 60) * 1000)
        for _ in range(3):
            px = round(px * (1 + rng.gauss(0, vol / 3)), 2)
            w.move(px, step // 3)
        if odd and on[0]:
            w.slow_child, w.slow_part = rng.choice([0, 0, 4000, 15_000]), rng.choice([0, 0.5])
            if rng.random() < 0.02:
                w.child = [rng.choice([0.0, 0.3, 0.7])]
            if rng.random() < 0.005:
                w.no_child = 1; lost = True
            if rng.random() < 0.01:
                w.slow_child = 10 ** 9
            if rng.random() < 0.0007:
                b.ctx.st, reset = {"pos": {}}, True
            if rng.random() < 0.001:
                ps = "LONG" if w.pos["LONG"][0] else "SHORT"
                w._trade(B.EXIT[ps], ps, round(w.pos[ps][0] * rng.choice([0.5, 1.0]), 2))
        b.tick()
        net = round(w.pos["LONG"][0] - w.pos["SHORT"][0], 8)
        cover = sum(a["quantity"] for a in w.algos.values() if a["side"] == ("SELL" if net > 0 else "BUY"))
        naked = 0 if net == 0 or cover >= abs(net) - 1e-9 else naked + step / 1000
        if naked > (300 if p or lagmax or odd else 20):
            viol.append((seed, "沒有停損太久", naked, w.pos, resting(w))); break
        if max(w.pos["LONG"][0], w.pos["SHORT"][0]) > max([float(c[4]) for c in w.calls if c[0] == "place_stop"][:1] + [0]) + 1e-9:
            viol.append((seed, "超量", w.pos)); break
    if not clean(w) or b.day:
        viol.append((seed, "沒收乾淨", w.pos, resting(w), (b.day or {}).get("orders")))
    if max(w.accepted.values(), default=0) > 1 or len(b.b1.get("closed", [])) > 1 and not (reset or w.forced or odd):
        viol.append((seed, "重複送單 / 一天超過一筆"))
    if len(b.b1.get("closed", [])) == 1 and not reset:
        checked += 1
        if not b.b1["n_closed"] or abs(b.b1["cum_pnl"] - w.truth()) > 1e-6:
            viol.append((seed, "損益對不上", b.b1["cum_pnl"], w.truth()))
    kinds[b.b1.get("last_result")] = kinds.get(b.b1.get("last_result"), 0) + 1
chk(f"隨機測試:API 失敗 + 讀數延遲 + 部分成交 + 強制減倉,不變式成立({kinds};核對損益 {checked} 天)", viol[:3], [])

bad = [c for c in CASES if not c[1]]
for c in CASES:
    print(("  ok  " if c[1] else "  XX  ") + c[0] + ("" if c[1] else "  " + c[2]))
print(f"soxl_b1 selftest: {len(CASES) - len(bad)}/{len(CASES)} 通過")
sys.exit(1 if bad else 0)
