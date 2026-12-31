# -*- coding: utf-8 -*-
import os, sys, re, json, types, tempfile, copy
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import listing_short as LS
import live_trader as lt
import pt_guards as G

H = LS.HOUR_MS
CASES = []


def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))


def chk_true(label, cond, info=""):
    CASES.append((f"{label}" + (f" [{info}]" if info else ""), bool(cond), True, bool(cond)))


class Clock:
    def __init__(self, t):
        self.t = int(t)


class FakeTime:

    def __init__(self, clock):
        self.clock = clock

    def time(self):
        return self.clock.t / 1000.0

    def sleep(self, s):
        self.clock.t += int(float(s) * 1000)

    def monotonic(self):
        return self.clock.t / 1000.0


class Market:

    def __init__(self, clock):
        self.clock = clock
        self.meta, self.bars, self.funding, self.finfo = {}, {}, {}, {}
        self.calls = []
        self.fail = {}

    def add_symbol(self, sym, onboard, underlying="COIN", contract="PERPETUAL", quote="USDT", step="1", tick="0.0001",
                   min_notional="5", status="TRADING"):
        self.meta[sym] = {"symbol": sym, "onboardDate": onboard, "underlyingType": underlying, "contractType": contract,
                          "quoteAsset": quote, "status": status,
                          "filters": [{"filterType": "LOT_SIZE", "stepSize": step, "minQty": step},
                                      {"filterType": "PRICE_FILTER", "tickSize": tick},
                                      {"filterType": "MIN_NOTIONAL", "notional": min_notional}]}
        self.bars.setdefault(sym, {})

    def set_bar(self, sym, t, o, h=None, l=None, c=None, v=1000.0, qv=100_000.0):
        h = o if h is None else h
        l = o if l is None else l
        c = o if c is None else c
        self.bars.setdefault(sym, {})[int(t)] = (o, h, l, c, v, qv)

    def flat_bars(self, sym, t_from, t_to, px, qv=100_000.0, v=1000.0):
        t = int(t_from)
        while t <= t_to:
            self.set_bar(sym, t, px, px, px, px, v, qv)
            t += H

    def public_get(self, url, params):
        path = url.split("/fapi/v1/")[-1]
        self.calls.append((path, dict(params)))
        if self.fail.get(path, 0) > 0:
            self.fail[path] -= 1
            raise RuntimeError(f"HTTP 500 GET {path}")
        if path == "exchangeInfo":
            return {"symbols": [dict(m) for m in self.meta.values()]}
        if path == "fundingInfo":
            return [{"symbol": s, "fundingIntervalHours": h} for s, h in self.finfo.items()]
        if path == "klines":
            sym, start, lim = params["symbol"], int(params["startTime"]), int(params["limit"])
            rows = []
            for t in sorted(self.bars.get(sym, {})):
                if t < start or t > self.clock.t:
                    continue
                o, h, l, c, v, qv = self.bars[sym][t]
                rows.append([t, str(o), str(h), str(l), str(c), str(v), t + H - 1, str(qv), 10, "0", "0", "0"])
                if len(rows) >= lim:
                    break
            return rows
        if path == "fundingRate":
            sym, a, b = params["symbol"], int(params["startTime"]), int(params["endTime"])
            return [{"symbol": sym, "fundingTime": t, "fundingRate": str(r), "markPrice": str(m) if m else ""}
                    for (t, r, m) in self.funding.get(sym, []) if a <= t <= b]
        raise AssertionError(f"unexpected GET {url}")


class FakeBx:

    def __init__(self, clock, equity=400.0, fill_px=1.001):
        self.clock = clock
        self.equity = equity
        self.fill_px = fill_px
        self.pos = {}
        self.algos = {}
        self.next_algo = 1
        self.margin, self.lev = {}, {}
        self.calls = []
        self.income = {}
        self.income_fail = 0
        self.pos_fail = 0
        self.zero_reads = 0
        self.market_mode = "ok"
        self.stop_fail = 0
        self.close_fail = 0
        self.close_mode = "ok"
        self.query_fail = False
        self.marginfail = None
        self.algos_fail = 0
        self.cancel_fail = 0
        self.stop_err = None
        self.close_clock_bump = 0
        self.orders = {}
        self.clock_offset_ms = 0
        self.time_offset_ms = 0

    def position(self, sym, ps=None):
        self.calls.append(("position", sym, ps))
        if self.pos_fail > 0:
            self.pos_fail -= 1
            raise RuntimeError("HTTP 503 GET /fapi/v2/positionRisk -> timeout")
        if self.zero_reads > 0:
            self.zero_reads -= 1
            return 0.0, 0.0
        a = self.pos.get((sym, ps), [0.0, 0.0])
        return float(a[0]), float(a[1])

    def account_equity(self):
        return self.equity

    def open_algos(self, sym, strict=False):
        if self.algos_fail > 0:
            self.algos_fail -= 1
            raise RuntimeError("HTTP 503 GET /fapi/v1/openAlgoOrders -> timeout")
        return [dict(a) for a in self.algos.values() if a["symbol"] == sym]

    def open_orders(self, sym):
        return []

    def query_order(self, sym, cid):
        if self.query_fail:
            raise RuntimeError("HTTP 503 GET /fapi/v1/order -> timeout")
        st_ = self.orders.get(cid)
        return {"status": st_} if st_ else None

    def _req(self, method, path, params):
        self.calls.append(("_req", method, path, dict(params)))
        if path == "/fapi/v2/positionRisk":
            sym = params["symbol"]
            return [{"symbol": sym, "positionSide": ps, "marginType": self.margin.get(sym, "cross"),
                     "leverage": str(self.lev.get(sym, 20))} for ps in ("LONG", "SHORT")]
        if path == "/fapi/v1/marginType":
            if self.marginfail:
                raise RuntimeError(self.marginfail)
            self.margin[params["symbol"]] = "cross"
            return {"code": 200}
        if path == "/fapi/v1/income":
            if self.income_fail > 0:
                self.income_fail -= 1
                raise RuntimeError("HTTP 503 GET /fapi/v1/income -> timeout")
            a, b = int(params["startTime"]), int(params["endTime"])
            return [r for r in self.income.get(params["symbol"], []) if a <= int(r["time"]) <= b]
        raise AssertionError(path)

    def set_leverage(self, sym, lev):
        self.calls.append(("set_leverage", sym, lev))
        self.lev[sym] = lev

    def place_market(self, sym, side, qty, position_side=None, client_id=None):
        self.calls.append(("place_market", sym, side, qty, position_side, client_id))
        q = float(qty)
        key = (sym, position_side)
        cur = self.pos.get(key, [0.0, 0.0])
        self.pos[key] = [cur[0] - q, self.fill_px]
        if client_id:
            self.orders[client_id] = "FILLED"
        if self.market_mode == "double":
            self.market_mode = "ok"
            raise RuntimeError("timed out")
        if self.market_mode == "timeout_after_fill":
            raise RuntimeError("timed out")
        return {"orderId": 1, "updateTime": self.clock.t}

    def place_stop(self, sym, exit_side, trigger_price, position_side=None, qty=None, client_id=None):
        self.calls.append(("place_stop", sym, exit_side, trigger_price, position_side, qty, client_id))
        if self.stop_err:
            raise RuntimeError(self.stop_err)
        if self.stop_fail > 0:
            self.stop_fail -= 1
            raise RuntimeError('HTTP 400 POST /fapi/v1/algoOrder -> {"code":-4061,"msg":"boom"}')
        aid = self.next_algo
        self.next_algo += 1
        self.algos[aid] = {"algoId": aid, "symbol": sym, "side": exit_side, "positionSide": position_side or "BOTH",
                           "triggerPrice": str(trigger_price), "quantity": str(qty) if qty else None,
                           "clientAlgoId": client_id}
        return {"algoId": aid}

    def cancel_algo(self, aid):
        self.calls.append(("cancel_algo", aid))
        if self.cancel_fail > 0:
            self.cancel_fail -= 1
            raise RuntimeError('HTTP 400 DELETE /fapi/v1/algoOrder -> {"code":-1001,"msg":"Internal error"}')
        if aid not in self.algos:
            raise RuntimeError('HTTP 400 DELETE /fapi/v1/algoOrder -> {"code":-2011,"msg":"Unknown order sent."}')
        del self.algos[aid]
        return {}

    def cancel_algos(self, sym, position_side=None):
        for aid in [a for a, v in self.algos.items() if v["symbol"] == sym]:
            del self.algos[aid]

    def cancel_all(self, sym):
        return {}

    def close_market(self, sym, side, qty, ps=None, client_id=None):
        self.calls.append(("close_market", sym, side, qty, ps, client_id))
        self.clock.t += self.close_clock_bump
        if self.close_fail > 0:
            self.close_fail -= 1
            raise RuntimeError('HTTP 400 POST /fapi/v1/order -> {"code":-2019,"msg":"Margin is insufficient."}')
        self.pos[(sym, ps)] = [0.0, 0.0]
        if client_id:
            self.orders[client_id] = "FILLED"
        if self.close_mode == "timeout_after_fill":
            self.close_mode = "ok"
            raise RuntimeError('HTTP 400 POST /fapi/v1/order -> {"code":-1001,"msg":"Internal error"}')
        return {"orderId": 2}

    def trigger_backstop(self, sym, ps="SHORT"):
        for aid in [a for a, v in self.algos.items() if v["symbol"] == sym]:
            del self.algos[aid]
        self.pos[(sym, ps)] = [0.0, 0.0]

    def own_stops(self, sym):
        return [a for a in self.algos.values() if a["symbol"] == sym and G.is_own_client_id(a.get("clientAlgoId"))]


def make_api(market, clock, real_core=False):
    log, pushes = [], []

    def fake_owb(bx_, sym, d, qty, sl, tp, step, tick, ps, webhook, emit, sid, guards=None, bar_t=None):
        log.append(("open_with_bracket", sym, d, qty, round(sl, 10), tp, ps, sid, bar_t))
        bx_.pos[(sym, ps)] = [-float(qty), bx_.fill_px]
        cid = G.make_client_id(sid, bar_t, "sl") if (guards or {}).get("idempotent_orders") else None
        bx_.place_stop(sym, "BUY", str(round(sl, 6)), ps, str(qty), client_id=cid)
        return {"entry_srv_ms": clock.t}

    def fake_cancel(bx_, sym, guards, ps, emit=None, own_ids=None):
        log.append(("cancel_bot_algos", sym, ps))
        for aid in [a for a, v in bx_.algos.items() if v["symbol"] == sym and G.is_own_client_id(v.get("clientAlgoId"))]:
            del bx_.algos[aid]
        return []

    api = types.SimpleNamespace(
        FAPI="https://fapi.binance.com", public_get=market.public_get,
        discord_push=lambda wh, msg: pushes.append(msg),
        now_ms=lambda ctx: clock.t, srv_now_ms=lambda b: clock.t, iso_age_s=lt._iso_age_s,
        emit_throttled=lambda ctx, ev: (ctx.emit(ev), True)[1], save_state=lambda ctx: log.append(("save_state",)),
        sleep=lambda s: None, StaleOrderError=lt.StaleOrderError,
        pre_trade_check=G.pre_trade_check, make_client_id=G.make_client_id,
        is_own_client_id=G.is_own_client_id, is_benign_cancel_err=G.is_benign_cancel_err,
        open_with_bracket=fake_owb, cancel_bot_algos=fake_cancel,
        retry=lambda fn, what, emit, dl: fn(), retry_idem=lambda fn, what, emit, dl, probe: fn(),
        probe_order=lambda b, s, c: None, fmt=lt._fmt, rs=lt._rs, ROUND_DOWN=lt.ROUND_DOWN,
        ROUND_HALF_UP=lt.ROUND_HALF_UP, CLOSE_DEADLINE_S=lt.CLOSE_DEADLINE_S, STOP_DEADLINE_S=lt.STOP_DEADLINE_S,
        mark_prices=lambda ctx: dict(getattr(market, "marks", {})),
        bot_day_add=lt._ls_bot_day_add, stats_event=lt._ls_stats_event)
    if real_core:
        api.open_with_bracket = lt.open_with_bracket
        api.retry, api.retry_idem, api.probe_order = lt._retry, lt._retry_idem, lt._probe_order
        api.cancel_bot_algos = lambda bx_, sym, guards, ps, emit=None: lt._cancel_bot_algos(bx_, sym, guards, ps, emit)
    api.pushes, api.log = pushes, log
    return api


def make_ctx(mode="paper", guards=None, equity=10000.0, bx=None):
    g = dict(G.DEFAULTS)
    g.update(guards or {})
    events = []
    st = {"pos": {}, "equity": equity, "start_equity": equity}
    if mode == "real":
        st.update(equity_src="api", equity_ts=lt.now_iso())
    ctx = types.SimpleNamespace(mode=mode, st=st, guards=g, bx=bx, emit=lambda ev: events.append(ev), webhook="",
                                filt={}, hedge=True, entries_paused=False, ks_tripped=False, bot_ks_tripped=False,
                                day_pnl=None, risk_scale=1.0, acct_tag="")
    ctx.events = events
    return ctx


def reset_cache():
    LS._CACHE.update(xinfo=None, xinfo_ms=0, finfo=None, finfo_ms=0)


def evs(ctx, typ):
    return [e for e in ctx.events if e.get("type") == typ]


T0 = 1_790_000_000_000 // H * H
REAL_G = {"idempotent_orders": True, "cancel_own_orders_only": True, "listing_short": True}


def standard_listing(mk, sym="NEWUSDT", onboard=T0, first_bar=None, px=1.0, qv=100_000.0, days=10):
    mk.add_symbol(sym, onboard)
    mk.flat_bars(sym, LS.floor_hour(onboard) if first_bar is None else first_bar, onboard + days * 24 * H, px, qv=qv)


def run_ticks(ctx, api, clock, t_from, t_to, step_ms=60_000):
    t = int(t_from)
    while t <= t_to:
        clock.t = t
        LS.tick(ctx, api)
        t += step_ms


def paper_setup(*syms, guards=None, onboard=T0, start=T0 + 10 * 60 * 1000):
    reset_cache()
    clock = Clock(start)
    mk = Market(clock)
    for s in syms:
        standard_listing(mk, s, onboard=onboard)
    ctx = make_ctx("paper", dict({"listing_short_paper": True}, **(guards or {})))
    api = make_api(mk, clock)
    LS.tick(ctx, api)
    return clock, mk, ctx, api


def real_setup(guards=None, equity=400.0, margin="cross", real_core=False, sym="RLUSDT"):
    reset_cache()
    clock = Clock(T0 + 10 * 60 * 1000)
    mk = Market(clock)
    standard_listing(mk, sym, px=1.0)
    bx = FakeBx(clock, equity)
    bx.margin[sym] = margin
    ctx = make_ctx("real", dict(REAL_G, **(guards or {})), equity=equity, bx=bx)
    api = make_api(mk, clock, real_core=real_core)
    LS.tick(ctx, api)
    clock.t = T0 + 25 * H + 30_000
    ctx.st["equity_ts"] = lt.now_iso()
    return clock, mk, bx, ctx, api


coin = dict(symbol="ABCUSDT", quoteAsset="USDT", contractType="PERPETUAL", underlyingType="COIN")
chk("F1 加密永續收", LS.is_crypto_perp(coin), True)
chk("F2 TradFi 永續不收", LS.is_crypto_perp(dict(coin, contractType="TRADIFI_PERPETUAL", underlyingType="EQUITY")), False)
chk("F3 盤前合約不收", LS.is_crypto_perp(dict(coin, underlyingType="PREMARKET")), False)
chk("F4 指數不收", LS.is_crypto_perp(dict(coin, symbol="BTCDOMUSDT", underlyingType="INDEX")), False)
chk("F5 穩定幣不收", LS.is_crypto_perp(dict(coin, symbol="USDCUSDT")), False)
chk("F6 黃金代幣不收", LS.is_crypto_perp(dict(coin, symbol="PAXGUSDT")), False)
chk("F7 季度合約不收", LS.is_crypto_perp(dict(coin, symbol="ABCUSDT_261225", contractType="CURRENT_QUARTER")), False)
chk("F8 USDC 計價不收", LS.is_crypto_perp(dict(coin, symbol="ABCUSDC", quoteAsset="USDC")), False)
bars = [dict(t=T0 + k * H, o=1, h=1, l=1, c=1, v=1, qv=50_000.0) for k in range(30)]
chk("F9 首日 24 根成交額", LS.firstday_qv(bars, T0), 24 * 50_000.0)
chk("F10 缺一根 → None", LS.firstday_qv([b for b in bars if b["t"] != T0 + 5 * H], T0), None)
chk("F11 sizing:5% × 400 / 0.37,step 1 → 54", LS.size_qty(400, 5, 1.0, 0.37, 1.0, 1.0, 5.0)[:2], (54.0, 54 * 0.37))
chk("F12 sizing:低於最小名目 → 0", LS.size_qty(50, 5, 1.0, 1.0, 1.0, 1.0, 5.0)[2], "below_min_notional")
chk("F13 sizing:risk_scale 0.5 → 一半", LS.size_qty(400, 5, 0.5, 1.0, 1.0, 1.0, 5.0)[0], 10.0)
due = T0 + 25 * H
chk("F14 時間到期(168h)", LS.exit_reason(due + 168 * H, due, 1.0, 1.0, None), "time")
chk("F15 時間優先於停損", LS.exit_reason(due + 168 * H, due, 2.0, 1.0, 1.0), "time")
chk("F16 開盤 = 1.25 × 進場 → 停損", LS.exit_reason(due + 5 * H, due, 1.25, 1.0, None), "stop")
chk("F17 開盤 1.2499 → 不停", LS.exit_reason(due + 5 * H, due, 1.2499, 1.0, None), None)
chk("F18 結算 1 小時 → fund1h", LS.exit_reason(due + 5 * H, due, 1.0, 1.0, 1.0), "fund1h")
chk("F19 結算 4 小時 → 不出", LS.exit_reason(due + 5 * H, due, 1.0, 1.0, 4.0), None)
chk("F20 1 小時間隔偵測", (LS.has_1h_gap([0, 4 * H, 5 * H]), LS.has_1h_gap([0, 4 * H, 8 * H])), (True, False))
cs = LS.checkpoint_stats([{"final": True, "ret": r, "notional": 100.0, "fund_usdt": -1.0, "reason": rs}
                          for r, rs in ((0.1, "time"), (-0.05, "stop"), (0.02, "time"), (0.03, "time"))])
chk("F21 檢查點統計(含停損比例、資金費)", (cs["n"], round(cs["mean"], 4), round(cs["win"], 2), round(cs["fund_mean"], 4),
                                 cs["stop_share"]), (4, 0.025, 0.75, -0.01, 0.25))
inc = LS.parse_income([
    {"incomeType": "REALIZED_PNL", "income": "-6.0", "asset": "USDT"},
    {"incomeType": "COMMISSION", "income": "-0.02", "asset": "USDT"},
    {"incomeType": "COMMISSION", "income": "-0.0001", "asset": "BNB"},
    {"incomeType": "FUNDING_FEE", "income": "-0.1", "asset": "USDT"},
    {"incomeType": "TRANSFER", "income": "100", "asset": "USDT"}])
chk("F22 income:只加 USDT、BNB 手續費另列、轉帳不算", (inc["arrived"], round(inc["total"], 6), inc["other_fee"]),
    (True, -6.12, {"BNB": -0.0001}))
chk("F23 income:平倉剛好打平(0)也算已入帳", LS.parse_income([{"incomeType": "REALIZED_PNL", "income": "0"}])["arrived"], True)
chk("F24 income:沒有 REALIZED_PNL → 未入帳", LS.parse_income([{"incomeType": "FUNDING_FEE", "income": "-1"}])["arrived"], False)
chk("F25 旗標:real 看 listing_short、paper 看 listing_short_paper",
    (LS.flag_on({"listing_short": True}, "real"), LS.flag_on({"listing_short": True}, "paper"),
     LS.flag_on({"listing_short_paper": True}, "paper"), LS.flag_on({"listing_short_paper": True}, "real")),
    (True, False, True, False))
chk("F26 has_work:空 → False;有部位 / 進場中 / 待結算 / 待補差額 / 待撤單 → True",
    (LS.has_work({"pos": {}, "events": {}, "closed": []}), LS.has_work({"pos": {"X": {}}}),
     LS.has_work({"events": {"X": {"status": "entering"}}}), LS.has_work({"closed": [{"final": False}]}),
     LS.has_work({"closed": [{"final": True, "late_check": True}]}), LS.has_work({"algo_cleanup": [{"symbol": "X"}]})),
    (False, True, True, True, True, True))

clock, mk, ctx, api = paper_setup("NEWUSDT")
mk.add_symbol("TSLAUSDT", T0, underlying="EQUITY", contract="TRADIFI_PERPETUAL")
mk.add_symbol("OLDUSDT", T0 - 72 * H)
reset_cache()
ctx.st["ls"]["last_scan_ms"] = 0
LS.tick(ctx, api)
ls = ctx.st["ls"]
chk("P1 啟用:start_equity = paper 權益", (ls["ver"], ls["start_equity"], ls["paper_equity"]), ("G4-v1", 10000.0, 10000.0))
chk("P2 偵測:只收新的加密永續", sorted(ls["events"]), ["NEWUSDT"])
chk("P3 新幣 filters 寫進 ctx.filt", ctx.filt.get("NEWUSDT"), (1.0, 1.0, 0.0001, 5.0))
run_ticks(ctx, api, clock, T0 + 24 * H + 58 * 60 * 1000, T0 + 24 * H + 59 * 60 * 1000)
chk("P4 t0+25h 之前不進場", (ls["events"]["NEWUSDT"]["status"], len(ls["pos"])), ("watch", 0))
mk.set_bar("NEWUSDT", T0 + 24 * H, 1.0, 1.02, 0.98, 1.0)
clock.t = T0 + 25 * H + 20_000
LS.tick(ctx, api)
p = ls["pos"].get("NEWUSDT") or {}
exp_fill = 1.0 * (1 - (0.0002 + 0.02 * 0.04))
chk_true("P5 t0+25h 開盤做空", p and ls["events"]["NEWUSDT"]["status"] == "open")
chk("P6 paper 成交價 = 開盤 × (1 − 0.02% − 2% × 振幅)", round(p.get("entry", 0), 10), round(exp_fill, 10))
chk("P7 名目 = 5% × 10000 / 價 → qty 500", p.get("qty"), 500.0)
chk("P8 保險價 = 參考價 × 1.5、due = t0+25h", (round(p.get("backstop", 0), 10), p.get("due_ms")), (1.5, T0 + 25 * H))

for off in (15, 30, 45):
    reset_cache()
    ob = T0 + off * 60 * 1000
    clock = Clock(ob + 10 * 60 * 1000)
    mk = Market(clock)
    standard_listing(mk, "OFFUSDT", onboard=ob)
    mk.set_bar("OFFUSDT", T0 + 25 * H, 1.0, 1.0, 1.0, 0.9)
    ctx = make_ctx("paper", {"listing_short_paper": True})
    api = make_api(mk, clock)
    run_ticks(ctx, api, clock, ob + 10 * 60 * 1000, T0 + 25 * H - 60_000, step_ms=10 * 60 * 1000)
    clock.t = T0 + 25 * H + 30_000
    LS.tick(ctx, api)
    pp = ctx.st["ls"]["pos"].get("OFFUSDT") or {}
    o_ev = (evs(ctx, "ls_open") or [{}])[-1]
    chk(f"P9 上市在 :{off} → t0 = 整點、t0+25h 準時進場、參考價 = 開盤", (pp.get("due_ms"), o_ev.get("late_s"), pp.get("ref")),
        (T0 + 25 * H, 30, 1.0))

reset_cache()
clock = Clock(T0 + 10 * 60 * 1000)
mk = Market(clock)
standard_listing(mk, "EARLYUSDT", onboard=T0, first_bar=T0 - 2 * H)
ctx = make_ctx("paper", {"listing_short_paper": True})
api = make_api(mk, clock)
run_ticks(ctx, api, clock, T0 + 10 * 60 * 1000, T0 + 23 * H + 30_000, step_ms=10 * 60 * 1000)
clock.t = T0 + 23 * H + 30_000
LS.tick(ctx, api)
chk("P10 第一根比上市早 2h → due = 第一根 + 25h", (ctx.st["ls"]["events"]["EARLYUSDT"].get("due_ms"),
                                            ctx.st["ls"]["events"]["EARLYUSDT"]["status"]), (T0 + 23 * H, "open"))

reset_cache()
clock = Clock(T0 + 10 * 60 * 1000)
mk = Market(clock)
standard_listing(mk, "LATEFILLUSDT")
mk.set_bar("LATEFILLUSDT", T0 + 25 * H, 1.0, 1.0, 0.95, 0.95)
ctx = make_ctx("paper", {"listing_short_paper": True})
api = make_api(mk, clock)
LS.tick(ctx, api)
clock.t = T0 + 25 * H + 10 * 60 * 1000
LS.tick(ctx, api)
pp = ctx.st["ls"]["pos"].get("LATEFILLUSDT") or {}
chk("P11 晚 10 分鐘:參考價 = 當下價 0.95、保險 = 0.95 × 1.5", (pp.get("ref"), round(pp.get("backstop", 0), 6)), (0.95, 1.425))

reset_cache()
clock = Clock(T0 + 10 * 60 * 1000)
mk = Market(clock)
standard_listing(mk, "LOWUSDT", qv=30_000.0)
standard_listing(mk, "LATEUSDT", onboard=T0 - 2 * H)
standard_listing(mk, "EXCLUSDT")
ctx = make_ctx("paper", {"listing_short_paper": True, "listing_short_exclude": ["EXCLUSDT"]})
api = make_api(mk, clock)
LS.tick(ctx, api)
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
st_ = {s: (e["status"], e.get("reason")) for s, e in ctx.st["ls"]["events"].items()}
chk("P12 首日成交額 < 100 萬 → skipped low_volume", st_["LOWUSDT"], ("skipped", "low_volume"))
chk("P13 晚到超過 60 分鐘 → missed late(有推播)", (st_["LATEUSDT"], any("晚了" in m for m in api.pushes)),
    (("missed", "late"), True))
chk("P14 人工排除 → skipped excluded", st_["EXCLUSDT"], ("skipped", "excluded"))
reset_cache()
clock = Clock(T0 + 30 * H)
mk = Market(clock)
standard_listing(mk, "PREUSDT", onboard=T0)
ctx = make_ctx("paper", {"listing_short_paper": True})
api = make_api(mk, clock)
LS.tick(ctx, api)
LS.tick(ctx, api)
chk("P15 啟用前就過了寬限 → missed before_activation(不推播)",
    (ctx.st["ls"]["events"]["PREUSDT"].get("reason"), any("晚了" in m for m in api.pushes)), ("before_activation", False))
reset_cache()
clock = Clock(T0 + 10 * 60 * 1000)
mk = Market(clock)
mk.add_symbol("NOVOLUSDT", T0)
ctx = make_ctx("paper", {"listing_short_paper": True})
api = make_api(mk, clock)
run_ticks(ctx, api, clock, T0 + 10 * 60 * 1000, T0 + 73 * H, step_ms=6 * H)
chk("P16 72 小時都沒成交量 → skipped no_volume", ctx.st["ls"]["events"]["NOVOLUSDT"].get("reason"), "no_volume")

clock, mk, ctx, api = paper_setup("TRUSDT")
clock.t = T0 + 25 * H + 30_000
mk.fail["klines"] = 1
LS.tick(ctx, api)
chk("P17 K 線讀取失敗一次 → 仍是 watch、沒推播「殘留部位」",
    (ctx.st["ls"]["events"]["TRUSDT"]["status"], any("殘留" in m for m in api.pushes)), ("watch", False))
clock.t += 60_000
LS.tick(ctx, api)
chk("P18 下一輪成功進場", ctx.st["ls"]["events"]["TRUSDT"]["status"], "open")
clock, mk, ctx, api = paper_setup("EQUSDT")
ctx.st["ls"]["paper_equity"] = 0.0
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
chk("P19 權益讀不到 → 不永久放棄(watch)", ctx.st["ls"]["events"]["EQUSDT"]["status"], "watch")
ctx.st["ls"]["paper_equity"] = 10000.0
clock.t += 60_000
LS.tick(ctx, api)
chk("P20 權益恢復 → 進場", ctx.st["ls"]["events"]["EQUSDT"]["status"], "open")

clock, mk, ctx, api = paper_setup("NEWUSDT")
mk.set_bar("NEWUSDT", T0 + 24 * H, 1.0, 1.02, 0.98, 1.0)
clock.t = T0 + 25 * H + 20_000
LS.tick(ctx, api)
ls = ctx.st["ls"]
p = dict(ls["pos"]["NEWUSDT"])
mk.set_bar("NEWUSDT", T0 + 26 * H, 1.1, 1.24, 1.05, 1.2)
mk.set_bar("NEWUSDT", T0 + 27 * H, 1.30, 1.31, 1.25, 1.3)
run_ticks(ctx, api, clock, T0 + 26 * H + 10_000, T0 + 26 * H + 70_000)
chk("P21 開盤 1.1 不停", "NEWUSDT" in ls["pos"], True)
clock.t = T0 + 27 * H + 15_000
LS.tick(ctx, api)
c = ls["closed"][-1] if ls["closed"] else {}
exit_exp = 1.30 * (1 + 0.0002 + 0.02 * ((1.24 - 1.05) / 1.1))
pnl_exp = (p["entry"] - exit_exp) * 500 - p["entry"] * 500 * 0.0005 - exit_exp * 500 * 0.0005
chk("P22 開盤 1.30 → 停損、出場價與損益(獨立算)", (c.get("reason"), round(c.get("exit", 0), 8), round(c.get("pnl_usdt", 0), 6)),
    ("stop", round(exit_exp, 8), round(pnl_exp, 6)))
chk("P23 paper 權益 = 10000 + 損益;計分板 closed 1", (round(ls["paper_equity"], 6),
                                               ctx.st["stats"]["LISTING_SHORT"]["closed"]), (round(10000 + pnl_exp, 6), 1))

clock, mk, ctx, api = paper_setup("FDUSDT")
mk.funding["FDUSDT"] = [(T0 + 28 * H, -0.01, 2.0), (T0 + 32 * H, 0.002, 1.0)]
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
p = ctx.st["ls"]["pos"]["FDUSDT"]
run_ticks(ctx, api, clock, T0 + 26 * H + 30_000, T0 + 33 * H + 30_000, step_ms=H)
chk("P24 資金費 = Σ rate × qty × mark(獨立算)", round(p["fund"], 6), round(-0.01 * 500 * 2.0 + 0.002 * 500 * 1.0, 6))
reset_cache()
mk.finfo["FDUSDT"] = 1
clock.t = T0 + 34 * H + 30_000
LS.tick(ctx, api)
c = ctx.st["ls"]["closed"][-1]
chk("P25 持有中改 1 小時結算 → fund1h 出場、損益含資金費", (c["reason"], round(c["fund_usdt"], 6)), ("fund1h", round(-9.0, 6)))
clock, mk, ctx, api = paper_setup("GAPUSDT")
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
mk.funding["GAPUSDT"] = [(T0 + 28 * H, -0.002, 1.0), (T0 + 29 * H, -0.002, 1.0)]
run_ticks(ctx, api, clock, T0 + 26 * H + 30_000, T0 + 30 * H + 30_000, step_ms=H)
chk("P26 fundingInfo 沒說、但結算相隔 1 小時 → fund1h", ctx.st["ls"]["closed"][-1]["reason"], "fund1h")
clock, mk, ctx, api = paper_setup("FIUSDT")
mk.finfo["FIUSDT"] = 1
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
chk("P27 進場時已 1h 結算 → skipped", ctx.st["ls"]["events"]["FIUSDT"]["reason"], "fund1h_at_entry")

clock, mk, ctx, api = paper_setup("TMUSDT")
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
run_ticks(ctx, api, clock, T0 + 26 * H + 30_000, T0 + (25 + 167) * H + 30_000, step_ms=H)
chk("P28 第 167 小時還在", "TMUSDT" in ctx.st["ls"]["pos"], True)
clock.t = T0 + (25 + 168) * H + 30_000
LS.tick(ctx, api)
c = ctx.st["ls"]["closed"][-1]
chk("P29 第 168 小時整點出場", (c["reason"], c["exit_ms"] // H * H), ("time", T0 + 193 * H))

clock, mk, ctx, api = paper_setup("BSUSDT")
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
mk.funding["BSUSDT"] = [(T0 + 26 * H, -0.01, 1.0)]
mk.set_bar("BSUSDT", T0 + 27 * H, 1.2, 1.6, 1.1, 1.3)
run_ticks(ctx, api, clock, T0 + 26 * H + 30_000, T0 + 28 * H + 30_000, step_ms=H)
c = ctx.st["ls"]["closed"][-1]
chk("P30 盤中衝過保險價 → backstop、成交價 ≥ 1.5、資金費有記", (c["reason"], c["exit"] >= 1.5, round(c["fund_usdt"], 6)),
    ("backstop", True, round(-0.01 * 500 * 1.0, 6)))

clock, mk, ctx, api = paper_setup("DLUSDT")
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
for t in list(mk.bars["DLUSDT"]):
    if t > T0 + 40 * H:
        del mk.bars["DLUSDT"][t]
mk.meta["DLUSDT"]["status"] = "SETTLING"
reset_cache()
run_ticks(ctx, api, clock, T0 + 26 * H + 30_000, T0 + 45 * H + 30_000, step_ms=H)
chk("P31 下市 → delisted 出場、名額釋放", (ctx.st["ls"]["closed"][-1]["reason"], len(ctx.st["ls"]["pos"])), ("delisted", 0))

clock, mk, ctx, api = paper_setup(*[f"M{k}USDT" for k in range(8)])
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
ls = ctx.st["ls"]
chk("P32 最多 6 筆,其餘 skipped max_open", (len(ls["pos"]), sorted(e.get("reason") for e in ls["events"].values()
                                                               if e["status"] == "skipped")), (6, ["max_open", "max_open"]))

for flag, reason in (("entries_paused", "paused"), ("ks_tripped", "kill_switch")):
    clock, mk, ctx, api = paper_setup("GTUSDT")
    setattr(ctx, flag, True)
    clock.t = T0 + 25 * H + 30_000
    LS.tick(ctx, api)
    chk(f"P33 {flag} → 不開新倉", ctx.st["ls"]["events"]["GTUSDT"].get("reason"), reason)
clock, mk, ctx, api = paper_setup("GTUSDT")
ctx.bot_ks_tripped = True
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
chk("P33b bot 日虧損斷路器跳閘 → 本模組照常進場(不讓自己的虧損擋自己)", ctx.st["ls"]["events"]["GTUSDT"]["status"], "open")


def two_listings_one_open(guards=None):
    reset_cache()
    clock = Clock(T0 + 10 * 60 * 1000)
    mk = Market(clock)
    standard_listing(mk, "A1USDT", onboard=T0)
    standard_listing(mk, "A2USDT", onboard=T0 + 5 * H)
    ctx = make_ctx("paper", dict({"listing_short_paper": True}, **(guards or {})))
    api = make_api(mk, clock)
    LS.tick(ctx, api)
    clock.t = T0 + 5 * H + 20 * 60 * 1000
    ctx.st["ls"]["last_scan_ms"] = 0
    reset_cache()
    LS.tick(ctx, api)
    clock.t = T0 + 25 * H + 30_000
    LS.tick(ctx, api)
    return clock, mk, ctx, api


for key in ("listing_short_max_open", "listing_short_size_pct"):
    clock, mk, ctx, api = two_listings_one_open()
    ctx.guards[key] = 0
    mk.set_bar("A1USDT", T0 + 26 * H, 1.3)
    run_ticks(ctx, api, clock, T0 + 26 * H + 30_000, T0 + 31 * H, step_ms=30 * 60 * 1000)
    chk(f"P34 {key}=0:既有部位照停損出場、新事件不進場",
        (ctx.st["ls"]["closed"][-1]["reason"] if ctx.st["ls"]["closed"] else None, len(ctx.st["ls"]["pos"]),
         ctx.st["ls"]["events"]["A2USDT"]["status"], ctx.ls_diag.get("entries_on")), ("stop", 0, "watch", False))

clock, mk, ctx, api = two_listings_one_open()
ctx.guards["listing_short_paper"] = False
chk("P35 旗標關、有部位 → live_trader 仍會呼叫(只管理)", lt._ls_active(ctx.guards, "paper", ctx.st), True)
mk.set_bar("A1USDT", T0 + 26 * H, 1.3)
run_ticks(ctx, api, clock, T0 + 26 * H + 30_000, T0 + 31 * H, step_ms=30 * 60 * 1000)
chk("P36 旗標關:停損照樣出場、不再進新事件", (ctx.st["ls"]["closed"][-1]["reason"], ctx.st["ls"]["events"]["A2USDT"]["status"]),
    ("stop", "watch"))
chk("P37 部位清空後 → live_trader 不再呼叫", lt._ls_active(ctx.guards, "paper", ctx.st), False)
chk("P38 從沒開過 → 不呼叫(位元同前)", lt._ls_active(dict(G.DEFAULTS), "real", {"pos": {}}), False)

for pause in (False, True):
    clock, mk, ctx, api = paper_setup(guards={"listing_short_kill_pause": pause})
    ls = ctx.st["ls"]
    cfg = LS._cfg(ctx)
    for k in range(3):
        rec = {"pnl_usdt": -105.0, "final": True, "final_src": "paper", "ret": -0.21, "notional": 500.0,
               "equity_at_entry": 1500.0}
        ls["closed"].append(rec)
        LS._book(ctx, api, ls, cfg, rec)
    chk(f"P39 K1 未到(複利權益剩 80.4%)(pause={pause})", (ls["kill_alerted"], round(ls["cum_log"], 4)),
        (False, round(3 * __import__("math").log(0.93), 4)))
    rec = {"pnl_usdt": -1.0, "final": True, "final_src": "paper", "ret": -0.01, "notional": 100.0, "equity_at_entry": 100.0}
    ls["closed"].append(rec)
    LS._book(ctx, api, ls, cfg, rec)
    chk(f"P40 K1 觸發(複利權益剩 79.6%)(pause={pause})",
        (ls["kill_alerted"], len(evs(ctx, "ls_kill")), any("−20%" in m for m in api.pushes)), (True, 1, True))
    LS._book(ctx, api, ls, cfg, dict(rec))
    chk(f"P41 K1 不重複告警(pause={pause})", len(evs(ctx, "ls_kill")), 1)
    chk_true(f"P42 K1 推播建議 max_open=0 而不是關旗標(pause={pause})",
             pause or any("listing_short_max_open = 0" in m for m in api.pushes))
    standard_listing(mk, "AFTERUSDT", onboard=T0)
    clock.t = T0 + 20 * 60 * 1000
    ls["last_scan_ms"] = 0
    reset_cache()
    LS.tick(ctx, api)
    clock.t = T0 + 25 * H + 30_000
    LS.tick(ctx, api)
    got = ls["events"]["AFTERUSDT"]
    chk(f"P43 K1 之後 pause={pause} 的新事件", (got["status"], got.get("reason")),
        ("skipped", "k1_pause") if pause else ("open", None))

clock, mk, ctx, api = paper_setup()
ls = ctx.st["ls"]
cfg = LS._cfg(ctx)
for k in range(50):
    rec = {"pnl_usdt": 1.0, "final": True, "final_src": "paper", "ret": 0.02, "notional": 50.0, "fund_usdt": -0.1,
           "reason": "stop" if k % 5 == 0 else "time", "equity_at_entry": 1000.0}
    ls["closed"].append(rec)
    LS._book(ctx, api, ls, cfg, rec)
chk("P44 第 50 個事件檢查點一次", (ls["checkpoints_done"], len(evs(ctx, "ls_checkpoint"))), ([50], 1))
msg = next((m for m in api.pushes if "檢查點" in m), "")
chk_true("P45 檢查點含歷史對照、停損比例 20%、資金費歷史", "+2.9%" in msg and "被停損 20%" in msg and "28%" in msg
         and "-0.31%" in msg, msg[:200])

clock, mk, ctx, api = paper_setup("VRUSDT")
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
ctx.st["ls"]["ver"] = "G4-v0"
standard_listing(mk, "NEWVERUSDT", onboard=T0 + 25 * H)
reset_cache()
mk.set_bar("VRUSDT", T0 + 26 * H, 1.3)
clock.t = T0 + 26 * H + 30_000
LS.tick(ctx, api)
chk("P46 改版有部位 → 照停損出場、推播一次、沒有掃新上市",
    (ctx.st["ls"]["ver"], ctx.st["ls"]["closed"][-1]["reason"], len(evs(ctx, "ls_version_drain")),
     "NEWVERUSDT" in ctx.st["ls"]["events"]), ("G4-v0", "stop", 1, False))
clock.t += 60_000
LS.tick(ctx, api)
chk("P47 清空後 → 舊版封存進 ls_archive、新版啟用", (ctx.st["ls_archive"][-1]["ver"], ctx.st["ls"]["ver"],
                                              ctx.st["ls_archive"][-1]["closed"][-1]["symbol"]), ("G4-v0", "G4-v1", "VRUSDT"))
clock, mk, ctx, api = paper_setup()
ctx.st["ls"]["ver"] = "G4-v0"
LS.tick(ctx, api)
ctx.st["ls"]["ver"] = "G4-v0"
LS.tick(ctx, api)
chk("P48 沒部位的改版 → 直接封存;再改一次不覆寫前一份", len(ctx.st.get("ls_archive") or []), 2)

clock, mk, ctx, api = paper_setup()
ls = ctx.st["ls"]
old = clock.t - LS.EVENT_KEEP_MS - 1
ls["events"] = {"A": {"status": "closed", "first_seen_ms": old}, "B": {"status": "watch", "first_seen_ms": old, "onboard_ms": old},
                "C": {"status": "open", "first_seen_ms": old}, "D": {"status": "entering", "first_seen_ms": old},
                "E": {"status": "skipped", "first_seen_ms": clock.t}}
LS._housekeeping(ctx, api, ls, LS._cfg(ctx), clock.t)
chk("P49 housekeeping", sorted(ls["events"]), ["B", "C", "D", "E"])


def lifecycle(roundtrip):
    clock, mk, ctx, api = paper_setup("JSUSDT")
    mk.funding["JSUSDT"] = [(T0 + 28 * H, -0.01, 1.0)]
    mk.set_bar("JSUSDT", T0 + 30 * H, 1.3)
    t = T0 + 25 * H + 30_000
    while t <= T0 + 31 * H:
        clock.t = t
        LS.tick(ctx, api)
        if roundtrip:
            ctx.st = json.loads(json.dumps(ctx.st, allow_nan=False))
        t += 30 * 60 * 1000
    c = ctx.st["ls"]["closed"][-1]
    return (c["reason"], round(c["pnl_usdt"], 9), round(c["fund_usdt"], 9))
chk("P50 每輪 JSON 存讀(allow_nan=False)結果相同", lifecycle(True), lifecycle(False))

st0 = {"pos": {"GONE_LANE": {"symbol": "ABCUSDT", "dir": 1, "qty": 1}}, "ls": {"ver": "G4-v1", "pos": {"NEWUSDT": {"qty": 5}}}}
c0 = types.SimpleNamespace(st=st0, lanes={}, mode="paper", bx=None, filt={}, emit=lambda e: None, webhook="", guards={})
lt._cleanup_stale_state(c0)
chk("P51 _cleanup_stale_state 只清 st['pos']", (st0["pos"], st0["ls"]["pos"]), ({}, {"NEWUSDT": {"qty": 5}}))

clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
ls = ctx.st["ls"]
owb = [x for x in api.log if x[0] == "open_with_bracket"]
chk("R1 進場:方向 −1、保險 = 開盤 × 1.5、無 TP、SHORT、sid、bar_t = due",
    owb[0][1:] if owb else None, ("RLUSDT", -1, 20.0, 1.5, None, "SHORT", "LS_RLUSDT", T0 + 25 * H))
p = ls["pos"].get("RLUSDT") or {}
chk("R2 部位記交易所的進場價與數量", (p.get("qty"), p.get("entry"), p.get("ps")), (20.0, 1.001, "SHORT"))
saves = [i for i, x in enumerate(api.log) if x == ("save_state",)]
chk_true("R3 送單前先存檔(進場中標記),進場後再存一次", owb and len(saves) >= 2 and saves[0] < api.log.index(owb[0]))
chk_true("R4 槓桿設成 3", ("set_leverage", "RLUSDT", 3) in bx.calls)
chk("R5 部位投影(對帳 / 風控 / 斷路器用)", LS.position_view(ctx.st),
    {"LS_RLUSDT": {"symbol": "RLUSDT", "ps": "SHORT", "qty": 20.0, "dir": -1, "entry": 1.001, "notional": 20.0 * 1.001}})

clock, mk, bx, ctx, api = real_setup({"bot_daily_loss_limit_pct": 6.0})
LS.tick(ctx, api)
ls = ctx.st["ls"]
mk.set_bar("RLUSDT", T0 + 26 * H, 1.3)
clock.t = T0 + 26 * H + 20_000
mk.marks = {"RLUSDT": 1.3}
n0 = len(bx.calls)
api.log.clear()
LS.tick(ctx, api)
cl = [x for x in bx.calls[n0:] if x[0] == "close_market"]
chk("R6 停損:BUY、qty、SHORT、冪等 client id", (cl[0][1:5] if cl else None, bool(cl and str(cl[0][5]).startswith("pt-"))),
    (("RLUSDT", "BUY", "20", "SHORT"), True))
i_cl = next(i for i, x in enumerate(bx.calls) if x[0] == "close_market")
i_ca = next((i for i, x in enumerate(bx.calls) if x[0] == "cancel_algo" and i > n0), None)
chk("R7 平倉之後才撤保險單;部位已移除", (i_ca is not None and i_ca > i_cl, len(bx.own_stops("RLUSDT")), "RLUSDT" in ls["pos"]),
    (True, 0, False))
rec = ls["closed"][-1]
est = (1.001 - 1.3) * 20 - 20 * (1.001 + 1.3) * 0.0005
chk("R8 平倉先記估計(未定案);估計值進 bot 日虧損;計分板 pending 1",
    (rec["reason"], rec["final"], round(rec["pnl_usdt"], 9), round(ctx.st["bot_day"]["realized"], 9),
     ctx.st["stats"]["LISTING_SHORT"].get("pending"), ls["n_closed"]), ("stop", False, round(est, 9), round(est, 9), 1, 0))
ent = rec["entry_srv_ms"]
bx.income["RLUSDT"] = [{"time": ent + 1000, "incomeType": "COMMISSION", "income": "-0.01", "asset": "USDT"},
                       {"time": ent + 30 * 60 * 1000, "incomeType": "FUNDING_FEE", "income": "-0.1", "asset": "USDT"},
                       {"time": clock.t, "incomeType": "REALIZED_PNL", "income": "-5.98", "asset": "USDT"},
                       {"time": clock.t, "incomeType": "COMMISSION", "income": "-0.01", "asset": "USDT"},
                       {"time": clock.t + 20 * H, "incomeType": "REALIZED_PNL", "income": "99", "asset": "USDT"}]
clock.t += 30_000
LS.tick(ctx, api)
chk("R9 60 秒內不結算", rec["final"], False)
clock.t += 60_000
LS.tick(ctx, api)
q = [c[3] for c in bx.calls if c[0] == "_req" and c[2] == "/fapi/v1/income"]
chk("R10 income 窗 = 進場前 5 分鐘 ~ 平倉後 15 分鐘", (q[-1]["startTime"], q[-1]["endTime"]) if q else None,
    (ent - 5 * 60 * 1000, rec["exit_ms"] + 15 * 60 * 1000))
chk("R11 income 定案(含進場手續費與資金費,不含窗外)",
    (rec["final"], rec["final_src"], round(rec["pnl_usdt"], 6), round(rec["fund_usdt"], 6), round(rec["fee_usdt"], 6), ls["n_closed"]),
    (True, "income", -6.1, -0.1, 0.02, 1))
chk("R12 bot 日虧損補差額 = 真值;計分板 closed 1、pending 0、realized = 真值",
    (round(ctx.st["bot_day"]["realized"], 6), ctx.st["stats"]["LISTING_SHORT"]["closed"],
     ctx.st["stats"]["LISTING_SHORT"]["pending"], round(ctx.st["stats"]["LISTING_SHORT"]["realized"], 6)),
    (-6.1, 1, 0, -6.1))

clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
ls = ctx.st["ls"]
run_ticks(ctx, api, clock, T0 + 26 * H + 20_000, T0 + (25 + 168) * H + 20_000, step_ms=H)
rec = ls["closed"][-1]
chk("R13 時間出場", rec["reason"], "time")
bx.income_fail = 1000
for k in range(30):
    clock.t += 61_000
    LS.tick(ctx, api)
n_inc = sum(1 for c in bx.calls if c[0] == "_req" and c[2] == "/fapi/v1/income")
chk("R14 income 一直錯誤 → 24h 內不結帳;3 次後退避成每 10 分鐘一次", (rec["final"], rec.get("api_errs", 0) >= 3, n_inc <= 8),
    (False, True, True))
bx.income_fail = 0
clock.t += 61_000
LS.tick(ctx, api)
q = [c[3] for c in bx.calls if c[0] == "_req" and c[2] == "/fapi/v1/income"]
clock.t += 11 * 60 * 1000
LS.tick(ctx, api)
q = [c[3] for c in bx.calls if c[0] == "_req" and c[2] == "/fapi/v1/income"]
chk_true("R15 7 天的持有 → 分段查(每段 < 7 天,首尾相接)", len(q) >= 2 and all(x["endTime"] - x["startTime"] < 7 * 24 * H for x in q[-2:])
         and q[-1]["startTime"] == q[-2]["endTime"] + 1)
clock.t = rec["exit_ms"] + 24 * H + 1000
LS.tick(ctx, api)
chk("R16 24 小時沒入帳 → 估計值結帳、計分板記 unknown(不進 closed)",
    (rec["final"], rec["final_src"], ctx.st["stats"]["LISTING_SHORT"].get("unknown"), ctx.st["stats"]["LISTING_SHORT"]["closed"]),
    (True, "estimate", 1, 0))
chk("R16b 估計值結帳後:計分板 pending 0、unknown 1", (ctx.st["stats"]["LISTING_SHORT"].get("pending"),
                                                ctx.st["stats"]["LISTING_SHORT"].get("unknown")), (0, 1))
cum0, est0 = ls["cum_pnl"], rec["pnl_usdt"]
bx.income["RLUSDT"] = [{"time": rec["exit_ms"], "incomeType": "REALIZED_PNL", "income": "3.0", "asset": "USDT"}]
clock.t += 11 * 60 * 1000
LS.tick(ctx, api)
chk("R17 之後入帳 → 補差額一次、計分板 unknown → closed",
    (rec["final_src"], round(ls["cum_pnl"] - cum0, 9), ls["n_closed"], ctx.st["stats"]["LISTING_SHORT"]["unknown"],
     ctx.st["stats"]["LISTING_SHORT"]["closed"]), ("income_late", round(3.0 - est0, 9), 1, 0, 1))
eqe = rec["equity_at_entry"]
chk("R17b 補差額後 K1 的累計 = log(1 + 真值 ÷ 進場權益)", round(ls["cum_log"], 12), round(__import__("math").log1p(3.0 / eqe), 12))
cum1, closed1 = ls["cum_pnl"], ctx.st["stats"]["LISTING_SHORT"]["closed"]
for k in range(3):
    clock.t += 11 * 60 * 1000
    LS.tick(ctx, api)
chk("R17c 之後再查也不會重複記(只補一次)", (round(ls["cum_pnl"], 9), ctx.st["stats"]["LISTING_SHORT"]["closed"], rec.get("late_check")),
    (round(cum1, 9), closed1, False))

clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
ls = ctx.st["ls"]
mk.set_bar("RLUSDT", T0 + 26 * H, 1.3)
bx.close_fail = 2
clock.t = T0 + 26 * H + 20_000
LS.tick(ctx, api)
chk("R18 平倉失敗:部位還在、closing=stop、保險單還在、推播", ("RLUSDT" in ls["pos"], ls["pos"]["RLUSDT"].get("closing"),
                                                    len(bx.own_stops("RLUSDT")), any("平倉(stop)失敗" in m for m in api.pushes)),
    (True, "stop", 1, True))
clock.t += 60_000
LS.tick(ctx, api)
chk("R19 第二次也失敗:同一小時不重複推播", sum(1 for m in api.pushes if "平倉(stop)失敗" in m), 1)
clock.t += 60_000
LS.tick(ctx, api)
chk("R20 第三輪成功、原因維持 stop", (("RLUSDT" in ls["pos"]), ls["closed"][-1]["reason"]), (False, "stop"))

clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
ls = ctx.st["ls"]
mk.set_bar("RLUSDT", T0 + 26 * H, 1.3)
bx.close_mode = "timeout_after_fill"
clock.t = T0 + 26 * H + 20_000
LS.tick(ctx, api)
chk("R21 平倉回錯誤:closing 保留、close_attempted", (ls["pos"]["RLUSDT"].get("closing"), ls["pos"]["RLUSDT"].get("close_attempted")),
    ("stop", True))
for k in range(2):
    clock.t += 60_000
    LS.tick(ctx, api)
chk("R22 確認零部位後結算,原因維持 stop", (("RLUSDT" in ls["pos"]), ls["closed"][-1]["reason"]), (False, "stop"))

clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
ls = ctx.st["ls"]
bx.zero_reads = 1
clock.t = T0 + 26 * H + 20_000
mk.set_bar("RLUSDT", T0 + 26 * H, 1.05)
LS.tick(ctx, api)
chk("R23 一次讀到零 → 不結算、保險單還在", ("RLUSDT" in ls["pos"], len(bx.own_stops("RLUSDT")), bool(ls["pos"]["RLUSDT"].get("flat_seen_ms"))),
    (True, 1, True))
clock.t += 60_000
LS.tick(ctx, api)
chk("R24 下一輪讀到部位 → 清掉零讀數標記、照常管理", ("RLUSDT" in ls["pos"], ls["pos"]["RLUSDT"].get("flat_seen_ms")), (True, None))

for case, exp in (("backstop", "backstop"), ("manual", "external_close"), ("delist", "delisted")):
    clock, mk, bx, ctx, api = real_setup()
    LS.tick(ctx, api)
    ls = ctx.st["ls"]
    if case == "backstop":
        bx.trigger_backstop("RLUSDT")
        mk.marks = {"RLUSDT": 1.2}
    else:
        bx.pos[("RLUSDT", "SHORT")] = [0.0, 0.0]
        mk.marks = {"RLUSDT": 0.9}
        if case == "delist":
            mk.meta["RLUSDT"]["status"] = "SETTLING"
            reset_cache()
    mk.set_bar("RLUSDT", T0 + 26 * H, 0.9)
    clock.t = T0 + 26 * H + 10_000
    LS.tick(ctx, api)
    clock.t += 60_000
    LS.tick(ctx, api)
    chk(f"R25 部位不見({case})→ {exp}、殘留保險單撤掉", (ls["closed"][-1]["reason"] if ls["closed"] else None,
                                               len(bx.own_stops("RLUSDT"))), (exp, 0))

clock, mk, bx, ctx, api = real_setup()
bx.pos[("RLUSDT", "SHORT")] = [-7.0, 1.0]
LS.tick(ctx, api)
chk("R26 已有同側部位(沒有進場中標記)→ skipped、沒送單", (ctx.st["ls"]["events"]["RLUSDT"].get("reason"),
                                                      [x for x in api.log if x[0] == "open_with_bracket"]), ("position_exists", []))
clock, mk, bx, ctx, api = real_setup(margin="isolated")
LS.tick(ctx, api)
chk_true("R27 逐倉 → 送 marginType CROSSED 後進場", any(c[0] == "_req" and c[2] == "/fapi/v1/marginType" for c in bx.calls)
         and "RLUSDT" in ctx.st["ls"]["pos"])
clock, mk, bx, ctx, api = real_setup(margin="isolated")
bx.marginfail = 'HTTP 400 POST /fapi/v1/marginType -> {"code":-4048,"msg":"Margin type cannot be changed"}'
LS.tick(ctx, api)
chk("R28 改不成全倉 → skipped margin_type", ctx.st["ls"]["events"]["RLUSDT"].get("reason"), "margin_type")
clock, mk, bx, ctx, api = real_setup({"pretrade_risk": True, "max_position_leverage": 0.01})
LS.tick(ctx, api)
chk("R29 pre_trade_check 擋 → skipped", ctx.st["ls"]["events"]["RLUSDT"].get("reason"), "pretrade:max_position_leverage")

clock, mk, bx, ctx, api = real_setup({"kill_switch_flatten": True})
LS.tick(ctx, api)
ctx.ks_tripped = True
clock.t += 60_000
LS.tick(ctx, api)
chk("R30 斷路器清倉", (ctx.st["ls"]["closed"][-1]["reason"], "RLUSDT" in ctx.st["ls"]["pos"]), ("kill_switch", False))

_orig_time = lt.time


LT_PUSHES = []


def with_fake_time(clock, fn):
    lt.time = FakeTime(clock)
    _dp = lt.discord_push
    lt.discord_push = lambda wh, msg: LT_PUSHES.append(msg)
    try:
        return fn()
    finally:
        lt.time = _orig_time
        lt.discord_push = _dp


clock, mk, bx, ctx, api = real_setup(real_core=True)
with_fake_time(clock, lambda: LS.tick(ctx, api))
pm = [c for c in bx.calls if c[0] == "place_market"]
ps_ = [c for c in bx.calls if c[0] == "place_stop"]
chk("RB1 真核心進場:SELL+SHORT 市價、BUY+SHORT 保險 1.5、client id pt-",
    (pm[0][2], pm[0][4], str(pm[0][5]).startswith("pt-"), ps_[0][2], ps_[0][3], ps_[0][4], ps_[0][5]) if pm and ps_ else None,
    ("SELL", "SHORT", True, "BUY", "1.5", "SHORT", "20"))
chk("RB2 真核心進場後:部位已記、保險單一張", (ctx.st["ls"]["events"]["RLUSDT"]["status"], len(bx.own_stops("RLUSDT"))), ("open", 1))

clock, mk, bx, ctx, api = real_setup(real_core=True)
bx.market_mode = "timeout_after_fill"
bx.query_fail = True
with_fake_time(clock, lambda: LS.tick(ctx, api))
ls = ctx.st["ls"]
st_rl = ls["events"]["RLUSDT"]["status"]
pos_q = (ls["pos"].get("RLUSDT") or {}).get("qty")
chk("RB3 結果不明 → 接管:部位以交易所數量記帳、保險單蓋住全部",
    (st_rl, pos_q, len(bx.own_stops("RLUSDT")), sum(float(a["quantity"]) for a in bx.own_stops("RLUSDT"))),
    ("open", abs(bx.pos[("RLUSDT", "SHORT")][0]), 1, abs(bx.pos[("RLUSDT", "SHORT")][0])))
chk_true("RB4 接管有推播", any("送單結果不明" in m for m in api.pushes))

clock, mk, bx, ctx, api = real_setup(real_core=True)
bx.stop_fail = 1
bx.close_fail = 1
with_fake_time(clock, lambda: LS.tick(ctx, api))
ls = ctx.st["ls"]
chk("RB5 緊急平倉失敗 → 推播 🆘(不再謊稱已平倉)", (any("🆘" in m for m in LT_PUSHES), any("已緊急平倉" in m for m in LT_PUSHES)),
    (True, False))
chk("RB6 模組接管裸倉並補掛保險單", (ls["events"]["RLUSDT"]["status"], len(bx.own_stops("RLUSDT"))), ("open", 1))

clock, mk, bx, ctx, api = real_setup(real_core=True)
bx.stop_fail = 1
with_fake_time(clock, lambda: LS.tick(ctx, api))
chk("RB7 緊急平倉成功 → 進場中,等確認", ctx.st["ls"]["events"]["RLUSDT"]["status"], "entering")
clock.t += 60_000
with_fake_time(clock, lambda: LS.tick(ctx, api))
chk("RB8 不到 2 分鐘 → 還在等", ctx.st["ls"]["events"]["RLUSDT"]["status"], "entering")
clock.t += 90_000
with_fake_time(clock, lambda: LS.tick(ctx, api))
pm = [c for c in bx.calls if c[0] == "place_market" and c[2] == "SELL"]
chk("RB9 確認沒部位 → 同一輪在寬限期內重試(attempt 2)", (len(evs(ctx, "ls_entry_retry")), ctx.st["ls"]["events"]["RLUSDT"].get("attempts")),
    (1, 2))
chk("RB10 第 2 次進場成功、client id 和第 1 次不同", (ctx.st["ls"]["events"]["RLUSDT"]["status"], len(pm), pm[0][5] != pm[-1][5]),
    ("open", 2, True))

clock, mk, bx, ctx, api = real_setup(real_core=True)
bx.market_mode = "double"
bx.query_fail = True
with_fake_time(clock, lambda: LS.tick(ctx, api))
ls = ctx.st["ls"]
stops = bx.own_stops("RLUSDT")
chk("RB11 部位 40(翻倍)→ 記 40、保險單一張數量 40", ((ls["pos"].get("RLUSDT") or {}).get("qty"), len(stops),
                                                 stops[0]["quantity"] if stops else None), (40.0, 1, "40"))

clock, mk, bx, ctx, api = real_setup(real_core=True)
snap = {}
_orig_save = api.save_state


def crash_after_marker(c):
    ev = c.st["ls"]["events"].get("RLUSDT") or {}
    if ev.get("status") == "entering" and not snap:
        snap["st"] = copy.deepcopy(c.st)
    _orig_save(c)
api.save_state = crash_after_marker
with_fake_time(clock, lambda: LS.tick(ctx, api))
ctx.st = snap["st"]
ls = ctx.st["ls"]
chk("RB12 重啟前 state 是「進場中」", ls["events"]["RLUSDT"]["status"], "entering")
clock.t += 60_000
with_fake_time(clock, lambda: LS.tick(ctx, api))
chk("RB13 重啟後接管(不是 position_exists 放著不管)", (ls["events"]["RLUSDT"]["status"], (ls["pos"].get("RLUSDT") or {}).get("qty")),
    ("open", 20.0))

import math as _m

clock, mk, bx, ctx, api = real_setup(real_core=True)
bx.stop_fail = 1
with_fake_time(clock, lambda: LS.tick(ctx, api))
clock.t += 150_000
bx.algos_fail = 1
with_fake_time(clock, lambda: LS.tick(ctx, api))
ls = ctx.st["ls"]
chk("Q1 第 2 次進場成功、佇列裡有一筆不知單號的清理", (ls["events"]["RLUSDT"]["status"], [i.get("ids") for i in ls["algo_cleanup"]]),
    ("open", [None]))
clock.t += 60_000
with_fake_time(clock, lambda: LS.tick(ctx, api))
chk("Q2 下一輪清理:這一檔有部位 → 不整檔撤,新部位的保險單還在(數量剛好)",
    (len(bx.own_stops("RLUSDT")), sum(float(a["quantity"]) for a in bx.own_stops("RLUSDT")), ls["algo_cleanup"]), (1, 20.0, []))

clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
ls = ctx.st["ls"]
aid = bx.own_stops("RLUSDT")[0]["algoId"]
mk.set_bar("RLUSDT", T0 + 26 * H, 1.3)
bx.cancel_fail = 1
clock.t = T0 + 26 * H + 20_000
LS.tick(ctx, api)
chk("Q3 撤保險單失敗 → 佇列帶單號", [i.get("ids") for i in ls["algo_cleanup"]], [[aid]])
clock.t += 60_000
LS.tick(ctx, api)
chk("Q4 下一輪照單號撤掉、佇列清空", (len(bx.own_stops("RLUSDT")), ls["algo_cleanup"]), (0, []))

clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
ls = ctx.st["ls"]
old_aid = bx.own_stops("RLUSDT")[0]["algoId"]
bx.pos[("RLUSDT", "SHORT")] = [-30.0, 1.001]
mk.set_bar("RLUSDT", T0 + 26 * H, 1.05)
bx.cancel_fail = 1
clock.t = T0 + 26 * H + 20_000
LS.tick(ctx, api)
clock.t += 60_000
LS.tick(ctx, api)
stops = bx.own_stops("RLUSDT")
chk("Q5 數量不符 → 記 30、新保險單 30、舊單撤不掉 → 佇列帶單號", (ls["pos"]["RLUSDT"]["qty"], [a["quantity"] for a in stops if a["algoId"] != old_aid],
                                                             [i.get("ids") for i in ls["algo_cleanup"]]), (30.0, ["30"], [[old_aid]]))
clock.t += 60_000
LS.tick(ctx, api)
chk("Q6 下一輪舊單撤掉 → 只剩一張 30", [a["quantity"] for a in bx.own_stops("RLUSDT")], ["30"])

clock, mk, bx, ctx, api = real_setup(real_core=True)
bx.market_mode = "timeout_after_fill"
bx.query_fail = True
bx.algos_fail = 1
with_fake_time(clock, lambda: LS.tick(ctx, api))
ls = ctx.st["ls"]
chk("Q7 接管時補保險單失敗 → needs_backstop 留著", (ls["events"]["RLUSDT"]["status"], ls["pos"]["RLUSDT"].get("needs_backstop")),
    ("open", True))
mk.marks = {"RLUSDT": 1.6}
clock.t += 60_000
with_fake_time(clock, lambda: LS.tick(ctx, api))
chk("Q8 價格已過保險價 → 不再掛單、立刻平倉(backstop)", (("RLUSDT" in ls["pos"]), ls["closed"][-1]["reason"] if ls["closed"] else None),
    (False, "backstop"))
clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
ls = ctx.st["ls"]
ls["pos"]["RLUSDT"]["needs_backstop"] = True
ls["pos"]["RLUSDT"]["needs_backstop_since"] = clock.t
bx.trigger_backstop("RLUSDT")
bx.pos[("RLUSDT", "SHORT")] = [-20.0, 1.001]
bx.stop_err = 'HTTP 400 POST /fapi/v1/algoOrder -> {"code":-2021,"msg":"Order would immediately trigger."}'
clock.t += 60_000
LS.tick(ctx, api)
chk("Q9 補保險單回 -2021 → 立刻平倉(backstop)", (("RLUSDT" in ls["pos"]), ls["closed"][-1]["reason"] if ls["closed"] else None),
    (False, "backstop"))
clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
ls = ctx.st["ls"]
ls["pos"]["RLUSDT"]["needs_backstop"] = True
ls["pos"]["RLUSDT"]["needs_backstop_since"] = clock.t
bx.trigger_backstop("RLUSDT")
bx.pos[("RLUSDT", "SHORT")] = [-20.0, 1.001]
bx.stop_err = 'HTTP 400 POST /fapi/v1/algoOrder -> {"code":-4061,"msg":"boom"}'
for k in range(7):
    clock.t += 60_000
    LS.tick(ctx, api)
chk("Q10 保險單一直補不上(非 -2021)超過 5 分鐘 → 推播一次", sum(1 for m in api.pushes if "保險停損補不上" in m), 1)

rb = types.SimpleNamespace(algo_syms=[], _req=lambda m, p, q: [{"symbol": "ENTUSDT", "positionSide": "SHORT", "positionAmt": "-20"}],
                           open_algos=lambda sym, strict=False: [])
st_e = {"pos": {}, "ls": {"ver": "G4-v1", "pos": {}, "events": {"ENTUSDT": {"status": "entering", "entering": {"qty": 20.0, "ps": "SHORT", "ref": 1.0}}}}}
rec = lt._startup_reconcile(rb, st_e, [], dict(G.DEFAULTS, startup_reconcile=True, listing_short=True), "real", lambda e: None, "")
chk("Q11 對帳:進場中的空單不算未追蹤", rec["untracked_positions"], [])

clock, mk, bx, ctx, api = real_setup()
ev = None
LS.tick(ctx, api)
ls = ctx.st["ls"]
ev = ls["events"]["RLUSDT"]
del ls["pos"]["RLUSDT"]
ev.update(status="watch", attempts=1)
for aid in list(bx.algos):
    del bx.algos[aid]
LS.tick(ctx, api)
chk("Q12 重試時發現已有部位 → 接管並補保險單", (ev["status"], (ls["pos"].get("RLUSDT") or {}).get("qty"), len(bx.own_stops("RLUSDT"))),
    ("open", 20.0, 1))

clock, mk, ctx, api = paper_setup("EMPTYUSDT")
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
saved = dict(mk.bars["EMPTYUSDT"])
mk.bars["EMPTYUSDT"] = {t: v for t, v in saved.items() if t < T0 + 25 * H}
clock.t = T0 + 27 * H + 30_000
LS.tick(ctx, api)
chk("Q13 一次空回應(仍在交易)→ 不出場", "EMPTYUSDT" in ctx.st["ls"]["pos"], True)
mk.bars["EMPTYUSDT"] = saved
clock, mk, ctx, api = paper_setup("RENUSDT")
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
mk.fail["klines"] = 99
mk.meta["RENUSDT"]["status"] = "SETTLING"
reset_cache()
clock.t = T0 + 27 * H + 30_000
LS.tick(ctx, api)
chk("Q14 K 線一直讀不到 + 狀態 SETTLING → delisted", ctx.st["ls"]["closed"][-1]["reason"] if ctx.st["ls"]["closed"] else None, "delisted")

clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
mk.set_bar("RLUSDT", T0 + 26 * H, 1.3)
bx.close_clock_bump = 6 * 60 * 1000
t_tick = T0 + 26 * H + 20_000
clock.t = t_tick
LS.tick(ctx, api)
chk("Q15 exit_ms = 結算當下(不是這一輪開始時)", ctx.st["ls"]["closed"][-1]["exit_ms"], t_tick + 6 * 60 * 1000)

clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
ls = ctx.st["ls"]
mk.set_bar("RLUSDT", T0 + 26 * H, 1.3)
clock.t = T0 + 26 * H + 20_000
LS.tick(ctx, api)
rec = ls["closed"][-1]
bx.income_fail = 10 ** 6
clock.t = rec["exit_ms"] + 23 * H
LS.tick(ctx, api)
chk("Q16 錯誤 23 小時 → 還沒結帳", rec["final"], False)
clock.t = rec["exit_ms"] + 24 * H + 1000
LS.tick(ctx, api)
chk("Q17 錯誤滿 24 小時 → 估計值結帳(K1 看得到)", (rec["final"], rec["final_src"], ls["n_closed"]), (True, "estimate", 1))
bx.income_fail = 0
for d in (2, 3, 5):
    clock.t = rec["exit_ms"] + d * 24 * H
    LS.tick(ctx, api)
chk("Q17b 24 小時 ~ 7 天之間持續補查(late_check 還在)", (rec.get("late_check"), LS.needs_tick(ctx.st)), (True, True))
clock.t = rec["exit_ms"] + 7 * 24 * H + 1000
LS.tick(ctx, api)
chk("Q18 7 天後不再補查、模組沒事可做", (rec.get("late_check"), LS.needs_tick(ctx.st)), (False, False))
clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
ls = ctx.st["ls"]
mk.set_bar("RLUSDT", T0 + 26 * H, 1.3)
clock.t = T0 + 26 * H + 20_000
LS.tick(ctx, api)
rec = ls["closed"][-1]
clock.t = rec["exit_ms"] + 30 * 60 * 1000
LS.tick(ctx, api)
chk("Q19 查得到但沒入帳 30 分鐘 → 還沒結帳(估計要等 24 小時)", rec["final"], False)

clock, mk, bx, ctx, api = real_setup({"bot_daily_loss_limit_pct": 6.0})
LS.tick(ctx, api)
ls = ctx.st["ls"]
mk.set_bar("RLUSDT", T0 + 26 * H, 1.3)
clock.t = T0 + 26 * H + 20_000
LS.tick(ctx, api)
rec = ls["closed"][-1]
ctx.st["bot_day"] = {"key": "2099-01-01", "realized": 0.0, "unreal_open": 0.0}
bx.income["RLUSDT"] = [{"time": rec["exit_ms"], "incomeType": "REALIZED_PNL", "income": "-50", "asset": "USDT"}]
clock.t += 90_000
LS.tick(ctx, api)
chk("Q20 跨日定案:新的一天不吃前一天的差額", (rec["final"], ctx.st["bot_day"]["realized"]), (True, 0.0))

clock, mk, ctx, api = paper_setup("PFUSDT")
mk.funding["PFUSDT"] = [(T0 + 27 * H, -0.01, 1.0)]
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
p = dict(ctx.st["ls"]["pos"]["PFUSDT"])
mk.set_bar("PFUSDT", T0 + 28 * H, 1.3)
run_ticks(ctx, api, clock, T0 + 26 * H + 30_000, T0 + 28 * H + 30_000, step_ms=H)
c = ctx.st["ls"]["closed"][-1]
xp = 1.3 * (1 + 0.0002)
pnl_exp = (p["entry"] - xp) * p["qty"] + (-0.01 * p["qty"] * 1.0) - (p["fees"] + p["qty"] * xp * 0.0005)
chk("Q21 paper 損益 = 價差 + 資金費 − 手續費(獨立算)", (c["reason"], round(c["pnl_usdt"], 6)), ("stop", round(pnl_exp, 6)))

clock, mk, ctx, api = paper_setup("GAP2USDT")
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
mk.funding["GAP2USDT"] = [(T0 + 27 * H, -0.01, 1.0), (T0 + 29 * H, -0.01, 1.0), (T0 + 33 * H, -0.01, 1.0)]
mk.set_bar("GAP2USDT", T0 + 31 * H, 1.2, 1.6, 1.1, 1.3)
clock.t = T0 + 34 * H + 30_000
LS.tick(ctx, api)
c = ctx.st["ls"]["closed"][-1]
chk("Q22 停擺後補判保險停損:資金費只記到那一根之前(兩次)", (c["reason"], round(c["fund_usdt"], 6)), ("backstop", round(-0.02 * 500, 6)))

clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
mk.funding["RLUSDT"] = [(T0 + 26 * H, -0.002, 1.0), (T0 + 27 * H, -0.002, 1.0)]
mk.fail["fundingInfo"] = 99
reset_cache()
mk.set_bar("RLUSDT", T0 + 28 * H, 1.0)
run_ticks(ctx, api, clock, T0 + 26 * H + 20_000, T0 + 28 * H + 20_000, step_ms=H)
chk("Q23 real:fundingInfo 失敗 → 結算相隔 1 小時 → fund1h", ctx.st["ls"]["closed"][-1]["reason"] if ctx.st["ls"]["closed"] else None, "fund1h")

clock, mk, bx, ctx, api = real_setup(real_core=True)
bx.zero_reads = 6
with_fake_time(clock, lambda: LS.tick(ctx, api))
clock.t += 60_000
with_fake_time(clock, lambda: LS.tick(ctx, api))
ctx.entries_paused = True
clock.t += 90_000
with_fake_time(clock, lambda: LS.tick(ctx, api))
ls = ctx.st["ls"]
chk("Q24 延遲成交 + 重試被暫停 → 先問交易所、接管並補保險單(不是 skipped)",
    (ls["events"]["RLUSDT"]["status"], (ls["pos"].get("RLUSDT") or {}).get("qty"), len(bx.own_stops("RLUSDT"))), ("open", 20.0, 1))

clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
ls = ctx.st["ls"]
p = ls["pos"]["RLUSDT"]


def lose_stop():
    p["needs_backstop"] = True
    p["needs_backstop_since"] = clock.t
    bx.trigger_backstop("RLUSDT")
    bx.pos[("RLUSDT", "SHORT")] = [-20.0, 1.001]
lose_stop()
bx.stop_err = 'HTTP 400 POST /fapi/v1/algoOrder -> {"code":-4061,"msg":"boom"}'
for k in range(7):
    clock.t += 60_000
    LS.tick(ctx, api)
bx.stop_err = None
clock.t += 60_000
LS.tick(ctx, api)
chk("Q25 補上之後推播標記清掉", (p.get("needs_backstop_pushed"), len(bx.own_stops("RLUSDT"))), (None, 1))
lose_stop()
bx.stop_err = 'HTTP 400 POST /fapi/v1/algoOrder -> {"code":-4061,"msg":"boom"}'
for k in range(7):
    clock.t += 60_000
    LS.tick(ctx, api)
chk("Q26 第二次補不上 → 再推一次", sum(1 for m in api.pushes if "保險停損補不上" in m), 2)

clock, mk, ctx, api = paper_setup("STALEUSDT")
clock.t = T0 + 25 * H + 30_000
LS.tick(ctx, api)
mk.bars["STALEUSDT"] = {t: v for t, v in mk.bars["STALEUSDT"].items() if t <= T0 + 27 * H}
run_ticks(ctx, api, clock, T0 + 26 * H + 30_000, T0 + 29 * H + 30_000, step_ms=H)
chk("Q27a K 線停 2 小時 → 還在等", "STALEUSDT" in ctx.st["ls"]["pos"], True)
clock.t = T0 + 30 * H + 30_000
LS.tick(ctx, api)
chk("Q27b K 線停滿 3 小時(狀態仍 TRADING)→ delisted", ctx.st["ls"]["closed"][-1]["reason"] if ctx.st["ls"]["closed"] else None, "delisted")

clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
ls = ctx.st["ls"]
bx.place_stop("RLUSDT", "BUY", "1.5", "SHORT", "20", client_id="pt-leftover-0001-sl")
ls["algo_cleanup"] = [{"symbol": "RLUSDT", "ps": "SHORT", "ids": None, "tries": 0}]
clock.t += 60_000
LS.tick(ctx, api)
chk("Q28 交接後 → 只剩一張、數量剛好 20", [a["quantity"] for a in bx.own_stops("RLUSDT")], ["20"])

src = open(os.path.join(HERE, "listing_short.py"), encoding="utf-8").read()
used = set(re.findall(r"\bapi\.([A-Za-z_]\w*)", src))
have = set(vars(lt._ls_api()))
chk("L1 _ls_api 提供模組用到的每個依賴", sorted(used - have), [])


class RecBx:
    def __init__(self):
        self.algo_syms = []

    def _req(self, method, path, params):
        return [{"symbol": "RLUSDT", "positionSide": "SHORT", "positionAmt": "-20", "entryPrice": "1.0"}]

    def open_algos(self, sym, strict=False):
        self.algo_syms.append(sym)
        return [{"algoId": 9, "positionSide": "SHORT"}] if sym == "RLUSDT" else []


st1 = {"pos": {}, "ls": {"ver": "G4-v1", "pos": {"RLUSDT": {"qty": 20.0, "ps": "SHORT", "notional": 20.0, "entry": 1.0}}}}
for flag_on in (True, False):
    rb = RecBx()
    g = dict(G.DEFAULTS, startup_reconcile=True, listing_short=flag_on)
    rec = lt._startup_reconcile(rb, st1, [{"symbol": "SOXLUSDT", "id": "X"}], g, "real", lambda e: None, "")
    chk(f"L2 對帳(旗標 {'開' if flag_on else '關'},有部位):部位與保險單都不算未追蹤 / 孤兒",
        (rec["untracked_positions"], rec["orphan_algos"], sorted(rb.algo_syms)), ([], [], ["RLUSDT", "SOXLUSDT"]))
rb = RecBx()
rec = lt._startup_reconcile(rb, {"pos": {}}, [{"symbol": "SOXLUSDT", "id": "X"}], dict(G.DEFAULTS, startup_reconcile=True),
                            "real", lambda e: None, "")
chk("L3 從沒開過:對帳只查 lane 的 symbol(行為同前)", (len(rec["untracked_positions"]), rb.algo_syms), (1, ["SOXLUSDT"]))

with tempfile.TemporaryDirectory() as tmp:
    base = dict(st={"pos": {}, "equity": 1.0, "stats": {}}, mode="paper", acct_tag="", day_pnl=None, ks_tripped=False,
                guards={}, bot_day_pnl=None, bot_day_limit=None, bot_ks_tripped=False, reserved_symbols=set(),
                reserved_sides={}, fp={}, hb_path=os.path.join(tmp, "hb.json"))
    c1 = types.SimpleNamespace(**base)
    lt._write_heartbeat(c1, {})
    hb_off = json.load(open(c1.hb_path, encoding="utf-8"))
    c2 = types.SimpleNamespace(**base, ls_diag={"open": [], "watch": ["X"]})
    lt._write_heartbeat(c2, {})
    hb_on = json.load(open(c2.hb_path, encoding="utf-8"))
chk("L4 heartbeat:沒有 ls_diag 就沒有這個鍵;有就帶上", ("listing_short" in hb_off, hb_on.get("listing_short")),
    (False, {"open": [], "watch": ["X"]}))

lev = []
ctx_l = types.SimpleNamespace(entries_paused=False, st={"pos": {}, "ls": {"ver": "G4-v1", "pos": {
    "XYZUSDT": {"qty": 5.0, "ps": "SHORT", "notional": 5.0, "entry": 1.0}}}}, guards={}, emit=lambda e: lev.append(e),
    webhook="", bx=None, mode="paper", hedge=True, reserved_sides={})
lt._try_entry(ctx_l, "LANE_X", {"symbol": "XYZUSDT", "id": "LANE_X"}, -1, 0.01, 123, 1.0, (1.0, 1.0, 0.0001, 5.0))
chk("L5 lane 想在同一檔做空 → same_symbol_held", [e.get("reason") for e in lev], ["same_symbol_held"])


class KsBx:
    def __init__(self):
        self.marks = {"KSUSDT": 1.0}

    def mark_prices(self):
        return dict(self.marks)

    def account_equity(self):
        return 400.0


kb = KsBx()
ctx_k = types.SimpleNamespace(st={"pos": {}, "ls": {"ver": "G4-v1", "pos": {"KSUSDT": {"qty": 100.0, "ps": "SHORT", "notional": 100.0,
                                                                                    "entry": 1.0}}}},
                              guards=dict(G.DEFAULTS, bot_daily_loss_limit_usdt=10.0), emit=lambda e: None, webhook="", bx=kb,
                              mode="real", bot_ks_pushed_day=None)
lt._bump_tick_seq()
lt._check_bot_kill_switch(ctx_k)
kb.marks = {"KSUSDT": 1.2}
lt._bump_tick_seq()
lt._check_bot_kill_switch(ctx_k)
chk("L6 bot 日虧損斷路器:新上市做空虧 20 > 門檻 10 → 跳閘", (ctx_k.bot_ks_tripped, round(ctx_k.bot_day_pnl, 6)), (True, -20.0))

reset_cache()
clock = Clock(T0 + 10 * 60 * 1000)
mk = Market(clock)
standard_listing(mk, "TKUSDT")
_orig = (lt._public_get, lt._srv_now_ms)
lt._public_get = mk.public_get
lt._srv_now_ms = lambda bx_: clock.t
try:
    with tempfile.TemporaryDirectory() as tmp:
        tctx = types.SimpleNamespace(
            mode="paper", webhook="", specs=[], lanes={}, guards=dict(G.DEFAULTS, listing_short_paper=True), weekend_lane_ids=set(),
            filt={}, bx=None, emit=lambda e: None, klines_for=None, wsk=None, ustream=None, hedge=True, lev_map={}, fp={},
            st={"pos": {}, "equity": 10000.0, "start_equity": 10000.0, "realized_equity": 10000.0},
            state_path=os.path.join(tmp, "st.json"), log_path=os.path.join(tmp, "log.jsonl"), hb_path=os.path.join(tmp, "hb.json"),
            ks_pushed_day=None, day_pnl=None, ks_tripped=False, reserved_symbols=set(), reserved_sides={},
            bot_ks_pushed_day=None, bot_ks_tripped=False, bot_day_pnl=None, bot_day_limit=None,
            cmd_path=os.path.join(tmp, "nocmd.json"), entries_paused=False, acct_tag="", risk_scale=1.0, err_throttle=None,
            slip_map={}, ks_base_adj_key=None, ks_trip_checked=False)
        lt._tick(tctx)
        hb = json.load(open(tctx.hb_path, encoding="utf-8"))
        saved = json.load(open(tctx.state_path, encoding="utf-8"))
        chk("L7 _tick(旗標開):模組有跑、heartbeat 帶摘要、state 存了 ls",
            (sorted(saved["ls"]["events"]), (hb.get("listing_short") or {}).get("watch")), (["TKUSDT"], ["TKUSDT"]))
        tctx.guards["listing_short_paper"] = False
        lt._tick(tctx)
        hb = json.load(open(tctx.hb_path, encoding="utf-8"))
        chk("L8 _tick(旗標關、沒部位):不再呼叫、heartbeat 不帶舊摘要", "listing_short" in hb, False)
finally:
    lt._public_get, lt._srv_now_ms = _orig

_orig_stop = LS.STOP_PCT
LS.STOP_PCT = 0.26
neg1 = LS.exit_reason(due + 5 * H, due, 1.25, 1.0, None) != "stop"
LS.STOP_PCT = _orig_stop
_orig_fc = LS._flat_confirmed
LS._flat_confirmed = lambda p, now: True
clock, mk, bx, ctx, api = real_setup()
LS.tick(ctx, api)
bx.zero_reads = 1
clock.t = T0 + 26 * H + 20_000
mk.set_bar("RLUSDT", T0 + 26 * H, 1.05)
LS.tick(ctx, api)
neg2 = "RLUSDT" not in ctx.st["ls"]["pos"]
LS._flat_confirmed = _orig_fc
negs = [("neg1 改停損水準會被抓到", neg1), ("neg2 拿掉零讀數確認會被抓到", neg2)]

npass = sum(1 for *_x, ok in CASES if ok)
print(f"listing_short 測試({len(CASES)} 項 + 負控 {len(negs)})")
for label, got, exp, ok in CASES:
    if not ok:
        print(f"  [FAIL] {label}: got={got!r} exp={exp!r}")
for label, ok in negs:
    if not ok:
        print(f"  [FAIL] {label}")
allok = npass == len(CASES) and all(ok for _, ok in negs)
print(f"listing_short selftest: {npass + sum(1 for _, ok in negs if ok)}/{len(CASES) + len(negs)} 通過")
print("  結論:", "OK [OK]" if allok else "FAILED [X]")
sys.exit(0 if allok else 1)
