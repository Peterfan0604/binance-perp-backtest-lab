# -*- coding: utf-8 -*-
import contextlib, io, json, math, os, random, socket, sys, types
from datetime import date, datetime, timedelta, timezone
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _nonet(*a, **k):
    raise AssertionError("測試不可以連網")


socket.socket.connect = _nonet
socket.create_connection = _nonet
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_MARK = "# ============================== 日曆與數字"
_src = open(os.path.join(HERE, "test_soxl_b1.py"), encoding="utf-8").read()
assert _MARK in _src, "test_soxl_b1.py 的假交易所段落找不到"
T = types.ModuleType("b1_world")
T.__file__ = os.path.join(HERE, "test_soxl_b1.py")
exec(compile(_src.split(_MARK)[0], "test_soxl_b1.py(假交易所)", "exec"), T.__dict__)
lt, G, B = T.lt, T.G, T.B
import numpy as np
import pandas as pd
import soxl_avg as A

CASES = []
ONLY = [k for k in os.environ.get("AVG_ONLY", "").split("|") if k]


def chk(label, got, exp):
    CASES.append((label, got == exp, f"got={got!r} exp={exp!r}"))


def near(label, got, exp, tol=1e-9):
    ok = len(got) == len(exp) and all(abs(a - b) <= tol for a, b in zip(got, exp)) if isinstance(exp, (list, tuple)) else abs(got - exp) <= tol
    CASES.append((label, bool(ok), f"got={got!r} exp={exp!r}"))


def section(name):
    return not ONLY or any(k in name for k in ONLY)


S, MIN = A.SYM, 60_000
DAY = date(2026, 12, 16)
SES = B.session(DAY)
OPEN, CLOSE = SES["open_ms"], SES["close_ms"]
TT = CLOSE - 60_000
GUARDS = {**G.DEFAULTS, "idempotent_orders": True, "cancel_own_orders_only": True, "pretrade_risk": True,
          "kill_switch_flatten": True, "soxl_avg": True}
E503 = "HTTP 503 POST x -> busy"
EHARD = 'HTTP 400 POST x -> {"code":-2019,"msg":"Margin is insufficient."}'
ERESET = "ConnectionResetError(10054)"
E4164 = 'HTTP 400 POST /fapi/v1/order -> {"code":-4164,"msg":"Order\'s notional must be no smaller than 5 (unless you choose reduce only)."}'


def weekdays_before(day, n):
    out, d = [], day
    while len(out) < n:
        d -= timedelta(days=1)
        if (B.session(d) if d.year in G.US_HOLIDAY_YEARS else d.weekday() < 5):
            out.append(d)
    return out[::-1]


def make_history(end_day, n=1300, seed=7, soxx_last=150.0, soxl_last=30.0):
    rng = np.random.RandomState(seed)
    r = rng.standard_normal(n) * 0.02 + 0.0004
    for k in range(1, n):
        r[k] -= 0.12 * r[k - 1]
    c = np.exp(np.cumsum(r))
    c *= soxx_last / c[-1]
    hi, lo = c * (1 + np.abs(rng.standard_normal(n)) * 0.008), c * (1 - np.abs(rng.standard_normal(n)) * 0.008)
    v = np.empty(n)
    v[0] = 18.0
    for k in range(1, n):
        v[k] = min(60.0, max(10.0, v[k - 1] + 0.1 * (19.0 - v[k - 1]) - 60 * r[k] + rng.standard_normal() * 0.8))
    l = np.exp(np.cumsum(3 * r))
    l *= soxl_last / l[-1]
    return [(d.isoformat(), float(hi[k]), float(lo[k]), float(c[k]), float(v[k]), float(l[k])) for k, d in enumerate(weekdays_before(end_day, n))]


HIST = make_history(DAY)
TARGET = [0.0]
REAL_ADVICE = A.advice


def fake_advice(x, vix):
    return dict(day=x.index[-1], c=float(x.close.iloc[-1]), vix=float(vix.reindex(x.index).ffill().iloc[-1]), a=0.0, b=0.0, sd=0.05, ac=0.0,
                stop=False, target=float(TARGET[0]), prev=0.0)


def _no_yahoo(*a, **k):
    raise AssertionError("測試不可以連 Yahoo")


A.yahoo_get = _no_yahoo


class Crash(BaseException):
    pass


class World(T.World):

    def __init__(self, now=TT - 20 * MIN, px=30.0, equity=1000.0, hist=HIST):
        super().__init__(now=now, px=px, equity=equity)
        self.done = list(hist)
        self.sess = {}
        self.min_notional, self.min_on_close, self.px_age = 5.0, False, 0
        self.yf_edit, self.today_row, self.skew, self.vix_today, self.yf_n, self.tids = None, True, 0.0, None, 0, False
        self.n_hooks, self.crash_at, self.margin, self.margin_locked, self.algo_lag, self.empty_pos = 0, None, "cross", False, 0, False
        self.ord_lag, self.pos_lag, self.pos_edit, self.ord_edit, self.algo_edit, self.log = 0, 0, None, None, None, []
        self.ban_until, self.blocked = 0, []
        self._track()

    def _maybe_fail(self, name):
        self.n_hooks += 1
        if self.n_hooks == self.crash_at:
            raise Crash(name)
        if self.now < self.ban_until and name not in ("yahoo", "save", "bot_day", "klines") and not name.endswith("_after"):
            self.blocked.append((self.now, name))
            raise RuntimeError(f"rate-gate cooldown active ({(self.ban_until - self.now) / 1000:.0f}s left) -> x not sent")
        super()._maybe_fail(name)

    def teapot(self, key, cool_ms, until):
        self.gate = types.SimpleNamespace(precheck=lambda: (self.now >= self.ban_until, max(0, self.ban_until - self.now) / 1000))
        self.fail[key] = lambda: (setattr(self, "ban_until", self.now + cool_ms), "HTTP 418 GET x -> banned")[1] if self.now < until else None

    def _track(self):
        d = A.ny_date(self.now)
        ses = B.session(d)
        if ses and ses["open_ms"] <= self.now:
            g = self.sess.setdefault(ses["date"], [self.px, self.px, self.px])
            if self.now < ses["close_ms"]:
                g[0], g[1], g[2] = max(g[0], self.px), min(g[1], self.px), self.px

    def move(self, px, ms=1000):
        super().move(px, ms)
        self._track()

    def soxx(self, px):
        return self.done[-1][3] * (1 + (px / self.done[-1][5] - 1) / 3)

    def close_day(self, vix=None):
        iso = A.ny_date(self.now).isoformat()
        hi, lo, last = self.sess[iso]
        self.done.append((iso, self.soxx(hi), self.soxx(lo), self.soxx(last), vix if vix is not None else self.done[-1][4], last))

    def yahoo(self, ticker, p1, p2):
        self.calls.append(("yahoo", ticker))
        self.yf_n += 1
        self._maybe_fail("yahoo")
        today = A.ny_date(self.now).isoformat()
        col = {"SOXX": (1, 2, 3), "%5EVIX": (4, 4, 4), "SOXL": (5, 5, 5)}[ticker]
        rows = [(r[0], r[col[0]], r[col[1]], r[col[2]]) for r in self.done if r[0] < today]
        if today in self.sess and self.today_row:
            hi, lo, last = self.sess[today]
            if ticker == "SOXX":
                rows.append((today, self.soxx(hi) * (1 + self.skew), self.soxx(lo) * (1 + self.skew), self.soxx(last) * (1 + self.skew)))
            elif ticker == "SOXL":
                rows.append((today, hi, lo, last))
            elif self.vix_today is not None:
                rows.append((today, self.vix_today, self.vix_today, self.vix_today))
        if self.yf_edit:
            rows = self.yf_edit(ticker, rows)
        ts = [self.now // 1000 if r[0] == today else int(datetime.fromisoformat(r[0]).replace(tzinfo=timezone.utc).timestamp()) + 52200 for r in rows]
        q = {k: [r[j] for r in rows] for k, j in (("open", 3), ("high", 1), ("low", 2), ("close", 3))}
        return {"chart": {"result": [{"meta": {"symbol": ticker}, "timestamp": ts, "indicators": {"quote": [{**q, "volume": [1] * len(rows)}]}}],
                          "error": None}}

    def public_get(self, url, p):
        if url.endswith("/ticker/price"):
            self._maybe_fail("ticker")
            return {"symbol": S, "price": str(self.px), "time": self.now - self.px_age}
        return super().public_get(url, p)

    def _trade(self, side, ps, q, oid=None):
        n = len(self.trades)
        done = super()._trade(side, ps, q, oid)
        if self.tids and len(self.trades) > n:
            self.trades[-1]["id"] = len(self.trades)
        return done

    def _req(self, method, path, params, **k):
        if path == "/fapi/v1/marginType":
            self.calls.append(("margin", params["marginType"]))
            if self.margin_locked:
                raise RuntimeError('HTTP 400 POST /fapi/v1/marginType -> {"code":-4048,"msg":"Margin type cannot be changed if there exists position."}')
            self.margin = "cross"
            return {"code": 200}
        if path == "/fapi/v1/userTrades" and params["endTime"] - params["startTime"] > 7 * 86_400_000:
            raise RuntimeError('HTTP 400 GET /fapi/v1/userTrades -> {"code":-4165,"msg":"Invalid time interval: can not exceed 7 days."}')
        own = {"/fapi/v1/algoOrder": self.algo_lag, "/fapi/v1/order": self.ord_lag, "/fapi/v2/positionRisk": self.pos_lag}.get(path) if method == "GET" else 0
        own = own() if callable(own) else own
        if own:
            keep, self.lag = self.lag, (lambda: own)
            try:
                r = super()._req(method, path, params, **k)
            finally:
                self.lag = keep
        else:
            r = super()._req(method, path, params, **k)
        if path == "/fapi/v2/positionRisk":
            if self.empty_pos:
                return []
            for row in r:
                row["marginType"] = self.margin
            if self.pos_edit:
                r = self.pos_edit(r)
        if path == "/fapi/v1/order" and method == "GET" and self.ord_edit:
            r = self.ord_edit(r)
        if path == "/fapi/v1/algoOrder" and method == "GET" and self.algo_edit:
            r = self.algo_edit(r)
        return r

    def place_market(self, sym, side, qty, ps=None, client_id=None):
        self.calls.append(("place_market", side, qty, ps))
        self.log.append((self.now, "place_market"))
        self._maybe_fail("open")
        if client_id in self.by_cid:
            raise RuntimeError('HTTP 400 POST /fapi/v1/order -> {"code":-4015,"msg":"Client order id is duplicated."}')
        if float(qty) * self.px < self.min_notional - 1e-9:
            raise RuntimeError(E4164)
        self.accepted[client_id] = self.accepted.get(client_id, 0) + 1
        oid = self._id()
        self._order(oid, client_id, side, ps, float(qty), self.child.pop(0) if self.child else 1.0)
        self._maybe_fail("open_after")
        return {"orderId": oid}

    def place_stop(self, sym, side, trig, ps=None, qty=None, client_id=None):
        self.log.append((self.now, "place_stop"))
        return super().place_stop(sym, side, trig, ps, qty, client_id)

    def close_market(self, sym, side, qty, ps=None, client_id=None):
        self.log.append((self.now, "close_market"))
        if self.min_on_close and float(qty) * self.px < self.min_notional - 1e-9:
            self.calls.append(("close_market", side, qty, ps))
            raise RuntimeError(E4164)
        return super().close_market(sym, side, qty, ps, client_id)


class Bot:
    def __init__(self, w, guards=None, b1=False, **ctx_kw):
        self.w, self.pushes, self.events, self.stats, self.b1 = w, [], [], [], b1
        self.ctx = types.SimpleNamespace(mode="real", st={"pos": {}}, guards={**GUARDS, **(guards or {})}, bx=w, emit=self.events.append,
                                         webhook="", filt={S: (0.01, 0.01, 0.01, 5.0)}, hedge=True, entries_paused=False,
                                         ks_tripped=False, bot_ks_tripped=False, lanes={}, day_pnl=None, risk_scale=1.0, acct_tag="")
        for k, v in ctx_kw.items():
            setattr(self.ctx, k, v)
        self.disk = json.dumps(self.ctx.st)

    def _api(self, make):
        lt.time = T.FakeTime(self.w)
        api = make()
        api.public_get, api.discord_push = self.w.public_get, lambda wh, m: self.pushes.append(m)
        api.now_ms = api.srv_now_ms = lambda _c: self.w.now
        api.save_state, api.emit_throttled = self._save, (lambda c, e: c.emit(e) or False)
        api.mark_prices, api.sleep = (lambda c: {S: self.w.px, "BNBUSDT": 500.0}), (lambda s: None)
        base, add = api.stats_event, api.bot_day_add
        api.stats_event = lambda c, k, p=0.0, f=0.0: (self.stats.append(k), base(c, k, p, f))
        api.bot_day_add = lambda c, pnl, day_key=None: (self.w._maybe_fail("bot_day"), add(c, pnl, day_key))[1]
        return api

    def _save(self, c):
        self.w._maybe_fail("save")
        self.disk = json.dumps(c.st)

    def tick(self):
        c = self.ctx
        if self.b1 and lt._b1_active(c.guards, c.mode, c.st) and not lt._b1_yields(c):
            B.tick(c, self._api(lt._b1_api))
        if lt._avg_active(c.guards, c.mode, c.st):
            api = self._api(lt._avg_api)
            api.yahoo = self.w.yahoo
            A.tick(c, api)
        self.disk = json.dumps(c.st)
        c.st = json.loads(self.disk)

    def restart(self):
        self.ctx.st = json.loads(self.disk)
        A._YF.clear()

    @property
    def av(self):
        return self.ctx.st.get("avg") or {}

    def said(self, word):
        return sum(word in m for m in self.pushes)


def go(w, b, until, px=None, cap=60):
    while w.now < until:
        step = min(A.next_wake_s(b.ctx.st, b.ctx.guards, b.ctx.mode, w.now, cap), max(0.001, (until - w.now) / 1000.0))
        w.move(w.px if px is None else px, max(1, int(step * 1000)))
        b.tick()


def start(target=0.3, now=TT - 20 * MIN, guards=None, fake=True, **kw):
    bk = {k: kw.pop(k) for k in ("b1", "ctx") if k in kw}
    A._YF.clear()
    A.advice = fake_advice if fake else REAL_ADVICE
    TARGET[0] = target
    w = World(now=now, **kw)
    b = Bot(w, guards, b1=bk.get("b1", False), **bk.get("ctx", {}))
    return w, b


def trip(w, b, loss=0.12):
    b.ctx.guards["daily_loss_limit_pct"] = 10.0
    b.ctx.st["day_start_equity"] = w.equity / (1 - loss)
    b.ctx.ks_tripped = True


def decided(target=0.3, **kw):
    w, b = start(target, **kw)
    go(w, b, TT + 5000)
    return w, b


def next_day(w, b, target, px=None, days=1):
    for _ in range(days):
        d = A.ny_date(w.now)
        ses = B.session(d)
        if ses and w.now < ses["close_ms"] + 3 * MIN:
            go(w, b, ses["close_ms"] + 3 * MIN)
        if d.isoformat() in w.sess and w.done[-1][0] != d.isoformat():
            w.close_day()
        nxt = d + timedelta(days=1)
        while not B.session(nxt):
            nxt += timedelta(days=1)
        TARGET[0] = target
        go(w, b, B.session(nxt)["close_ms"] - 60_000 + 5000, px)
    return w, b


def _raises(fn, exc=Exception):
    try:
        fn()
    except exc as e:
        return type(e).__name__ + ":" + str(getattr(e, "why", ""))
    return None


def stops(w):
    return sorted((a["positionSide"], a["side"], a["trig"], a["quantity"]) for a in w.algos.values())


def held(w):
    return (w.pos["LONG"][0], w.pos["SHORT"][0])


def sent(w, name):
    return [c for c in w.calls if c[0] == name]


def clean(w):
    return held(w) == (0.0, 0.0) and not w.algos


if section("訊號"):
    X = pd.DataFrame({"high": [r[1] for r in HIST], "low": [r[2] for r in HIST], "close": [r[3] for r in HIST]}, index=pd.to_datetime([r[0] for r in HIST]))
    VIX = pd.Series([r[4] for r in HIST], index=X.index)
    chk("合成資料:固定種子,最後一天與長度不變", (len(HIST), HIST[-1][0], round(HIST[-1][3], 9), round(HIST[-1][5], 9)), (1300, "2026-12-15", 150.0, 30.0))
    for k, exp in ((1100, (-0.131944444444, 0.00462962963, 0.060582395856, -0.059818413724, -0.041678774243)),
                   (1299, (0.041666666667, 0.018518518519, 0.07042220082, -0.093698253436, 0.018302309128)),
                   (1300, (0.027777777778, 0.013888888889, 0.077650257509, -0.096821426638, 0.011554658684))):
        v = REAL_ADVICE(X.iloc[:k], VIX)
        near(f"訊號:第 {k} 天的 A / B / 波動 / 自相關 / 目標 = 寫死的期望值", [v[q] for q in ("a", "b", "sd", "ac", "target")], list(exp), 5e-12)
    v0, v1, v2 = REAL_ADVICE(X, VIX), REAL_ADVICE(X.iloc[150:], VIX), REAL_ADVICE(X.iloc[:1250], VIX)
    near("訊號:用更長的歷史算同一天,結果相同", [v1[q] for q in ("a", "b", "sd", "ac", "target")], [v0[q] for q in ("a", "b", "sd", "ac", "target")], 1e-12)
    f_all = A.indicators(X.high, X.low, X.close, VIX)
    a_all, b_all = A.averages(f_all)
    s_all = A.stopped(a_all, b_all, f_all.sd, A.autocorr(X.close))
    near("訊號:資料截到那一天 = 用更長資料算的那一天(最後一天是真的部位,不強制平倉)", [v2["a"], v2["b"], v2["target"], v0["prev"]],
         [a_all[1249], b_all[1249], s_all[1249], s_all[-2]], 1e-12)
    near("訊號:整段 1,300 天的總和(ΣA、Σ|A|、ΣB、Σ目標、Σ|目標|、Σ波動)= 寫死的期望值;有部位的天數",
         [a_all.sum(), np.abs(a_all).sum(), b_all.sum(), np.nan_to_num(s_all).sum(), np.abs(np.nan_to_num(s_all)).sum(), np.nan_to_num(f_all.sd.to_numpy()).sum(),
          int((a_all != 0).sum()), int((b_all != 0).sum())],
         [-21.756944444444, 127.090277777778, 68.259259259259, 18.951999727702, 63.578058649508, 74.476113807501, 988, 749], 5e-10)
    chk("訊號:歷史不足 3 年 → 拒絕(算不出停用條款)", _raises(lambda: REAL_ADVICE(X.iloc[-700:], VIX), ValueError), "ValueError:")
    chk("規則數:A 144 條、B 216 條", (len(A.FAMILY), len(A.PANIC)), (144, 216))
    rng = np.random.RandomState(11)
    r = rng.standard_normal(1300) * 0.012
    for k in range(1, 1300):
        r[k] += 0.4 * r[k - 1]
    c = pd.Series(100 * np.exp(np.cumsum(r)), index=X.index)
    xm = pd.DataFrame({"high": c * 1.01, "low": c * 0.99, "close": c})
    hit = [(k, v) for k, v in ((k, REAL_ADVICE(xm.iloc[:k], VIX + 15)) for k in range(1290, 1301)) if v["a"] != 0 and v["b"] != 0][:1]
    chk("停用條款:找得到 A、B 都有部位而且自相關 ≥ 0.10 的日子", (len(hit), hit and hit[0][1]["stop"], hit and hit[0][1]["ac"] >= 0.10), (1, True, True))
    near("停用條款:自相關 ≥ 0.10 的日子,目標部位只剩 B(A 不算)", hit[0][1]["target"], 1.23 * hit[0][1]["b"] * min(1.0, 0.02 / hit[0][1]["sd"]), 1e-12)

    def toy(rows):
        base = dict(c=100.0, vix=10.0, ibs=0.5, r1=-0.01, rsi2=40.0, sma5=200.0, sma50=95.0, sma200=90.0, z3=0.0, z5=0.0, run=0.0,
                    hh10=110.0, ll10=90.0, hh20=110.0, ll20=90.0, sd=0.05)
        return pd.DataFrame([{**base, **r} for r in rows])
    a, b = A.averages(toy([{}, {"rsi2": 1.0}]))
    near("部位狀態機:最後一天進場的規則算在最後一天的部位裡(RSI<5、<10 × 只看 SMA200 × 8 種出場 = 16 條)", [a[0], a[1], b[1]], [0.0, 16 / 144, 0.0], 1e-15)
    a, b = A.averages(toy([{"rsi2": 1.0, "vix": 26.0}] * 3))
    near("部位狀態機:持滿的那天訊號還在 → 同一天再進場,部位不中斷;VIX > 20、> 25 兩檔的 B 也進場", [a[0], a[2], b[0], b[2]], [16 / 144, 16 / 144, 32 / 216, 32 / 216], 1e-15)
    a, b = A.averages(toy([{"rsi2": 1.0}, {}, {}, {}]))
    near("部位狀態機:只抱 1 天的規則隔天出場、抱 3 天的第 3 天出場", list(a), [16 / 144, 14 / 144, 14 / 144, 12 / 144], 1e-15)
    a, b = A.averages(toy([{"rsi2": 1.0}, {"sma5": 50.0, "r1": 0.01, "rsi2": 60.0}]))
    near("部位狀態機:出場訊號(收盤 > SMA5、RSI > 50、當天上漲)與只抱 1 天的規則出場,其餘(RSI > 70、抱 3 / 5 / 10 天)還在", [a[1]], [(16 - 2 * 4) / 144], 1e-15)
    a, b = A.averages(toy([{"rsi2": 99.0, "sma200": 150.0, "sma50": 160.0, "sma5": 50.0, "r1": 0.01}]))
    near("部位狀態機:空方(RSI > 95、> 90,收盤 < SMA200)記成負的", [a[0], b[0]], [-16 / 144, 0.0], 1e-15)
    chk("要不要調整:差距 25% 以內不動;歸零、轉向一定動",
        [A.moves(0, 0), A.moves(0.1, 0), A.moves(0.1, -0.1), A.moves(0.10, 0.12), A.moves(0.10, 0.14), A.moves(0, 0.01), A.moves(-0.2, -0.16), A.moves(-0.2, -0.14)],
        [False, True, True, False, True, True, False, True])
    near("停損價:多單在下方、空單在上方;風險倍數 2 = 上限 20%", [A.stop_price(30, 0.3), A.stop_price(30, -0.3), A.stop_price(30, -0.05), A.stop_price(30, 0.3, 0.2)],
         [30 * (1 - 1 / 3), 30 * (1 + 1 / 3), 90.0, 10.0], 1e-12)
    chk("停損價:多單小到不可能賠到上限 / 空手 → 不用掛", [A.stop_price(30, 0.1), A.stop_price(30, 0.05), A.stop_price(30, 0)], [None, None, None])
    near("SOXX 收盤推估 = 前收 ×(1 + 永續當日漲跌 ÷ 3)", A.est_soxx(150.0, 30.0, 33.0), 155.0, 1e-12)
    near("波動縮放:2% ÷ 日波動,上限 1;算不出來 = 0", list(A.scale([0.04, 0.01, float("nan")])), [0.5, 1.0, 0.0], 1e-15)
    near("目標部位 =(a + 1.23 b)× 縮放;自相關 ≥ 0.10 → A 不算", list(A.stopped(np.array([0.5, 0.5]), np.array([0.2, 0.2]), [0.04, 0.04], [0.05, 0.10])),
         [(0.5 + 1.23 * 0.2) * 0.5, 1.23 * 0.2 * 0.5], 1e-15)

if section("數量"):
    Q = lambda cur, w, e=1000.0, p=30.0: A.target_qty({"LONG": cur[0], "SHORT": cur[1]}, w, e, p, 0.01, 0.01)
    V = lambda r: ((r[0]["LONG"], r[0]["SHORT"]), r[1], r[2])
    chk("數量:空手 → 開多 / 開空(名目 = 目標 × 權益)", [V(Q((0, 0), 0.3)), V(Q((0, 0), -0.3))], [((10.0, 0.0), True, None), ((0.0, 10.0), True, None)])
    chk("數量:差距 25% 以內不動", [V(Q((10, 0), 0.33)), V(Q((0, 10), -0.25))], [((10.0, 0.0), False, None), ((0.0, 10.0), False, None)])
    chk("數量:加碼只補差額、減倉減到目標", [V(Q((10, 0), 0.5)), V(Q((10, 0), 0.2)), V(Q((0, 10), -0.5))],
        [((16.66, 0.0), True, None), ((6.66, 0.0), True, None), ((0.0, 16.66), True, None)])
    chk("數量:反向 → 原來那一側全平再開新方向;歸零 → 全平", [V(Q((10, 0), -0.2)), V(Q((10, 0), 0)), V(Q((0, 0), 0))],
        [((0.0, 6.66), True, None), ((0.0, 0.0), True, None), ((0.0, 0.0), False, None)])
    chk("數量:要新增的金額 2.5 ~ 5 USDT → 湊成 5(⌈5.1 ÷ 價 ÷ 0.01⌉ × 0.01)", [V(Q((0, 0), 0.15, 26.0)), V(Q((0.17, 0), 0.30, 26.0)), V(Q((0, 0), -0.10, 26.0))],
        [((0.17, 0.0), True, "rounded_up"), ((0.34, 0.0), True, "rounded_up"), ((0.0, 0.17), True, "rounded_up")])
    chk("數量:不到 2.5 USDT → 不加(反向時原來那一側照平)", [V(Q((0, 0), 0.08, 26.0)), V(Q((0.17, 0), 0.29, 26.0)), V(Q((10, 0), -0.002))],
        [((0.0, 0.0), True, "below_min"), ((0.17, 0.0), True, "below_min"), ((0.0, 0.0), True, "below_min")])
    chk("數量:剛好 5 USDT 上下,捨去後不到 5 → 用湊滿的數量", V(Q((0, 0), 0.5, 10.0, 30.3)), ((0.17, 0.0), True, None))
    chk("數量:兩側同時有部位 → 和目標相反的一側全平;目標那一側在門檻內就不動", [V(Q((5, 3), 0.16)), V(Q((5, 3), -0.3)), V(Q((5, 3), 0))],
        [((5.0, 0.0), True, None), ((0.0, 10.0), True, None), ((0.0, 0.0), True, None)])
    chk("數量:減倉不受最低金額限制(減 0.07 張 = 2.1 USDT 也照減)", V(Q((0.2, 0), 0.2, 20.0)), ((0.13, 0.0), True, None))

if section("資料"):
    raw = {"chart": {"result": [{"timestamp": [1797431400, 1797517800, 1797604200, 1797890400, 1797897600, 1797901200 + 86400 * 2 - 3600 * 20],
                                 "indicators": {"quote": [{"open": [1, 2, None, 4, 5, 6], "high": [1.5, 2.5, 9, 4.5, 5.5, 6.5], "low": [0.5, 1.5, 9, 3.5, 4.5, 5.5],
                                                           "close": [1.1, 2.1, 9, 4.1, 5.1, None], "volume": [1] * 6}]}}]}}
    chk("Yahoo 解析:紐約日期、缺值的列整列丟掉(12-18 缺開盤、最後一列缺收盤)、同一天取最後一筆(盤中那一列的時間戳是現在)",
        A.yahoo_rows(raw), [("2026-12-16", 1.5, 0.5, 1.1), ("2026-12-17", 2.5, 1.5, 2.1), ("2026-12-21", 5.5, 4.5, 5.1)])
    chk("Yahoo 解析:UTC 凌晨的時間戳算紐約的前一天", A.yahoo_rows({"chart": {"result": [{"timestamp": [1797469200], "indicators": {"quote": [
        {"open": [1], "high": [1], "low": [1], "close": [1]}]}}]}}), [("2026-12-16", 1.0, 1.0, 1.0)])
    chk("Yahoo 請求:只有代號、日線、起訖時間;一般瀏覽器 UA", (A.YF_URL % ("SOXX", 1, 2), "Mozilla/5.0" in A.YF_UA and "@" not in A.YF_UA),
        ("https://query1.finance.yahoo.com/v8/finance/chart/SOXX?interval=1d&period1=1&period2=2&events=div%2Csplits&includePrePost=false", True))
    TODAY, PREV = "2026-12-16", "2026-12-15"

    def yq(today=(151.0, 149.0, 150.0), vix_today=None, **edit):
        q = {"SOXX": [(r[0], r[1], r[2], r[3]) for r in HIST], "^VIX": [(r[0], r[4], r[4], r[4]) for r in HIST], "SOXL": [(r[0], r[5], r[5], r[5]) for r in HIST]}
        if today:
            q["SOXX"].append((TODAY, *today))
        if vix_today:
            q["^VIX"].append((TODAY, vix_today, vix_today, vix_today))
        return {k: edit[k.strip("^")](v) if k.strip("^") in edit else v for k, v in q.items()}
    W = lambda **k: _raises(lambda: A.frame(yq(**{a: b for a, b in k.items() if a not in ("px", "official")}), TODAY, PREV, k.get("px", 30.0), k.get("official", False)), A.NotReady)
    x, vix, info = A.frame(yq(), TODAY, PREV, 30.9, False)
    near("今天那一列(收盤前):收 = 永續推估;高低把推估值夾進去", [info["est"], x.close.iloc[-1], x.high.iloc[-1], x.low.iloc[-1], len(x)], [151.5, 151.5, 151.5, 149.0, 1301], 1e-9)
    x, vix, info = A.frame(yq(), TODAY, PREV, 29.1, False)
    near("今天那一列(收盤前):推估值比 Yahoo 的最低還低 → 低 = 推估值", [x.close.iloc[-1], x.high.iloc[-1], x.low.iloc[-1]], [148.5, 151.0, 148.5], 1e-9)
    x, vix, info = A.frame(yq(today=(152.0, 149.0, 151.2)), TODAY, PREV, 30.9, True)
    near("今天那一列(收盤後):收 = Yahoo 的官方收盤,不用推估值", [x.close.iloc[-1], x.high.iloc[-1], x.low.iloc[-1], info["est"]], [151.2, 152.0, 149.0, 151.5], 1e-9)
    chk("VIX:今天有就用今天的,沒有就沿用前一日", [round(float(vv.reindex(xx.index).ffill().iloc[-1]), 6) for xx, vv, _ in
                                    (A.frame(yq(vix_today=33.0), TODAY, PREV, 30.0, False), A.frame(yq(), TODAY, PREV, 30.0, False))], [33.0, round(HIST[-1][4], 6)])
    chk("檢查 1:SOXX / SOXL / VIX 最後一個已完成的日線不是前一個交易日 → 不交易",
        [W(SOXX=lambda r: r[:-2] + r[-1:]), W(SOXL=lambda r: r[:-1]), W(VIX=lambda r: r[:-1]), W(SOXL=lambda r: [])],
        ["NotReady:stale_SOXX", "NotReady:stale_SOXL", "NotReady:stale_^VIX", "NotReady:stale_SOXL"])
    cut = [r for r in HIST if r[0] <= "2026-11-25"]
    hq = lambda vix_rows: {"SOXX": [(r[0], r[1], r[2], r[3]) for r in cut] + [("2026-11-27", cut[-1][3] + 1, cut[-1][3] - 1, cut[-1][3])],
                           "SOXL": [(r[0], r[5], r[5], r[5]) for r in cut], "^VIX": vix_rows}
    vrows = [(r[0], r[4], r[4], r[4]) for r in cut]
    x2, vix2, _ = A.frame(hq(vrows + [("2026-11-26", 44.0, 44.0, 44.0)]), "2026-11-27", "2026-11-25", cut[-1][5], False)
    chk("檢查 1:VIX 在美股休市日多出來的那一列不算落後,也不會被拿來用(和研究一樣只對齊美股交易日)",
        (round(float(vix2.reindex(x2.index).ffill().iloc[-1]), 6), len(x2)), (round(cut[-1][4], 6), len(cut) + 1))
    chk("檢查 1:VIX 只有休市日那一列、少了前一個交易日 → 仍然算落後",
        _raises(lambda: A.frame(hq(vrows[:-1] + [("2026-11-26", 44.0, 44.0, 44.0)]), "2026-11-27", "2026-11-25", cut[-1][5], False), A.NotReady), "NotReady:stale_^VIX")
    chk("檢查 2:今天那一列不存在(臨時休市 / Yahoo 落後)或高低不合理 → 不交易",
        [W(today=None), W(today=(149.0, 151.0, 150.0)), W(today=(151.0, 0.0, 150.0)), W(today=(151.0, 149.0, 0.0))],
        ["NotReady:no_today", "NotReady:bad_today", "NotReady:bad_today", "NotReady:bad_today"])
    bad = lambda k, val: (lambda r: r[:k] + [(r[k][0], r[k][1], r[k][2], val)] + r[k + 1:])
    chk("檢查 3:歷史不足 1,000 個交易日、有非正數、SOXX 相鄰兩日變動 ≥ 30% → 不交易",
        [W(SOXX=lambda r: r[-1000:]), W(SOXX=lambda r: r[-1001:]), W(SOXX=bad(700, 0.0)), W(VIX=bad(900, 0.0)), W(SOXX=bad(700, HIST[699][3] * 1.31)),
         W(SOXX=bad(700, HIST[699][3] * 0.69))],
        ["NotReady:short_history", None, "NotReady:bad_rows", "NotReady:bad_rows", "NotReady:jump", "NotReady:jump"])
    chk("檢查 3:今天的推估值離前收 30% 以上也算", W(px=57.5, today=(200.0, 149.0, 195.0)), "NotReady:jump")
    chk("檢查 4:Yahoo 今天最新價與永續推估值差超過 3% → 可疑,不交易(3% 以內照做)",
        [W(today=(156.0, 149.0, 154.6)), W(today=(156.0, 149.0, 154.4)), W(today=(151.0, 144.0, 145.4)), W(px=15.0), W(official=True, today=(156.0, 149.0, 154.6))],
        ["NotReady:cross_check", None, "NotReady:cross_check", "NotReady:cross_check", "NotReady:cross_check"])
    chk("檢查:前收或永續現價不是正數 → 不交易", [W(px=0.0), W(SOXL=bad(1299, 0.0))], ["NotReady:bad_price", "NotReady:bad_price"])
    chk("交易日曆:前一個交易日跳過週末、假日、半日市照常", [A.prev_session(date(2026, 12, 21))["date"], A.prev_session(date(2026, 12, 28))["date"],
                                          A.prev_session(date(2026, 11, 27))["date"]], ["2026-12-18", "2026-12-24", "2026-11-25"])
    chk("交易日曆:假日表沒涵蓋的年份 → 拒絕(不猜)", _raises(lambda: A.prev_session(date(2028, 1, 4)), ValueError), "ValueError:")

D2, D3, D4 = (B.session(date(2026, 12, k)) for k in (17, 18, 21))
STOP20 = [("LONG", "SELL", 20.0, 10.0)]
if section("時點"):
    Wk = lambda st, now, g=GUARDS, m="real": round(A.next_wake_s(st, g, m, now, 60), 1)
    chk("醒來時間:旗標關 / 模擬模式 = 原間隔", (Wk({}, TT - 5000, {}), Wk({}, TT - 5000, GUARDS, "paper")), (60, 60))
    chk("醒來時間:T − 15 分鐘、T − 2 分鐘、T 準時醒來", (Wk({}, TT - 15 * MIN - 10_000), Wk({}, TT - 10 * MIN), Wk({}, TT - 2 * MIN - 3000), Wk({}, TT - 30_000), Wk({}, TT - 2500)),
        (10.2, 60.0, 3.2, 30.2, 2.7))
    chk("醒來時間:視窗內還沒決策成功 → 20 秒;今天已決策 / 視窗結束 / 週六 → 原間隔",
        (Wk({}, TT + 1000), Wk({"avg": {"last_ok": "2026-12-16"}}, TT + 1000), Wk({}, CLOSE + 121 * MIN), Wk({}, TT + 3 * 86_400_000)), (20.0, 60.0, 60.0, 60.0))
    chk("醒來時間:有單沒查清楚 → 5 秒;現價接近停損 → 15 秒(其他策略有以輪數計的工作時不加快);停機 → 不為決策醒來",
        (Wk({"avg": {"urgent": True}}, OPEN), Wk({"avg": {"near": True}}, OPEN), round(A.next_wake_s({"avg": {"near": True}}, GUARDS, "real", OPEN, 60, True), 1),
         Wk({"avg": {"halt": {"code": "x"}}}, TT - 2500)), (5.0, 15.0, 60.0, 60.0))
    w, b = start(0.3)
    go(w, b, TT - 1000)
    chk("時點:T 之前不下單,但已經先抓好 Yahoo(T − 15 分鐘一次、T − 2 分鐘再一次,每次三檔)", (held(w), sent(w, "place_market"), w.yf_n), ((0.0, 0.0), [], 6))
    go(w, b, TT + 1000)
    chk("時點:T(收盤前 60 秒)準時決策,用永續推估的收盤", (held(w), b.av["last_ok"], b.av["last"]["sig"]["official"], stops(w)), ((10.0, 0.0), "2026-12-16", False, STOP20))
    n = len(w.calls)
    go(w, b, CLOSE + 130 * MIN)
    chk("時點:每個交易日最多決策一次(之後到視窗結束不再下單、不再抓 Yahoo)",
        ([c for c in w.calls[n:] if c[0] in ("place_market", "close_market", "place_stop", "cancel", "yahoo")], held(w)), ([], (10.0, 0.0)))
    for label, day, hhmm in (("半日市在紐約 12:59:00 決策(17:59 UTC)", date(2026, 12, 24), "17:59"), ("夏令時間 T = 19:59 UTC", date(2026, 7, 1), "19:59")):
        ses = B.session(day)
        w, b = start(0.3, now=ses["close_ms"] - 10 * MIN, hist=make_history(day))
        go(w, b, ses["close_ms"] - 61_000)
        pre = held(w)
        go(w, b, ses["close_ms"] - 55_000)
        chk("時點:" + label, (pre, held(w), datetime.fromtimestamp((ses["close_ms"] - 60_000) / 1000, timezone.utc).strftime("%H:%M")), ((0.0, 0.0), (10.0, 0.0), hhmm))
    xmas = B._utc_ms(date(2026, 12, 25))
    w, b = start(0.3, now=xmas + 12 * 3_600_000, hist=make_history(date(2026, 12, 25)))
    go(w, b, xmas + 42 * 3_600_000, cap=600)
    chk("時點:休市日(聖誕節、週六)整天不動作、不抓 Yahoo、不算錯過", (held(w), w.yf_n, b.said("沒有完成決策")), ((0.0, 0.0), 0, 0))
    w, b = start(0.3, now=CLOSE + 30_000)
    go(w, b, CLOSE + 40_000)
    chk("時點:收盤後 2 分鐘內才啟動 → 仍用永續推估", (held(w), b.av["last"]["sig"]["official"]), ((10.0, 0.0), False))
    w, b = start(0.3, now=CLOSE + 30 * MIN)
    go(w, b, CLOSE + 31 * MIN)
    chk("時點:晚啟動(收盤後 30 分鐘)→ 視窗內補做,今天的收盤用 Yahoo 的官方收盤", (held(w), b.av["last"]["sig"]["official"], stops(w)), ((10.0, 0.0), True, STOP20))
    w, b = start(0.3, now=CLOSE + 121 * MIN)
    go(w, b, CLOSE + 200 * MIN)
    chk("時點:視窗(收盤 + 120 分鐘)結束後才啟動 → 今天不決策", (held(w), b.av["last_ok"], w.yf_n), ((0.0, 0.0), None, 0))
    w, b = decided(0.3)
    go(w, b, CLOSE + 3 * MIN)
    w.close_day()
    w.fail["yahoo"] = lambda: "HTTP 503 yahoo down"
    TARGET[0] = 0.0
    go(w, b, D2["close_ms"] - 30 * MIN, cap=600)
    go(w, b, D2["close_ms"] + 119 * MIN)
    chk("錯過一天:視窗內一直重試、同一種原因只推一次、不下單", (held(w), stops(w), b.said("還不能決策"), b.said("沒有完成決策"), b.av["last_ok"]), ((10.0, 0.0), STOP20, 1, 0, "2026-12-16"))
    go(w, b, D2["close_ms"] + 125 * MIN)
    chk("錯過一天:視窗結束 → 部位與停損照舊、推播一次", (held(w), stops(w), b.said("沒有完成決策"), b.av["halt"]), ((10.0, 0.0), STOP20, 1, None))
    w.close_day()
    go(w, b, D3["close_ms"] - 30 * MIN, cap=600)
    chk("錯過一天之後:第二天的視窗還沒結束前不平倉", (held(w), b.said("沒有完成決策")), ((10.0, 0.0), 1))
    go(w, b, D3["close_ms"] + 125 * MIN)
    chk("連續錯過 2 個交易日且有部位 → 市價平倉、撤停損、推播;不是停機", (clean(w), b.av["halt"], b.said("已全部平倉"), b.said("部位與停損照舊"), b.av["last_ok"]), (True, None, 1, 2, "2026-12-16"))
    w.close_day()
    w.fail.pop("yahoo")
    TARGET[0] = 0.3
    go(w, b, D4["close_ms"] - 30 * MIN, cap=600)
    go(w, b, D4["close_ms"] - 55_000)
    chk("資料恢復後自動照常(不用恢復代號)", (held(w), b.av["last_ok"], stops(w)), ((10.0, 0.0), "2026-12-21", STOP20))
    w, b = decided(0.3)
    go(w, b, CLOSE + 3 * MIN)
    w.now = B._utc_ms(date(2026, 12, 19)) + 15 * 3_600_000
    b.restart()
    w.move(30.0, 1000); b.tick()
    go(w, b, w.now + 3 * MIN)
    chk("機器人沒開而錯過 2 個交易日 → 重啟後市價平倉並推播", (clean(w), b.av["halt"], b.said("已全部平倉"), b.said("機器人沒開")), (True, None, 1, 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 3 * MIN)
    w.close_day()
    for iso in ("2026-12-17", "2026-12-18"):
        w.done.append((iso, *w.done[-1][1:]))
    w.now = D4["close_ms"] - 60_000 + 500
    b.restart()
    TARGET[0] = 0.5
    w.move(30.0, 500); b.tick()
    go(w, b, w.now + 30_000)
    chk("機器人沒開而錯過 2 個交易日,但重啟時今天的視窗還開著 → 直接照今天的目標調整,不先平倉",
        (held(w), sent(w, "close_market"), b.av["last_ok"]), ((16.66, 0.0), [], "2026-12-21"))
    w, b = decided(0.3)
    go(w, b, CLOSE + 3 * MIN)
    w.close_day()
    for iso in ("2026-12-17", "2026-12-18"):
        w.done.append((iso, *w.done[-1][1:]))
    w.now = D4["close_ms"] - 60_000 - 10 * MIN
    b.restart()
    TARGET[0] = 0.5
    go(w, b, D4["close_ms"] - 60_000 - 5000)
    pre = (held(w), sent(w, "close_market"), b.said("連續 2 個交易日"))
    go(w, b, D4["close_ms"] - 55_000)
    chk("錯過 2 個交易日後在決策前 10 分鐘重啟 → 推播,但等今天決策,不先平倉", (pre, held(w), sent(w, "close_market")), (((10.0, 0.0), [], 1), (16.66, 0.0), []))

def order_calls(w, n=0):
    return [c[0] for c in w.calls[n:] if c[0] in ("close_market", "place_market", "place_stop", "cancel")]


def stop_px(qty, ref, side=1, equity=1000.0, limit=0.1):
    return round(ref * (1 - limit / (side * qty * ref / equity)) + 1e-9, 2)


if section("調整"):
    w, b = decided(0.3)
    chk("開倉:空手 → 目標 30% = 10 張;停損 = 成交價 ×(1 − 10% ÷ 30%)= 20;先開倉再掛停損",
        (held(w), stops(w), order_calls(w), b.av["book"]["LONG"]), ((10.0, 0.0), STOP20, ["place_market", "place_stop"], {"qty": 10.0, "cost": 30.0}))
    n = len(w.calls)
    next_day(w, b, 0.5)
    chk("加碼:30% → 50% 只買差額 6.66 張;停損照實際部位重算,新單掛上才撤舊單",
        (held(w), stops(w), order_calls(w, n)), ((16.66, 0.0), [("LONG", "SELL", stop_px(16.66, 30.0), 16.66)], ["place_market", "place_stop", "cancel"]))
    n = len(w.calls)
    next_day(w, b, 0.2)
    chk("減倉:50% → 20% 賣到剩 6.66 張;停損換成新數量",
        (held(w), stops(w), order_calls(w, n)), ((6.66, 0.0), [("LONG", "SELL", stop_px(6.66, 30.0), 6.66)], ["close_market", "place_stop", "cancel"]))
    n = len(w.calls)
    next_day(w, b, -0.3)
    chk("反向:先市價平掉多單(多單沒了,它的停損就可以撤),再開空單、掛空單的停損(在上方 40)",
        (held(w), stops(w), order_calls(w, n)), ((0.0, 10.0), [("SHORT", "BUY", 40.0, 10.0)], ["close_market", "cancel", "place_market", "place_stop"]))
    n = len(w.calls)
    next_day(w, b, 0.0)
    chk("平倉:目標歸零 → 全平、停損撤掉、交易所上乾淨", (clean(w), order_calls(w, n), b.av["last_ok"]), (True, ["close_market", "cancel"], "2026-12-22"))
    chk("每天的決策都有推播,內容有目標與停損", (b.said("📊"), b.said("停損 40"), b.said("目標空手") + b.said("空手")), (5, 1, 1))
    w, b = decided(0.3)
    n = len(w.calls)
    next_day(w, b, 0.33, px=33.0)
    chk("門檻內不動:目標 33%、實際 33% → 不下市價單;停損價用「實際」部位與今天的價格重算(33 ×(1 − 10% ÷ 33%)= 23),先掛新的再撤舊的",
        (held(w), stops(w), order_calls(w, n)), ((10.0, 0.0), [("LONG", "SELL", 23.0, 10.0)], ["place_stop", "cancel"]))
    n = len(w.calls)
    next_day(w, b, 0.42, px=36.0)
    chk("門檻內不動:實際 36%、目標 42% → 停損用實際的 36% 算(26),不是用目標的 42% 算(27.43)",
        (held(w), stops(w), order_calls(w, n)), ((10.0, 0.0), [("LONG", "SELL", 26.0, 10.0)], ["place_stop", "cancel"]))
    n = len(w.calls)
    next_day(w, b, 0.42, px=36.0)
    chk("門檻內不動、價格也沒變 → 停損原封不動(不重複掛)", (stops(w), order_calls(w, n), b.av["last_ok"]), ([("LONG", "SELL", 26.0, 10.0)], [], "2026-12-21"))
    w, b = decided(0.08)
    chk("多單小到單日不可能賠到上限 → 不掛停損", (held(w), stops(w), b.said("不用掛")), ((2.66, 0.0), [], 1))
    w, b = decided(-0.03)
    chk("空單再小也掛停損(可以很遠:30 ×(1 + 10% ÷ 3%)= 130)", (held(w), stops(w)), ((0.0, 1.0), [("SHORT", "BUY", 130.0, 1.0)]))
    w, b = decided(0.15, equity=26.0)
    chk("湊 5:要新增 3.9 USDT → 湊成 0.17 張(5.1 USDT)", (held(w), b.said("湊成 5 USDT"), b.av["last_ok"]), ((0.17, 0.0), 1, "2026-12-16"))
    w, b = decided(0.08, equity=26.0)
    chk("不足 2.5:要新增 2.08 USDT → 不加,當天仍算決策完成", (held(w), sent(w, "place_market"), b.said("不到 2.5 USDT"), b.av["last_ok"]), ((0.0, 0.0), [], 1, "2026-12-16"))
    w, b = decided(0.3, equity=20.0)
    w.min_on_close = True
    n = len(w.calls)
    next_day(w, b, 0.2)
    chk("減倉被交易所以最低金額拒絕(-4164)→ 這次不減、不重試;停損照實際部位掛",
        (held(w), order_calls(w, n), b.av["last"]["no_cut"], b.av["last_ok"], [s[3] for s in stops(w)]), ((0.2, 0.0), ["close_market"], {"LONG": "min_notional"}, "2026-12-17", [0.2]))
    for label, kw, why in (("Discord 暫停", dict(ctx={"entries_paused": True}), "paused"), ("帳戶斷路器(不清倉)", dict(ctx={"ks_tripped": True}, guards={"kill_switch_flatten": False}), "kill_switch"),
                           ("機器人當日虧損斷路器", dict(ctx={"bot_ks_tripped": True}), "bot_kill_switch"), ("pre_trade_check 不過", dict(guards={"max_symbol_notional_pct": 20.0}), "風控:max_symbol_notional_pct"),
                           ("SOXLUSDT 在保留清單", dict(guards={"reserved_symbols": [S]}), "reserved"), ("portfolio 有 SOXLUSDT 的 lane", dict(ctx={"lanes": {"x": {"symbol": S}}}), "lane_conflict"),
                           ("單向持倉模式", dict(ctx={"hedge": False}), "one_way_mode"), ("soxl_b1 也是 true(設定錯誤)", dict(guards={"soxl_b1": True}), "b1_conflict")):
        w, b = decided(0.3, **kw)
        chk(f"被封鎖({label})→ 不開倉,當天算決策完成並說明原因", (held(w), sent(w, "place_market"), b.av["last"]["no_add"], b.av["last_ok"], b.said("沒有開倉 / 加碼")), ((0.0, 0.0), [], why, "2026-12-16", 1))
    w, b = decided(0.3)
    b.ctx.entries_paused = True
    next_day(w, b, 0.5)
    chk("被封鎖時不加碼,部位與停損照舊", (held(w), stops(w), b.av["last"]["no_add"]), ((10.0, 0.0), STOP20, "paused"))
    next_day(w, b, 0.2)
    chk("被封鎖時減倉照做、停損照掛", (held(w), stops(w)), ((6.66, 0.0), [("LONG", "SELL", stop_px(6.66, 30.0), 6.66)]))
    next_day(w, b, -0.3)
    chk("被封鎖時反向:平掉原來的,不開新方向", (clean(w), b.av["last"]["no_add"], b.av["last_ok"]), (True, "paused", "2026-12-21"))
    w, b = start(0.3)
    w.child = [0.4]
    go(w, b, TT + 5000)
    chk("開倉只成交 40% → 補送剩下的 6 張,最後剛好到目標;停損掛全數量", (held(w), [c[2] for c in sent(w, "place_market")], stops(w), max(w.accepted.values())), ((10.0, 0.0), ["10", "6"], STOP20, 1))
    w, b = start(0.3)
    w.child = [0.0] * 9
    go(w, b, TT + 60_000)
    chk("開倉一直失效 → 最多補送 5 次(共 6 張單),之後以實際部位為準並告警;當天算決策完成",
        (held(w), len(sent(w, "place_market")), b.av["last"]["no_add"], b.av["last_ok"], b.said("沒有完全做完")), ((0.0, 0.0), 6, "max_tries", "2026-12-16", 1))
    w, b = decided(0.3)
    w.child = [0.5, 0.0, 1.0]
    n = len(w.calls)
    next_day(w, b, -0.3)
    seq = order_calls(w, n)
    chk("反向時平倉單只成交一半 → 補送到平完,才開新方向;等待補送的那幾秒,剩下的多單停損跟著換成剩下的數量",
        (held(w), stops(w), seq.count("close_market"), seq.count("place_market"), seq.index("place_market") > max(i for i, c in enumerate(seq) if c == "close_market"),
         [c[4] for c in w.calls[n:] if c[0] == "place_stop"]), ((0.0, 10.0), [("SHORT", "BUY", 40.0, 10.0)], 3, 1, True, ["5", "10"]))
    w, b = decided(0.3)
    w.child = [0.5] + [0.0] * 80
    next_day(w, b, -0.3)
    t2 = D2["close_ms"] - 60_000
    go(w, b, t2 + 10 * MIN)
    mid = (held(w), bool(b.av["plan"]), [s[3] for s in stops(w)], len([1 for t, n in w.log if n == "close_market" and t >= t2 - 1000]))
    go(w, b, D2["close_ms"] + 125 * MIN)
    chk("反向時平倉一直平不完(到視窗結束)→ 不開新方向(不會兩邊都有部位),等待期間與結束後停損都照剩下的實際部位掛,告警",
        (mid, held(w), sent(w, "place_market")[1:], b.av["last"]["no_cut"], b.av["last"]["no_add"], stops(w), b.said("沒有完全做完")),
        (((5.0, 0.0), True, [5.0], 9), (5.0, 0.0), [], {"LONG": "window_over"}, "opposite_open", [("LONG", "SELL", stop_px(5.0, 30.0), 5.0)], 1))
    w, b = start(0.3)
    w.fail["open_after"] = [ERESET]
    go(w, b, TT + 5000)
    chk("開倉單送出後斷線(其實已成交)→ 用原單號查到成交,不重送", (held(w), len(sent(w, "place_market")), stops(w)), ((10.0, 0.0), 1, STOP20))
    w, b = start(0.3)
    w.fail["open"] = [ERESET]
    go(w, b, TT + 25_000)
    pre = (held(w), len(sent(w, "place_market")), b.av["last_ok"])
    go(w, b, TT + 3 * MIN)
    mid = (held(w), len(sent(w, "place_market")), b.av["last_ok"], b.av["last"]["no_add"], stops(w))
    next_day(w, b, 0.3)
    chk("M5 開倉單送出時斷線(其實沒送到)→ 送出結果不明就永不補送:查不到 = 當沒成交、今天不加(推播備註);隔天照常決策",
        (pre, mid, held(w), len(sent(w, "place_market")), stops(w)), (((0.0, 0.0), 1, None), ((0.0, 0.0), 1, "2026-12-16", "unknown", []), (10.0, 0.0), 2, STOP20))
    w, b = start(0.3)
    w.fail["open_after"], w.fail["query"] = [ERESET], (lambda: E503 if w.now < TT + 200_000 else None)
    go(w, b, TT + 50_000)
    pre = (held(w), len(sent(w, "place_market")), b.av["last_ok"], stops(w))
    go(w, b, TT + 90_000)
    chk("開倉單結果不明又一直查不到 → 60 秒後以部位讀數認定成交量,不重送,馬上掛停損",
        (pre, len(sent(w, "place_market")), b.av["book"]["LONG"]["qty"], stops(w), b.av["last_ok"], b.said("查不到完整結果")), (((10.0, 0.0), 1, None, []), 1, 10.0, STOP20, "2026-12-16", 1))
    w, b = start(0.3)
    w.fail["open_after"], w.fail["query"] = [ERESET], (lambda: E503 if w.now < TT + 200_000 else None)
    w.lag = lambda: 150_000 if w.now < TT + 200_000 else 0
    go(w, b, TT + 7 * MIN)
    chk("開倉單結果不明、查不到、連部位讀數也落後 → 絕不重送;讀數追上後以交易所為準接手並補停損",
        (held(w), len(sent(w, "place_market")), stops(w), b.said("已接手並重掛停損"), b.av["last"]["no_add"]), ((10.0, 0.0), 1, STOP20, 1, "unknown"))
    w, b = start(0.3)
    w.fail["open_after"], w.lag = [ERESET], (lambda: 20_000)
    go(w, b, TT + 3 * MIN)
    chk("開倉單送出後斷線、查詢又落後 20 秒(交易所暫時說沒有這張單)→ 30 秒內不認定沒送成,不重送", (held(w), len(sent(w, "place_market")), stops(w)), ((10.0, 0.0), 1, STOP20))
    w, b = decided(0.3)
    go(w, b, CLOSE + 3 * MIN)
    w.close_day()
    TARGET[0] = 0.2
    go(w, b, D2["close_ms"] - 61_000)
    t2 = D2["close_ms"] - 60_000
    w.fail["close_after"], w.fail["query"] = [ERESET], (lambda: E503 if w.now < t2 + 200_000 else None)
    w.lag = lambda: 150_000 if w.now < t2 + 200_000 else 0
    go(w, b, t2 + 150_000)
    mid = (len(sent(w, "close_market")), b.av["last"]["no_cut"], b.av["book"]["LONG"]["qty"])
    go(w, b, t2 + 7 * MIN)
    chk("減倉單結果不明、查不到、部位讀數也落後 → 絕不重送;讀數追上後確認是那張單造成的,補記成它的成交(不當成交易所端平倉、不停機),停損換成新數量",
        (mid, held(w), [c[2] for c in sent(w, "close_market")], b.av["halt"], [s[3] for s in stops(w)], b.said("已補記成它的成交")),
        ((1, {"LONG": "unknown"}, 10.0), (6.66, 0.0), ["3.34"], None, [6.66], 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 3 * MIN)
    w.close_day()
    TARGET[0] = 0.2
    go(w, b, D2["close_ms"] - 61_000)
    w.fail["close_after"], w.fail["query"] = [ERESET], (lambda: E503 if w.now < t2 + 200_000 else None)
    w.lag = lambda: 150_000 if w.now < t2 + 200_000 else 0
    go(w, b, t2 + 200_000)
    w._trade("SELL", "LONG", w.pos["LONG"][0])
    go(w, b, t2 + 8 * MIN)
    chk("減倉單結果不明之後,部位少掉的量比那張單還多 → 對不上,照交易所端平倉處理:停機", (clean(w), (b.av["halt"] or {}).get("reason"), b.said("已補記成它的成交")), (True, "external", 0))
    w, b = decided(0.3)
    go(w, b, CLOSE + 3 * MIN)
    w.close_day()
    TARGET[0] = 0.5
    go(w, b, D2["close_ms"] - 61_000)
    w.child, w.fail["query"] = [0.0], (lambda: E503 if w.now < t2 + 200_000 else None)
    go(w, b, t2 + 5 * MIN)
    chk("加碼單其實沒成交(失效)又一直查不到 → 60 秒後以部位讀數認定:只認「比帳上多出來的」(0 張),不把原有的 10 張再算一次",
        (held(w), b.av["book"]["LONG"]["qty"], b.av["halt"], stops(w), b.av["last"]["no_add"]), ((10.0, 0.0), 10.0, None, STOP20, "unknown"))
    w, b = start(0.3)
    w.slow_child = 10 ** 9
    go(w, b, TT + 50_000)
    mid = (b.av.get("last_ok"), stops(w))
    go(w, b, TT + 2 * MIN)
    chk("市價單收下了但狀態一直不到終態 → 60 秒後不再等,以部位讀數認定成交、掛停損、完成當天決策",
        (mid, held(w), b.av["book"]["LONG"]["qty"], stops(w), b.av["last_ok"], len(sent(w, "place_market"))), ((None, []), (10.0, 0.0), 10.0, STOP20, "2026-12-16", 1))
    w, b = start(0.3)
    w.fail["open"] = [EHARD]
    go(w, b, TT + 30_000)
    chk("開倉單被交易所拒絕(保證金不足)→ 不重送,當天算決策完成並告警", (held(w), len(sent(w, "place_market")), b.av["last"]["no_add"], b.said("沒有完全做完")), ((0.0, 0.0), 1, "rejected", 1))
    w, b = start(0.3)
    w.fail["open"] = ["HTTP 429 slow", "HTTP 429 slow"]
    go(w, b, TT + 5000)
    chk("限速(429)= 沒有執行 → 同一張單號重送", (held(w), len(sent(w, "place_market")), len(w.accepted)), ((10.0, 0.0), 3, 2))
    w, b = start(0.3)
    w.fail["save"] = lambda: "disk full" if w.now >= TT else None
    go(w, b, TT + 5000)
    chk("存檔失敗 → 開倉單不送(沒存到單號就不送)", (held(w), sent(w, "place_market")), ((0.0, 0.0), []))
    w, b = decided(0.3)
    go(w, b, CLOSE + 3 * MIN)
    w.close_day()
    TARGET[0] = 0.0
    w.fail["save"] = lambda: "disk full"
    go(w, b, D2["close_ms"] - 55_000)
    chk("存檔失敗 → 平倉單照送(不能因為存不了檔就不平倉)", clean(w), True)

def halted(target=0.3, **kw):
    w, b = decided(target, **kw)
    w.move(19.9)
    go(w, b, w.now + 2 * MIN)
    return w, b


if section("停損"):
    w, b = halted()
    code = (b.av["halt"] or {}).get("code")
    chk("停損成交 → 停機:確認空手、沒有掛單、推播停機代號(= 觸發日)", (clean(w), code, (b.av["halt"] or {}).get("reason"), b.said("🛑 停機"), b.said('soxl_avg_resume 設成 "2026-12-16"')),
        (True, "2026-12-16", "stop", 1, 1))
    n = len(w.calls)
    next_day(w, b, 0.3, px=30.0)
    next_day(w, b, 0.3)
    chk("停機期間不進場、不抓 Yahoo;每天最多提醒一次", ([c for c in w.calls[n:] if c[0] in ("place_market", "place_stop", "yahoo")], clean(w), b.said("仍在停機")), ([], True, 2))
    b.ctx.guards["soxl_avg_resume"] = "2026-12-17"
    next_day(w, b, 0.3)
    chk("恢復代號不符 → 繼續停機", (clean(w), (b.av["halt"] or {}).get("code")), (True, "2026-12-16"))
    b.ctx.guards["soxl_avg_resume"] = "2026-12-16"
    next_day(w, b, 0.3)
    chk("恢復代號相符(重啟後)→ 恢復,下一個決策時點照常進場", (held(w), b.av["halt"], b.said("▶️ 已恢復"), b.av["last_ok"]), ((10.0, 0.0), None, 1, "2026-12-22"))
    w.move(19.9)
    go(w, b, w.now + 2 * MIN)
    chk("恢復後再停機:代號是新的觸發日,舊代號不會自動放行", (clean(w), (b.av["halt"] or {}).get("code")), (True, "2026-12-22"))
    w, b = halted(guards={"soxl_avg_resume": "2026-12-16"})
    go(w, b, w.now + 2 * MIN)
    chk("設定檔裡本來就留著和今天一樣的代號 → 停機改用別的代號,不會自己恢復", ((b.av["halt"] or {}).get("code"), b.said("已恢復")), ("2026-12-16-2", 0))
    w, b = halted()
    b.ctx.guards["soxl_avg_resume"] = "2026-12-16"
    b.tick()
    st = b.ctx.st
    st["avg"]["last_ok"] = None
    w, b2 = start(0.3)
    b2.ctx.st, b2.ctx.guards = st, b.ctx.guards
    go(w, b2, TT + 5000)
    w.move(19.9)
    go(w, b2, w.now + 2 * MIN)
    chk("同一天第二次停機 → 代號加序號,用過的舊代號不會放行", (clean(w), st["avg"]["resumed"], (b2.av["halt"] or {}).get("code")), (True, ["2026-12-16"], "2026-12-16-2"))
    w, b = decided(0.3)
    w.child = [0.3]
    w.move(19.9)
    mid = held(w)
    go(w, b, w.now + 2 * MIN)
    chk("停損只成交 30% → 剩下的市價補平到空手,再停機", (mid, clean(w), [c[2] for c in sent(w, "close_market")], (b.av["halt"] or {}).get("reason")), ((7.0, 0.0), True, ["7"], "stop"))
    w, b = decided(0.3)
    w.child = [0.3, 0.5, 0.0, 1.0]
    w.move(19.9)
    go(w, b, w.now + 3 * MIN)
    chk("補平的市價單也只成交一部分 / 失效 → 一直補到平完", (clean(w), len(sent(w, "close_market")), (b.av["halt"] or {}).get("reason")), (True, 3, "stop"))
    w, b = decided(0.3)
    for a in w.algos.values():
        a["trig"] = 1.0
    w.move(19.9)
    go(w, b, w.now + 100_000)
    pre = (held(w), sent(w, "close_market"))
    go(w, b, w.now + 30_000)
    chk("軟體備援:現價越過停損價、停損單 60 秒內沒成交 → 市價平倉並停機", (pre, clean(w), (b.av["halt"] or {}).get("reason"), b.said("軟體備援")), (((10.0, 0.0), []), True, "soft_stop", 2))
    w, b = decided(0.3)
    for a in w.algos.values():
        a["trig"] = 1.0
    w.move(19.9)
    go(w, b, w.now + 70_000)
    mid = dict(b.av["breach"])
    w.move(21.0)
    go(w, b, w.now + 3 * MIN)
    chk("軟體備援:價格 60 秒內回到停損價之上 → 不平倉", (len(mid), held(w), b.av["halt"], b.av["breach"]), (1, (10.0, 0.0), None, {}))
    w, b = decided(0.3)
    for a in w.algos.values():
        a["trig"] = 1.0
    w.move(19.9)
    w.px_age = 120_000
    go(w, b, w.now + 3 * MIN)
    chk("軟體備援:太舊的價格(超過 60 秒)不拿來判斷", (held(w), b.av["halt"]), ((10.0, 0.0), None))
    got = []
    for how in ("fail", "old"):
        w, b = decided(0.3)
        go(w, b, CLOSE + 10 * MIN)
        if how == "fail":
            w.fail["ticker"] = lambda: E503
        else:
            w.px_age = 120_000
        go(w, b, w.now + 1000)
        got.append((b.av["urgent"], b.av["near"], A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 60)))
    chk("軟體備援:有部位要盯、價格讀不到 / 太舊 → 15 秒後再讀(不是照平常的 60 秒)", got, [(False, True, 15.0)] * 2)
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w.cancel_algo(next(iter(w.algos)))
    w.fail["algo_query"] = lambda: E503
    go(w, b, w.now + 1000)
    mid = (b.av["urgent"], A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 60), stops(w))
    go(w, b, w.now + 6 * MIN)
    chk("停損單查不到、也不在掛單清單裡 → 5 秒一輪追(不是 60 秒);5 分鐘還查不清楚 → 以部位認定、照原價重掛",
        (mid, stops(w), len(sent(w, "place_stop")), b.av["halt"]), ((True, 5.0, []), STOP20, 2, None))
    w, b = start(0.3)
    w.fail["place"] = ['HTTP 400 POST /fapi/v1/algoOrder -> {"code":-2021,"msg":"Order would immediately trigger."}']
    go(w, b, TT + 60_000)
    chk("掛停損回「會立刻觸發」(-2021)→ 立刻市價平倉並停機", (clean(w), (b.av["halt"] or {}).get("reason"), len(sent(w, "place_stop")), b.said("🛑 停機:掛停損時價格已越過停損價")), (True, "stop_crossed", 1, 1))
    w, b = start(0.3)
    w.fail["place"] = lambda: EHARD
    go(w, b, TT + 60_000)
    chk("停損掛不上 3 次 → 市價平倉並停機", (clean(w), (b.av["halt"] or {}).get("reason"), len(sent(w, "place_stop")), b.said("停損掛不上(第")), (True, "no_stop", 3, 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 3 * MIN)
    w.close_day()
    TARGET[0] = 0.5
    go(w, b, D2["close_ms"] - 61_000)
    w.fail["place"] = [EHARD]
    w.move(30.0, 1200); b.tick()
    mid = stops(w)
    go(w, b, D2["close_ms"])
    chk("新停損第一次掛不上 → 舊單保留著並告警;下一次掛上才撤舊單", (mid, stops(w), b.av["halt"], b.said("停損掛不上(第 1 次")), (STOP20, [("LONG", "SELL", stop_px(16.66, 30.0), 16.66)], None, 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 3 * MIN)
    w.close_day()
    TARGET[0] = 0.5
    go(w, b, D2["close_ms"] - 61_000)
    w.hide = 1
    w.move(30.0, 1200); b.tick()
    mid = stops(w)
    go(w, b, D2["close_ms"] + 2 * MIN)
    chk("新停損收下了但還查不到 → 舊停損先留著(兩張都掛著);查不到的那張 60 秒後重掛一張,確認後才撤舊的,最後只剩一張",
        (mid, stops(w), b.av["halt"]), (sorted(STOP20 + [("LONG", "SELL", stop_px(16.66, 30.0), 16.66)]), [("LONG", "SELL", stop_px(16.66, 30.0), 16.66)], None))
    w, b = start(0.3)
    w.fail["place_after"] = [ERESET]
    go(w, b, TT + 30_000)
    chk("停損送出後斷線(其實掛上了)→ 用原單號查到,不重掛", (stops(w), len(sent(w, "place_stop")), b.av["last_ok"]), (STOP20, 1, "2026-12-16"))
    w, b = start(0.3)
    w.fail["place"] = [ERESET]
    go(w, b, TT + 20_000)
    mid = (stops(w), b.av["last_ok"])
    go(w, b, TT + 60_000)
    chk("停損送出時斷線(其實沒掛上)→ 30 秒確認沒有這張單後重掛;掛上之前不算決策完成", (mid, stops(w), len(sent(w, "place_stop")), b.av["last_ok"]), (([], None), STOP20, 2, "2026-12-16"))
    w, b = start(0.3)
    w.hide = 1
    go(w, b, TT + 3 * MIN)
    chk("停損掛上了但一直查不到 → 60 秒後再掛一張,查不到的那張之後當成外來的單撤掉;最後只剩一張", (stops(w), len(sent(w, "place_stop")), b.av["halt"]), (STOP20, 2, None))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w.cancel_algo(next(iter(w.algos)))
    pre = stops(w)
    go(w, b, w.now + 2 * MIN)
    chk("停損單不見了(被撤掉)→ 下一輪照原價、原數量重掛", (pre, stops(w), len(sent(w, "place_stop"))), ([], STOP20, 2))
    w, b = start(-0.03)
    w.fail["place"] = ['HTTP 400 POST /fapi/v1/algoOrder -> {"code":-4016,"msg":"Limit price can\'t be higher than 60."}']
    go(w, b, TT + 30_000)
    chk("空單停損價超出交易所價格上限 → 不掛並記錄(不算失敗、不停機),當天算決策完成", (held(w), stops(w), b.av["stop"]["SHORT"]["none"], b.av["halt"], b.av["last_ok"], b.said("交易所不收")),
        ((0.0, 1.0), [], "cap", None, "2026-12-16", 1))
    w.move(131.0)
    go(w, b, w.now + 2 * MIN)
    chk("沒掛出去的空單停損由程式盯:現價越過 → 立刻市價平倉並停機", (clean(w), (b.av["halt"] or {}).get("reason")), (True, "soft_stop"))
    w, b = start(-0.3)
    w.fail["place"] = lambda: 'HTTP 400 POST /fapi/v1/algoOrder -> {"code":-4016,"msg":"x"}' if False else EHARD
    go(w, b, TT + 60_000)
    chk("一般大小的空單停損掛不上(停損價不到參考價 2 倍)→ 照「掛不上 3 次」處理:平倉並停機", (clean(w), (b.av["halt"] or {}).get("reason")), (True, "no_stop"))
    w, b = decided(0.2, guards={"soxl_avg_risk": 2.0})
    chk("風險倍數 2:部位加倍(40% = 13.33 張)、單日虧損上限 20%(停損 30 ×(1 − 20% ÷ 40%)= 15)", (held(w), stops(w)), ((13.33, 0.0), [("LONG", "SELL", stop_px(13.33, 30.0, limit=0.2), 13.33)]))
    w, b = decided(0.3, ctx={"risk_scale": 0.5})
    chk("帳戶的 risk_scale 也乘進去(0.5 → 15% = 5 張、上限 5%)", (held(w), stops(w)), ((5.0, 0.0), [("LONG", "SELL", stop_px(5.0, 30.0, limit=0.05), 5.0)]))

if section("對帳"):
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w._trade("SELL", "LONG", 4.0)
    go(w, b, w.now + 40_000)
    pre = (held(w), b.av["halt"], b.av["book"]["LONG"]["qty"])
    go(w, b, w.now + 2 * MIN)
    chk("部位比帳上少、連續 50 秒 → 視為交易所端平倉:剩下的市價平掉、撤停損、停機並推播",
        (pre, clean(w), (b.av["halt"] or {}).get("reason"), (b.av["halt"] or {}).get("code"), b.said("交易所少"), [c[2] for c in sent(w, "close_market")]),
        (((6.0, 0.0), None, 10.0), True, "external", "2026-12-16", 1, ["6"]))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w._trade("SELL", "LONG", 10.0)
    go(w, b, w.now + 3 * MIN)
    chk("部位整個被交易所端平掉 → 撤掉停損、停機(不送平倉單)", (clean(w), (b.av["halt"] or {}).get("reason"), sent(w, "close_market")), (True, "external", []))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w._trade("BUY", "LONG", 2.0)
    go(w, b, w.now + 40_000)
    pre = (b.av["book"]["LONG"]["qty"], stops(w))
    go(w, b, w.now + 2 * MIN)
    chk("部位比帳上多、連續 50 秒 → 以交易所為準接手:停損照原價換成新數量(先掛後撤),不停機",
        (pre, held(w), stops(w), b.av["halt"], b.said("已接手並重掛停損")), ((10.0, STOP20), (12.0, 0.0), [("LONG", "SELL", 20.0, 12.0)], None, 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w._trade("SELL", "LONG", 4.0)
    go(w, b, w.now + 40_000)
    w._trade("BUY", "LONG", 4.0)
    go(w, b, w.now + 3 * MIN)
    chk("部位讀數 50 秒內恢復 → 不處理", (held(w), stops(w), b.av["halt"]), ((10.0, 0.0), STOP20, None))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w.empty_pos = True
    go(w, b, w.now + 3 * MIN)
    w.empty_pos = False
    go(w, b, w.now + 2 * MIN)
    chk("部位讀數回空清單(不是數量 0 的列)→ 當成讀取失敗,不當成部位沒了:不停機、停損不動,並告警", (held(w), stops(w), b.av["halt"], b.said("部位讀不到")), ((10.0, 0.0), STOP20, None, 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    t0 = w.now
    w._trade("SELL", "LONG", 4.0)
    w.move(30.0, 1000); b.tick()
    w.fail["position"] = lambda: E503 if w.now < t0 + 62_000 else None
    go(w, b, t0 + 66_000)
    mid = (held(w), b.av["halt"], b.av["closing"], len(b.av["short_ms"]))
    w._trade("BUY", "LONG", 4.0)
    go(w, b, t0 + 4 * MIN)
    chk("部位讀取中間失敗過 → 計時重來(不能拿相隔很久的兩次讀數當成「連續 50 秒」)", (mid, held(w), b.av["halt"], stops(w)), (((6.0, 0.0), None, None, 1), (10.0, 0.0), None, STOP20))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    t0, w.algo_lag, w.child = w.now, 150_000, [0.4]
    w.fail["close"] = lambda: "HTTP 429 slow" if w.now < t0 + 170_000 else None
    w.move(19.9)
    go(w, b, t0 + 160_000)
    mid = (held(w), b.av["book"]["LONG"]["qty"], (b.av["closing"] or {}).get("reason"))
    go(w, b, t0 + 6 * MIN)
    chk("停損其實成交了一部分、但狀態晚到:先以部位讀數補記(4 張),晚到的成交不再扣一次 → 帳上一直是真的剩下的 6 張,平倉單都是 6 張",
        (mid, clean(w), sorted(set(c[2] for c in sent(w, "close_market"))), (b.av["halt"] or {}).get("reason")), (((6.0, 0.0), 6.0, "external"), True, ["6"], "external"))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w.lag = lambda: 45_000
    next_day(w, b, 0.5)
    w.lag = lambda: 0
    go(w, b, w.now + 3 * MIN)
    chk("部位讀數延遲 45 秒:加碼後不會因為舊讀數而重複下單或誤判", (held(w), len(sent(w, "place_market")), b.av["halt"], stops(w)),
        ((16.66, 0.0), 2, None, [("LONG", "SELL", stop_px(16.66, 30.0), 16.66)]))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.st = {"pos": {}}
    naked, t_end = 0, w.now + 3 * MIN
    while w.now < t_end:
        go(w, b, w.now + 5000)
        naked += not any(a["quantity"] >= 10.0 for a in w.algos.values())
    chk("狀態檔遺失、交易所上有部位與舊停損 → 50 秒後接手:自己的新停損掛上之後才撤舊的(中間沒有裸倉),推播",
        (held(w), len(w.algos), naked, b.av["book"]["LONG"], b.said("已接手並重掛停損"), [a["clientAlgoId"] in b.av["orders"] for a in w.algos.values()]),
        ((10.0, 0.0), 1, 0, {"qty": 10.0, "cost": 30.0}, 1, [True]))
    next_day(w, b, 0.0)
    chk("接手之後照常決策(目標歸零 → 平倉)", clean(w), True)
    w, b = decided(0.3)
    w.place_stop(S, "SELL", "5", "LONG", "3", "manual-1")
    w.place_stop(S, "BUY", "99", "SHORT", "3", "pt-someone-else")
    go(w, b, w.now + 2 * MIN)
    chk("SOXLUSDT 上不是自己的條件單一律撤掉,自己的停損留著", (stops(w), b.av["halt"]), (STOP20, None))
    w, b = start(0.0)
    w.place_stop(S, "SELL", "5", "LONG", "3", "manual-1")
    go(w, b, w.now + 2 * MIN)
    chk("空手、閒置時也清掉外來的條件單", (len(w.algos), held(w)), (0, (0.0, 0.0)))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w._trade("SELL", "SHORT", 3.0)
    go(w, b, w.now + 2 * MIN)
    chk("另一側冒出部位 → 50 秒後接手並補停損(兩邊各自有停損)", (held(w), len(w.algos), sorted(a["positionSide"] for a in w.algos.values())), ((10.0, 3.0), 2, ["LONG", "SHORT"]))
    next_day(w, b, 0.3)
    chk("決策時兩側都有部位 → 把和目標相反的一側平掉", (held(w), stops(w)), ((10.0, 0.0), STOP20))
    w, b = decided(0.3)
    st, msgs = b.ctx.st, []

    class Rx:
        def _req(self, m, p, q):
            return [r for r in w._req(m, p, {"symbol": S}) if float(r["positionAmt"])]

        def open_algos(self, sym):
            return w.open_algos(sym)

        def cancel_algo(self, aid):
            w.cancel_algo(aid)
    _dp, lt.discord_push = lt.discord_push, (lambda wh, m: msgs.append(m))
    g0 = {**GUARDS, "startup_reconcile": True, "reconcile_cancel_orphan_algos": True}
    for specs in ([], [{"symbol": S}]):
        chk(f"開機對帳:自己的部位不報未追蹤、自己的停損不報孤兒也不被撤(SOXL lane {len(specs)} 條)",
            (lt._startup_reconcile(Rx(), st, specs, g0, "real", lambda e: None, "")["clean"], stops(w), msgs), (True, STOP20, []))
    chk("開機對帳:沒用這個模組的人看到的是未追蹤倉(原本的行為不變)",
        lt._startup_reconcile(Rx(), {"pos": {}}, [], {**g0, "soxl_avg": False}, "real", lambda e: None, "")["untracked_positions"], [{"symbol": S, "positionSide": "LONG", "qty": 10.0}])
    msgs.clear()
    w._trade("SELL", "LONG", 10.0)
    rec = lt._startup_reconcile(Rx(), st, [{"symbol": S}], g0, "real", lambda e: None, "")
    chk("開機對帳:停機期間部位被平掉、自己的停損還掛著 → 不被當成孤兒撤掉(交給模組第一輪處理)", (rec["orphan_algos"], stops(w)), ([], STOP20))
    lt.discord_push = _dp
    chk("風控視野:部位算進 bot 的帳(lane 風控、日虧損斷路器看得到)", lt._ls_pos_view(decided(0.3)[1].ctx.st),
        {"SOXL_AVG:LONG": {"symbol": S, "ps": "LONG", "dir": 1, "qty": 10.0, "entry": 30.0, "notional": 300.0}})
    w, b = decided(0.3)
    w.tids = True
    next_day(w, b, 0.2, px=33.0)
    go(w, b, w.now + 3 * MIN)
    sb = b.ctx.st["stats"]["SOXL_AVG"]
    near("記帳:33 賣掉 3.94 張(成本 30)→ 已實現 = 3.94 × 3 − 兩邊手續費;記到計分板 SOXL_AVG", [b.av["cum_pnl"], sb["realized"], sb["closed"], sb["wins"]],
         [3.94 * 3 - 0.0005 * (10 * 30 + 3.94 * 33), 3.94 * 3 - 0.0005 * (10 * 30 + 3.94 * 33), 1, 1], 1e-9)
    w.funding.append({"fundingTime": w.now + 1000, "fundingRate": "0.0005", "markPrice": "33.0"})
    b.ctx.guards["bot_daily_loss_limit_usdt"], b.ctx.st["bot_day"] = 500.0, {"key": G.day_key(), "realized": 0.0, "unreal_open": 0.0}
    next_day(w, b, 0.0, px=27.0)
    mid = b.ctx.st["bot_day"]["realized"]
    go(w, b, w.now + 3 * MIN)
    est = 6.06 * (27.0 - 30.0) - 0.0005 * 6.06 * 27.0
    near("記帳:bot 日虧損的帳先記估計值,對帳後補上差額(這一筆的差額 = 資金費)", [mid, b.ctx.st["bot_day"]["realized"]], [est, est - 6.06 * 33 * 0.0005], 1e-9)
    near("記帳:全部平倉後,累計損益 = 交易所成交現金流 − 手續費 + 資金費(真值)", [b.av["cum_pnl"], b.av["n_closed"], b.ctx.st["stats"]["SOXL_AVG"]["funding"]],
         [w.truth(), 2, -6.06 * 33 * 0.0005], 1e-9)
    chk("記帳:每筆結算先記待對帳、60 秒後換成真值", (b.stats, [c["src"] for c in b.av["closed"]], b.said("對帳完成")), (["pending", "final_from_pending"] * 2, ["trades"] * 2, 2))
    w, b = decided(0.3)
    next_day(w, b, 0.6, px=36.0)
    cost = (10 * 30.0 + 6.66 * 36.0) / 16.66
    near("記帳:加碼後帳上成本 = 平均成本", [b.av["book"]["LONG"]["qty"], b.av["book"]["LONG"]["cost"], lt._ls_pos_view(b.ctx.st)["SOXL_AVG:LONG"]["entry"]], [16.66, cost, cost], 1e-9)
    next_day(w, b, 0.3, px=36.0)
    go(w, b, w.now + 3 * MIN)
    near("記帳:加碼後再減倉 → 已實現損益用平均成本算(不是用最後一次的成交價)", [held(w)[0], b.av["closed"][0]["gross"], b.av["cum_pnl"]],
         [8.33, 8.33 * (36.0 - cost), 8.33 * (36.0 - cost) - 0.0005 * (300 + 6.66 * 36 + 8.33 * 36)], 1e-9)
    w, b = decided(0.3)
    w.fail["bot_day"] = lambda: "bookkeeping boom"
    next_day(w, b, 0.2, px=33.0)
    chk("記帳本身出錯(日虧損帳寫不進去)→ 部位管理照常:減倉完成、停損換好、當天算決策完成",
        (held(w), [s[3] for s in stops(w)], b.av["last_ok"], b.av["plan"]), ((6.06, 0.0), [6.06], "2026-12-17", None))
    w, b = decided(0.3)
    w.trades_on = lambda r: False
    next_day(w, b, 0.0, px=33.0)
    go(w, b, w.now + 10 * MIN)
    pre = (b.av["n_closed"], list(b.stats))
    w.now += 24 * 3_600_000
    go(w, b, w.now + 11 * MIN, cap=600)
    near("記帳:24 小時都對不到成交紀錄 → 用估計值結帳並告警", [b.av["cum_pnl"], b.av["n_closed"], b.said("用估計值記帳")], [30.0 - 0.0005 * (300 + 330), 1, 1], 1e-9)
    chk("記帳:對不到之前不入帳,放棄時記成 unknown", (pre, b.stats), ((0, ["pending"]), ["pending", "unknown"]))
    w, b = decided(0.3)
    w.fee_asset = "BNB"
    next_day(w, b, 0.0, px=33.0)
    go(w, b, w.now + 3 * MIN)
    near("記帳:手續費用 BNB 付 → 用現價換算成 USDT", b.av["cum_pnl"], w.truth(), 1e-9)
    w, b = decided(0.3)
    w.fail["trades"] = lambda: E503
    b.ctx.guards["bot_daily_loss_limit_usdt"] = 50.0
    next_day(w, b, 0.0, px=33.0)
    chk("記帳失敗(成交紀錄讀不到)不影響部位管理;估計值先進 bot 日虧損斷路器", (clean(w), b.av["last_ok"], round(b.ctx.st["bot_day"]["realized"], 6)), (True, "2026-12-17", round(30.0 - 0.0005 * 630, 6)))

if section("就緒"):
    def waits(setup, fix, word):
        w, b = start(0.3)
        setup(w, b)
        go(w, b, TT + 90_000)
        pre = (held(w), sent(w, "place_market"), b.said("還不能決策:" + word), b.av["last_ok"])
        fix(w, b)
        go(w, b, TT + 4 * MIN)
        return pre, held(w), b.av["last_ok"]
    OKAY = (((0.0, 0.0), [], 1, None), (10.0, 0.0), "2026-12-16")
    chk("永續現價的時間戳超過 60 秒 → 不交易、推播一次;恢復後視窗內補做", waits(lambda w, b: setattr(w, "px_age", 61_000), lambda w, b: setattr(w, "px_age", 0), "永續現價太舊"), OKAY)
    chk("永續現價讀不到 → 不交易;恢復後補做", waits(lambda w, b: w.fail.update(ticker=lambda: E503), lambda w, b: w.fail.pop("ticker"), "永續現價讀不到"), OKAY)
    chk("帳戶權益讀不到 → 不交易;恢復後補做", waits(lambda w, b: w.fail.update(equity=lambda: E503), lambda w, b: w.fail.pop("equity"), "帳戶權益讀不到"), OKAY)
    chk("部位讀不到 → 不交易;恢復後補做", waits(lambda w, b: w.fail.update(position=lambda: E503), lambda w, b: w.fail.pop("position"), "部位讀數還沒穩定"), OKAY)
    chk("Yahoo 抓不到 → 不交易;恢復後補做", waits(lambda w, b: w.fail.update(yahoo=lambda: "HTTP 429 Too Many Requests"), lambda w, b: w.fail.pop("yahoo"), "Yahoo 日線抓不到"), OKAY)
    chk("Yahoo 沒有今天那一列(臨時休市 / 落後)→ 不交易", waits(lambda w, b: setattr(w, "today_row", False), lambda w, b: setattr(w, "today_row", True), "Yahoo 沒有今天的 SOXX"), OKAY)
    chk("Yahoo 最新價與永續推估差 5%(分割 / 報價錯)→ 不交易並告警", waits(lambda w, b: setattr(w, "skew", 0.05), lambda w, b: setattr(w, "skew", 0.0), "Yahoo 的 SOXX 最新價與永續推估值差太多"), OKAY)
    drop = {"SOXX": lambda rows: rows[:-2] + rows[-1:], "SOXL": lambda rows: rows[:-2], "%5EVIX": lambda rows: rows[:-1]}
    for k, word in (("SOXX", "SOXX 日線還沒更新到前一個交易日"), ("SOXL", "SOXL 日線還沒更新到前一個交易日"), ("%5EVIX", "VIX 日線還沒更新到前一個交易日")):
        chk(f"{word} → 不交易;補上後視窗內照做", waits(lambda w, b, k=k: setattr(w, "yf_edit", lambda t, rows: drop[k](rows) if t == k else rows),
                                         lambda w, b: setattr(w, "yf_edit", None), word), OKAY)
    chk("Yahoo 回傳格式不對 → 當成抓不到(不交易)", waits(lambda w, b: setattr(w, "yahoo", lambda *a: {"chart": {"result": None, "error": {"code": "Not Found"}}}),
                                         lambda w, b: w.__dict__.pop("yahoo"), "Yahoo 日線抓不到"), OKAY)
    w, b = start(1.3)
    go(w, b, TT + 90_000)
    chk("算出來的目標部位超過 ±1.25(31 年歷史最大 0.81)→ 當成資料錯誤,不交易", (held(w), b.said("超出合理範圍"), b.av["last_ok"]), ((0.0, 0.0), 1, None))
    A.advice = lambda x, vix: {}["boom"]
    w, b = start(0.3, fake=False)
    A.advice = lambda x, vix: {}["boom"]
    go(w, b, TT + 90_000)
    chk("訊號計算丟出沒預期的錯誤 → 不交易、推播一次、視窗內重試", (held(w), b.said("計算時出錯"), b.av["last_ok"]), ((0.0, 0.0), 1, None))
    w, b = start(0.3, fake=False)
    go(w, b, TT + 5000)
    v = REAL_ADVICE(*A.frame({k: A.yahoo_rows(w.yahoo(u, 0, 0)) for k, u in A.YF_SOURCES}, "2026-12-16", "2026-12-15", 30.0, False)[:2])
    near("整條路(假 Yahoo → 解析 → 今天那一列 → 真的訊號 → 下單):目標 = 訊號函式算出來的值,數量 = 目標 × 權益 ÷ 價",
         [b.av["last"]["w"], held(w)[0] + held(w)[1]], [v["target"], math.floor(abs(v["target"]) * 1000 / 30 / 0.01 + 1e-9) * 0.01], 1e-9)
    w, b = start(0.3, now=TT - 20 * MIN)
    w.fail["yahoo"] = lambda: "HTTP 503" if w.now < TT - 5 * MIN else None
    go(w, b, TT - 6 * MIN)
    n1 = w.yf_n
    go(w, b, TT + 5000)
    chk("Yahoo:T − 15 分鐘起抓不到就每輪重試(間隔 ≥ 20 秒,連續失敗 5 次後放慢到 60 秒),抓到後 T 照常決策", (6 <= n1 <= 12, held(w)), (True, (10.0, 0.0)))
    w, b = start(0.3, now=TT - 20 * MIN)
    go(w, b, TT - 3 * MIN)
    w.fail["yahoo"] = lambda: "HTTP 503"
    go(w, b, TT + 5000)
    chk("Yahoo:T − 2 分鐘那次更新失敗 → T 用 T − 15 分鐘抓到的那份(20 分鐘內)照常決策", (held(w), b.av["last_ok"]), ((10.0, 0.0), "2026-12-16"))
    w, b = start(0.3, now=TT - 20 * MIN)
    w.fail["position"] = lambda: E503 if w.now < CLOSE + 3 * MIN else None
    w.fail["yahoo"] = lambda: "HTTP 503" if w.now >= CLOSE else None
    go(w, b, CLOSE + 10 * MIN)
    chk("收盤 + 2 分鐘後 Yahoo 抓不到官方收盤 → 不拿收盤前抓的那份充數,不交易", (held(w), b.said("Yahoo 日線抓不到"), b.av["last_ok"]), ((0.0, 0.0), 1, None))
    w, b = start(0.3, now=TT - 20 * MIN)
    go(w, b, TT - 2 * MIN - 2000)
    w.fail["yahoo"], w.fail["position"], n0 = (lambda: "HTTP 503"), (lambda: E503), w.yf_n
    for _ in range(120):
        w.move(30.0, 2000); b.tick()
    chk("Yahoo 抓不到時不連續猛打:重試間隔 ≥ 20 秒,連續失敗 5 次後 60 秒(4 分鐘內 6 ~ 8 次)", (6 <= w.yf_n - n0 <= 8, held(w)), (True, (0.0, 0.0)))
    w, b = start(0.3, now=TT - 20 * MIN)
    w.fail["position"] = lambda: E503 if w.now < CLOSE + 3 * MIN else None
    go(w, b, CLOSE + 4 * MIN)
    chk("收盤 + 2 分鐘後才輪到決策 → 重抓一次 Yahoo 拿官方收盤", (held(w), b.av["last"]["sig"]["official"], A._YF["ms"] >= CLOSE + 2 * MIN), ((10.0, 0.0), True, True))

E1008 = 'HTTP 503 POST /fapi/v1/order -> {"code":-1008,"msg":"Server is currently overloaded with other requests. Please try again in a few minutes."}'
E4131 = 'HTTP 400 POST /fapi/v1/order -> {"code":-4131,"msg":"The counterparty\'s best price does not meet the PERCENT_PRICE filter limit."}'
E1021 = 'HTTP 400 POST /fapi/v1/order -> {"code":-1021,"msg":"Timestamp for this request is outside of the recvWindow."}'
E4131 = 'HTTP 400 POST /fapi/v1/order -> {"code":-4131,"msg":"The counterparty\'s best price does not meet the PERCENT_PRICE filter limit."}'
E2022 = 'HTTP 400 POST /fapi/v1/order -> {"code":-2022,"msg":"ReduceOnly Order is rejected."}'
E2015 = 'HTTP 401 POST /fapi/v1/order -> {"code":-2015,"msg":"Invalid API-key, IP, or permissions for action, request ip: 203.0.113.7"}'


def day2_at(target, before_ms=1000):
    w, b = decided(0.3)
    go(w, b, CLOSE + 3 * MIN)
    w.close_day()
    TARGET[0] = target
    go(w, b, D2["close_ms"] - 60_000 - before_ms)
    return w, b


T2 = D2["close_ms"] - 60_000
if section("修正"):
    for name, bad in (("空物件", lambda r: {}), ("空清單", lambda r: []), ("欄位都是 null", lambda r: {k: None for k in r}),
                      ("少了成交量", lambda r: {k: v for k, v in r.items() if k != "executedQty"}), ("成交量比送出的多", lambda r: {**r, "executedQty": "99"}),
                      ("L-a 狀態 FILLED 但成交量 0", lambda r: {**r, "executedQty": "0", "avgPrice": "0"}), ("L-a 狀態 FILLED 但成交量比送出的少", lambda r: {**r, "executedQty": "4"}),
                      ("X14 單號是 0", lambda r: {**r, "orderId": 0}), ("X14 單號不是整數", lambda r: {**r, "orderId": 12.5}),
                      ("狀態說失效、成交量與均價是 null", lambda r: {**r, "status": "EXPIRED", "executedQty": None, "avgPrice": None})):
        w, b = start(0.3)
        w.ord_edit = bad
        go(w, b, TT + 50_000)
        mid = (held(w), b.av["last_ok"])
        go(w, b, TT + 3 * MIN)
        chk(f"F1a 訂單查詢回 200 但內容壞掉({name})→ 當成查詢失敗(不是每輪出錯卡住):60 秒後以部位讀數認定成交、掛停損、完成當天決策(不是當成「沒成交」再走接手)",
            (mid, held(w), stops(w), b.av["last_ok"], len(sent(w, "place_market")), [e["where"] for e in b.events if e["type"] == "error" and e.get("where") == "_manage"],
             b.said("成交紀錄對得上") + b.said("讀數連續 5 分鐘都一樣")),
            (((10.0, 0.0), None), (10.0, 0.0), STOP20, "2026-12-16", 1, [], 0))
    for name, bad in (("空物件", lambda r: {}), ("狀態是 null", lambda r: {**r, "algoStatus": None}), ("空清單", lambda r: [])):
        w, b = start(0.3)
        w.algo_edit = bad
        go(w, b, TT + 10 * MIN)
        chk(f"F1a 條件單查詢內容壞掉({name})→ 改看掛單清單確認停損還掛著;不重複掛、不誤判成掛不上",
            (held(w), stops(w), b.av["last_ok"], len(sent(w, "place_stop")), b.av["halt"]), ((10.0, 0.0), STOP20, "2026-12-16", 1, None))
    w, b = start(0.3)
    w.algo_edit, w.fail["algos"] = (lambda r: {}), (lambda: E503)
    go(w, b, TT + 10 * MIN)
    mid = (held(w), (b.av["closing"] or {}).get("reason"), b.av["halt"])
    w.fail.pop("algos")
    go(w, b, TT + 12 * MIN)
    chk("F1a 條件單查詢與掛單清單都壞掉(完全無法確認停損)→ 掛 3 次都確認不了就市價平倉(偏安全);清單讀得到、確認沒有殘留的單之後才宣告停機",
        (mid, clean(w), (b.av["halt"] or {}).get("reason")), (((0.0, 0.0), "no_stop", None), True, "no_stop"))
    nullrow = lambda r: [{**x, "positionAmt": None} for x in r]
    for name, mk in (("逾時", lambda w: w.fail.update(position=lambda: "timed out" if sent(w, "place_market") and w.now < TT + 30 * MIN else None)),
                     ("503", lambda w: w.fail.update(position=lambda: E503 if sent(w, "place_market") and w.now < TT + 30 * MIN else None)),
                     ("-1021", lambda w: w.fail.update(position=lambda: E1021 if sent(w, "place_market") and w.now < TT + 30 * MIN else None)),
                     ("回空清單", lambda w: setattr(w, "pos_edit", lambda r: [] if sent(w, "place_market") and w.now < TT + 30 * MIN else r)),
                     ("數量是 null", lambda w: setattr(w, "pos_edit", lambda r: nullrow(r) if sent(w, "place_market") and w.now < TT + 30 * MIN else r))):
        w, b = start(0.3)
        mk(w)
        go(w, b, TT + 300)
        mid = (held(w), stops(w), b.av["last_ok"])
        go(w, b, TT + 20 * MIN)
        mid2 = (stops(w), b.av["halt"], b.said("部位讀不到") >= 1, [c[0] for c in w.calls if c[0] in ("cancel", "close_market")])
        go(w, b, TT + 40 * MIN)
        chk(f"F1b 開倉單送出後部位讀不到({name},30 分鐘)→ 查單與掛停損照常:同一輪就掛上停損、完成決策;恢復後一切照舊",
            (mid, mid2, held(w), stops(w), b.av["halt"]), (((10.0, 0.0), STOP20, "2026-12-16"), (STOP20, None, True, []), (10.0, 0.0), STOP20, None))
    w, b = start(0.3)
    w.child = [0.4]
    w.fail["position"] = lambda: "timed out" if sent(w, "place_market") and w.now < TT + 5 * MIN else None
    go(w, b, TT + 4 * MIN)
    mid = (held(w), stops(w), len(sent(w, "place_market")), b.av["last_ok"])
    go(w, b, TT + 7 * MIN)
    chk("F1b 開倉只成交一部分、接著部位讀不到 → 不補送市價單,但已經成交的 4 張先掛上停損;讀得到之後補送、換成全數量的停損",
        (mid, held(w), stops(w), len(sent(w, "place_market")), b.av["last_ok"]),
        (((4.0, 0.0), [("LONG", "SELL", stop_px(4.0, 30.0), 4.0)], 1, None), (10.0, 0.0), STOP20, 2, "2026-12-16"))
    w, b = start(0.3)
    slow = lambda: (setattr(w, "now", w.now + 20_000), "timed out")[1] if sent(w, "place_market") and w.now < TT + 5 * MIN else None
    w.fail["position"] = slow
    go(w, b, TT + 6 * MIN)
    chk("F1b 部位端點很慢(每次卡 20 秒才失敗)→ 開倉成交後先查單、掛停損,再去讀部位(停損不用等那 20 秒)",
        ([t - TT for t, n in w.log if n == "place_stop"][0] < 2000, held(w), stops(w), b.av["last_ok"]), (True, (10.0, 0.0), STOP20, "2026-12-16"))
    w, b = start(0.3)
    w.fail["position"] = lambda: "timed out" if sent(w, "place_market") and w.now < TT + 3 * MIN else None
    w.fail["open_after"], w.fail["query"] = [ERESET], (lambda: E503 if w.now < TT + 5 * MIN else None)
    go(w, b, TT + 170_000)
    mid = (len(sent(w, "place_market")), stops(w), [e["where"] for e in b.events if e["type"] == "error" and e.get("where") == "_manage"])
    go(w, b, TT + 6 * MIN)
    chk("F1b 開倉單結果不明、查單與部位讀數同時都壞 → 兩個都等(不出錯、不重送);部位讀得到之後以部位認定、掛停損",
        (mid, held(w), len(sent(w, "place_market")), stops(w), b.av["book"]["LONG"]["qty"]), ((1, [], []), (10.0, 0.0), 1, STOP20, 10.0))
    got = []
    for cool in (10_000, 45_000, 90_000):
        w, b = start(0.3)
        w.teapot("query", cool, TT + 30 * MIN)
        go(w, b, TT + 6 * MIN)
        t_stop = [t - TT for t, n in w.log if n == "place_stop"]
        got.append((held(w), len(sent(w, "place_market")), stops(w), bool(t_stop) and t_stop[0] <= 60_000 + 2 * cool + 15_000, b.av["halt"], b.said("停損掛不上")))
    chk("F1b 訂單查詢一直回 418(每次都讓 rate-gate 冷卻 10 / 45 / 90 秒)→ 冷卻一結束先讀部位(不被查單搶走),60 秒後以部位認定、掛上停損;"
        "冷卻中不送停損單、不算掛不上", got, [((10.0, 0.0), 1, STOP20, True, None, 0)] * 3)
    w, b = day2_at(0.5)
    w.fail["algo_query"] = lambda: (setattr(w, "now", w.now + 40_000), "HTTP 429 slow")[1] if T2 - 1000 < w.now < T2 + 10 * MIN else None
    go(w, b, T2 + 15 * MIN)
    t_op, t_sl = [t for t, n in w.log if n == "place_market" and t >= T2 - 1000], [t for t, n in w.log if n == "place_stop" and t >= T2 - 1000]
    chk("F1b 加碼成交後先查市價單、馬上掛新停損,再去查(被限速卡住的)舊停損單 → 新停損不會被拖 40 秒",
        (held(w), len(t_op), bool(t_sl) and t_sl[0] - t_op[0] < 5000, [s[3] for s in stops(w)], b.av["halt"]), ((16.66, 0.0), 1, True, [16.66], None))
    w, b = start(0.3)
    seen = []
    w.fail["query"] = lambda: (seen.append(w.now), E503)[1] if w.now < TT + 40_000 else None
    go(w, b, TT + 30_000)
    per_tick = sorted(set(seen.count(t) for t in set(seen)))
    go(w, b, TT + 3 * MIN)
    chk("訂單查詢失敗時,同一輪不查第二次(先查單、再讀部位的那一輪;限速時每次查詢都會卡住好幾秒)", (per_tick, held(w), stops(w), len(sent(w, "place_market"))), ([1], (10.0, 0.0), STOP20, 1))
    got = []
    for err in ("HTTP 429 slow", E503):
        w, b = decided(0.3)
        go(w, b, CLOSE + 30 * MIN)
        n = [0]
        w.fail["trades"] = lambda: (n.__setitem__(0, n[0] + 1), err)[1]
        w.pos_edit = lambda r: [{**x, "positionAmt": "4"} if x["positionSide"] == "LONG" else x for x in r]
        go(w, b, w.now + 4 * MIN + 30_000)
        got.append(n[0])
    w, b = decided(0.3)
    go(w, b, CLOSE + 30 * MIN)
    seq = ["HTTP 429 slow", None, "HTTP 429 slow"]
    w.fail["trades"] = lambda: seq.pop(0) if seq else None
    w.pos_edit = lambda r: [{**x, "positionAmt": "4"} if x["positionSide"] == "LONG" else x for x in r]
    t0 = w.now
    while seq and w.now < t0 + 6 * MIN:
        go(w, b, w.now + 5000)
    chk("成交紀錄查到一次之後,退避的次數歸零(下一次被限速從 20 秒重新算起,不會越隔越久)", (seq, b.av["trades_bad"]["n"]), ([], 1))
    chk("成交紀錄查詢一直被限速(429 / 418)→ 間隔每次加倍(20、40、80… 秒);一般的失敗(5xx、逾時)照常每 20 秒再查(4 分半鐘內:3 ~ 4 次 / 6 次以上)",
        (3 <= got[0] <= 4, got[1] >= 6), (True, True))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w2, b2 = start(0.0)
    go(w2, b2, TT - 15 * MIN)
    chk("有部位時最慢 60 秒跑一輪(主迴圈間隔設成 300 秒也一樣);空手、沒有掛單時照主迴圈的間隔",
        (A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 300), A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 30), A.next_wake_s(b2.ctx.st, b2.ctx.guards, "real", w2.now, 300)),
        (60.0, 30.0, 300.0))
    w, b = start(0.0)
    w.fail["position"] = lambda: E503
    go(w, b, TT - 15 * MIN)
    mid = (b.av["urgent"], b.av["near"], A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 60))
    w.fail.pop("position")
    go(w, b, TT - 12 * MIN)
    w.fail["position"] = lambda: E503
    go(w, b, TT - 10 * MIN)
    chk("剛啟用(或狀態檔遺失)還沒讀到過部位 → 讀不到就 15 秒後再讀;確認過空手、沒有掛單之後讀不到 → 不加快輪詢、不推播",
        (mid, b.av["urgent"], b.av["near"], b.said("部位讀不到")), ((False, True, 15.0), False, False, 0))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.st, t0 = {"pos": {}}, w.now
    w.fail["equity"] = lambda: E503 if w.now < t0 + 3 * MIN else None
    go(w, b, t0 + 2 * MIN)
    mid = (b.av["book"]["LONG"]["qty"], b.av["urgent"], A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 60), b.said("暫時算不出停損價"))
    go(w, b, t0 + 4 * MIN)
    chk("接手沒紀錄的部位時權益讀不到 → 先不接手、5 秒一輪重試(不是等 60 秒)、告警;讀得到就接手並掛上自己的停損",
        (mid, b.av["book"]["LONG"]["qty"], [s[3] for s in stops(w)], b.said("已接手並重掛停損")), ((0.0, True, 5.0, 1), 10.0, [10.0], 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.st = {"pos": {}}
    go(w, b, w.now + 20_000)
    mid = (b.av["book"]["LONG"]["qty"], bool(A.holding(b.ctx.st)))
    b.ctx.guards["soxl_avg"] = False
    go(w, b, w.now + 8 * MIN)
    chk("狀態檔遺失後才剛發現沒紀錄的部位(還在核對)就關旗標 → 照樣接手、平掉、撤單,不會把部位留在交易所上",
        (mid, clean(w), bool(A.holding(b.ctx.st)), b.said("已全部平倉")), ((0.0, True), True, False, 1))
    w, b = decided(0.3)
    RP = lambda edit=None, **kw: (setattr(w, "pos_edit", edit), [setattr(b.ctx, k, v) for k, v in kw.items()],
                                  _raises(lambda: A._read_positions(b.ctx)) or A._read_positions(b.ctx))[2]
    chk("F3 部位讀數:正常 → 兩邊的(數量, 均價)", RP(), {"LONG": (10.0, 30.0), "SHORT": (0.0, 0.0)})
    chk("F3 部位讀數:少了 positionSide、數量是 null / 空字串、少一邊、不是清單、正負號和方向不符、不是這個標的 → 都算讀取失敗(不當成 0)",
        [str(RP(e))[:12] for e in (lambda r: [{k: v for k, v in x.items() if k != "positionSide"} for x in r], nullrow,
                                   lambda r: [{**x, "positionAmt": ""} for x in r], lambda r: [x for x in r if x["positionSide"] != "SHORT"],
                                   lambda r: {"rows": r}, lambda r: [1, 2], lambda r: [{**x, "positionAmt": "-" + x["positionAmt"].lstrip("-")} if x["positionSide"] == "LONG" else x for x in r],
                                   lambda r: [{**x, "symbol": "BTCUSDT"} for x in r], lambda r: [{**x, "entryPrice": None} for x in r], lambda r: r + [r[-1]],
                                   lambda r: [{**x, "positionAmt": "inf"} if x["positionSide"] == "LONG" else x for x in r])],
        ["RuntimeError", "ValueError:", "ValueError:", "RuntimeError", "RuntimeError", "RuntimeError", "RuntimeError", "RuntimeError", "ValueError:", "RuntimeError", "ValueError:"])
    chk("F3 部位讀數:數量 / 均價是 null → ValueError;單向持倉帳戶(只有 BOTH、數量 0)→ 兩邊都是零;BOTH 有數量 → 失敗",
        [str(RP(nullrow))[:11], RP(lambda r: [x for x in r if x["positionSide"] == "BOTH"], hedge=False),
         str(RP(lambda r: [{**x, "positionAmt": "3"} if x["positionSide"] == "BOTH" else x for x in r], hedge=True))[:12]],
        ["ValueError:", {"LONG": (0.0, 0.0), "SHORT": (0.0, 0.0)}, "RuntimeError"])
    chk("X12 雙向持倉的帳戶只回 BOTH 一列(少了 LONG、SHORT)→ 讀取失敗,不當成空手",
        str(RP(lambda r: [x for x in r if x["positionSide"] == "BOTH"], hedge=True))[:12], "RuntimeError")
    zero = lambda r: [{**x, "positionAmt": "0", "entryPrice": "0"} for x in r]
    w, b = decided(0.3)
    go(w, b, CLOSE + 30 * MIN)
    w.pos_edit = zero
    go(w, b, w.now + 4 * MIN)
    mid = (stops(w), b.av["halt"], b.av["closing"], b.av["book"]["LONG"]["qty"], b.said("先不進場、帳與停損都不動"), sent(w, "close_market"))
    w.pos_edit = None
    go(w, b, w.now + 3 * MIN)
    chk("F3 讀數說部位沒了、成交紀錄裡沒有平倉 → 4 分鐘內帳與停損都不動、不停機、告警一次;讀數恢復就沒事",
        (mid, held(w), stops(w), b.av["halt"], b.av["susp"]), ((STOP20, None, None, 10.0, 1, []), (10.0, 0.0), STOP20, None, {}))
    got, slow = [], []
    for wrong in (zero, lambda r: [{**x, "positionAmt": "5"} if x["positionSide"] == "LONG" else x for x in r]):
        w, b = decided(0.3)
        go(w, b, CLOSE + 30 * MIN)
        w.pos_edit, n_tr = wrong, []
        w.fail["trades"] = lambda: n_tr.append(w.now)
        go(w, b, w.now + 40 * MIN)
        mid = (stops(w), b.av["halt"], b.av["closing"], b.av["book"]["LONG"]["qty"], sent(w, "close_market"), sent(w, "cancel"),
               b.said("光靠讀數不改帳"), b.said("成交紀錄裡沒有對應的平倉") >= 2)
        slow.append((30 <= len(n_tr) <= 60, A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 60)))
        w.pos_edit = None
        go(w, b, w.now + 3 * MIN)
        got.append((mid, held(w), stops(w), b.av["halt"], b.av["susp"], b.said("已確認空手"), b.said("已改以交易所的部位為準")))
    chk("M1 部位讀數格式正確但數值錯(說沒有部位 / 只剩一半)40 分鐘、成交紀錄裡沒有平倉 → 帳與停損都不動、不停機、不說空手,只告警(之後 10 分鐘一次);讀數恢復就照常",
        got, [((STOP20, None, None, 10.0, [], [], 1, True), (10.0, 0.0), STOP20, None, {}, 0, 0)] * 2)
    chk("M1 讀數可疑拖超過 5 分鐘之後放慢:60 秒一輪、成交紀錄每分鐘查一次(40 分鐘約 48 次;不放慢是 110 次以上)", slow, [(True, 60.0)] * 2)
    w, b = decided(0.3)
    go(w, b, CLOSE + 30 * MIN)
    w.pos_edit, n_tr = zero, []
    go(w, b, w.now + 8 * MIN)
    w.fail["trades"] = lambda: n_tr.append(w.now)
    go(w, b, w.now + 10 * MIN, px=20.4)
    chk("M1 讀數可疑拖超過 5 分鐘之後,就算別的原因讓輪詢變快(現價接近停損價 → 15 秒一輪),成交紀錄還是每分鐘只查一次",
        (8 <= len(n_tr) <= 12, A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 60)), (True, 15.0))
    w, b = decided(0.3)
    go(w, b, CLOSE + 30 * MIN)
    w._trade("SELL", "LONG", 4.0)
    w.fail["trades"] = lambda: E503
    go(w, b, w.now + 3 * MIN)
    b.ctx.guards["soxl_avg"], t0 = False, w.now
    w.fail["position"] = lambda: E503 if w.now < t0 + 2 * MIN else None
    go(w, b, t0 + 100_000)
    mid = (held(w), len(w.algos), b.av["book"]["LONG"]["qty"], b.said("視為交易所端已經平掉"), len([1 for t, n in w.log if n == "close_market" and t >= t0]) >= 2)
    go(w, b, t0 + 5 * MIN)
    chk("H1 平倉單被 -2022 拒絕、但部位讀不到(不知道是不是真的沒部位)→ 不銷帳、停損留著、20 秒後再試;讀得到之後先平掉真的 6 張,剩下的才銷帳",
        (mid, clean(w), [c[2] for c in sent(w, "close_market") if c[2] == "6"], b.said("視為交易所端已經平掉")), (((6.0, 0.0), 1, 10.0, 0, True), True, ["6"], 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 30 * MIN)
    w._trade("SELL", "LONG", 10.0)
    go(w, b, w.now + 60_000)
    mid = (len(w.algos), b.av["halt"])
    go(w, b, w.now + 60_000)
    chk("F3 真的被交易所端平掉(成交紀錄對得上)→ 看到後連續 50 秒就確認(不用等 5 分鐘):撤停損、停機、推播空手", mid, (1, None))
    chk("F3 真的被交易所端平掉(成交紀錄對得上)→ 2 分鐘內確認完:撤停損、停機、推播空手",
        (clean(w), (b.av["halt"] or {}).get("reason"), b.said("成交紀錄對得上"), b.said("已確認空手")), (True, "external", 1, 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 30 * MIN)
    w._trade("SELL", "LONG", 10.0)
    t0 = w.now
    w.fail["trades"] = lambda: E503 if w.now < t0 + 20 * MIN else None
    go(w, b, t0 + 19 * MIN)
    mid = (b.av["halt"], b.av["closing"], len(w.algos), b.av["book"]["LONG"]["qty"])
    go(w, b, t0 + 23 * MIN)
    chk("M1 真的被平掉、但成交紀錄查不到 → 維持原狀(停損留著、不停機、繼續重試);查得到成交紀錄之後才改帳、撤停損、停機",
        (mid, clean(w), (b.av["halt"] or {}).get("reason"), b.said("成交紀錄對得上")), ((None, None, 1, 10.0), True, "external", 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 30 * MIN)
    w._trade("SELL", "LONG", 10.0)
    w.fail["trades"] = lambda: E503
    go(w, b, w.now + 10 * MIN)
    b.ctx.guards["soxl_avg"], t0 = False, w.now
    go(w, b, t0 + 3 * MIN)
    chk("M1 + 關旗標:帳上有、交易所其實已經沒有部位(成交紀錄查不到)→ 平倉單被 -2022 拒絕、讀數也是 0 → 銷帳收工並停機,不會一直送注定被拒的平倉單",
        (clean(w), bool(A.holding(b.ctx.st)), len([1 for t, n in w.log if n == "close_market" and t >= t0]), (b.av["halt"] or {}).get("reason"), b.said("視為交易所端已經平掉")),
        (True, False, 1, "external", 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 30 * MIN)
    w.pos_edit = lambda r: [{**x, "positionAmt": "20"} if x["positionSide"] == "LONG" else x for x in r]
    go(w, b, w.now + 7 * MIN)
    mid = (b.av["book"]["LONG"]["qty"], [s[3] for s in stops(w)])
    w.pos_edit = None
    go(w, b, w.now + 10 * MIN)
    mid2 = (b.av["book"]["LONG"]["qty"], b.av["halt"], b.av["closing"], held(w), [s[3] for s in stops(w)])
    b.ctx.guards["soxl_avg"] = False
    go(w, b, w.now + 3 * MIN)
    chk("M1 讀數曾經多報(接手了不存在的 10 張)→ 讀數恢復後帳上比交易所多:不改帳、不停機、不動真的部位與停損;關旗標 → 平掉真的 10 張、多出來的銷帳,收得乾淨",
        (mid, mid2, clean(w), bool(A.holding(b.ctx.st))), ((20.0, [20.0]), (20.0, None, None, (10.0, 0.0), [20.0]), True, False))
    w, b = day2_at(0.2)
    go(w, b, T2 + 20 * MIN)
    w.pos_edit = lambda r: [{**x, "positionAmt": "3.32"} if x["positionSide"] == "LONG" else x for x in r]
    go(w, b, w.now + 3 * MIN)
    mid = (b.av["halt"], b.av["closing"], [s[3] for s in stops(w)], b.av["book"]["LONG"]["qty"])
    w.pos_edit = None
    go(w, b, w.now + 2 * MIN)
    chk("F3 成交紀錄的佐證不能把自己已經記過帳的單再算一次(自己剛減倉 3.34,讀數又說少 3.34 → 不能拿那張單當成交易所端平倉的證據)",
        (mid, held(w), b.av["halt"]), ((None, None, [6.66], 6.66), (6.66, 0.0), None))
    w, b = decided(0.3)
    go(w, b, CLOSE + 30 * MIN)
    w._trade("SELL", "SHORT", 10.0)
    w.pos_edit = zero
    go(w, b, w.now + 4 * MIN)
    chk("F3 成交紀錄的佐證要分多空:空方那一筆賣出不能拿來證明多單被平掉(帳與停損不動、不停機)",
        (b.av["halt"], b.av["closing"], [s[:2] for s in stops(w)], b.av["book"]["LONG"]["qty"]), (None, None, [("LONG", "SELL")], 10.0))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.guards["soxl_avg"] = False
    w.fail["position"] = lambda: E503 if sent(w, "close_market") and w.now < CLOSE + 15 * MIN else None
    go(w, b, CLOSE + 14 * MIN)
    mid = (held(w), bool(b.av["closing"]), b.said("已全部平倉"))
    go(w, b, CLOSE + 17 * MIN)
    chk("F3 平倉單成交了但部位讀不到 → 不宣告「已全部平倉」(要讀得到、確認兩邊都是零);讀得到之後才收工",
        (mid, clean(w), b.av["closing"], b.said("已全部平倉")), (((0.0, 0.0), True, 0), True, None, 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 30 * MIN)
    t0, blip = w.now, [1]
    w._trade("BUY", "LONG", 6.0)
    w.fail["trades"] = lambda: E503
    w.fail["position"] = lambda: E503 if blip and w.now >= t0 + 2 * MIN and not blip.clear() else None
    go(w, b, t0 + 6 * MIN + 30_000)
    chk("F3 「讀數連續 5 分鐘」的計時(變多):中間偶爾一次讀取失敗(不到 20 秒)不重新計時 → 還是在第一次看到之後 5 分鐘左右接手",
        (blip, b.said("讀數連續 5 分鐘都一樣"), b.av["book"]["LONG"]["qty"], b.av["halt"]), ([], 1, 16.0, None))
    w, b = decided(0.3)
    go(w, b, CLOSE + 30 * MIN)
    w.pos_edit = zero
    go(w, b, w.now + 70_000)
    w.fail["position"] = lambda: E503
    go(w, b, w.now + 1000)
    chk("F3 正在核對部位差異時部位讀不到 → 5 秒後再讀(不是 15 秒;連續兩三次讀不到也不會超過 20 秒的容許、計時不用重來)",
        (bool(b.av["short_ms"]), b.av["urgent"], A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 60)), (True, True, 5.0))
    w, b = start(0.3)
    w.pos_lag = 600_000
    go(w, b, TT + 9 * MIN)
    mid = (held(w), stops(w), b.av["halt"], b.av["closing"], b.av["book"]["LONG"]["qty"])
    go(w, b, TT + 25 * MIN)
    chk("F3 自己的開倉單剛成交、部位讀數落後 10 分鐘(一直說 0)→ 不算交易所端平倉:不平倉、不撤停損、不停機、不亂推播",
        (mid, held(w), stops(w), b.av["halt"], sent(w, "close_market"), b.said("部位讀數比帳上")), (((10.0, 0.0), STOP20, None, None, 10.0), (10.0, 0.0), STOP20, None, [], 0))
    w, b = day2_at(-0.3)
    w.pos_lag = lambda: 600_000 if w.now >= T2 - 500 else 0
    go(w, b, T2 + 25 * MIN)
    chk("F3 反向之後部位讀數落後 10 分鐘(還說有舊的多單、沒有新的空單)→ 不把舊多單「接手」回來、不把新空單當成被平掉",
        (held(w), stops(w), b.av["halt"], [c[2] for c in sent(w, "close_market")], len(sent(w, "place_market")), b.av["book"]["LONG"]["qty"]),
        ((0.0, 10.0), [("SHORT", "BUY", 40.0, 10.0)], None, ["10"], 2, 0.0))
    for name, errs, n_close in (("一次 -1008(系統過載)", [E1008], 2), ("一次 -4131(對手價超出範圍)", [E4131], 2), ("一次 -1021(時鐘)", [E1021], 2),
                                ("連續 3 次 429", ["HTTP 429 slow"] * 3, 4), ("一次 -2019(減倉腿上不認得的拒絕也再試)", [EHARD], 2)):
        for tgt2, exp in ((-0.3, (0.0, 10.0)), (0.0, (0.0, 0.0)), (0.2, (6.66, 0.0))):
            w, b = day2_at(tgt2)
            w.fail["close"] = list(errs)
            go(w, b, T2 + 15_000)
            mid = held(w)
            go(w, b, T2 + 90_000)
            ts = [t for t, n in w.log if n == "close_market"]
            chk(f"F2 目標 {tgt2:+.1f}:{name} → 隔 20 秒以上補送,當天做完", (mid, held(w), len(ts), ts[-1] - ts[-2] >= 20_000, b.av["last"]["no_cut"], b.av["last_ok"]),
                ((10.0, 0.0), exp, n_close, True, {}, "2026-12-17"))
    w, b = day2_at(-0.3)
    w.fail["close"] = lambda: E1008 if w.now < T2 + 13 * MIN else None
    go(w, b, T2 + 150_000)
    n1 = len([1 for t, n in w.log if n == "close_market"])
    go(w, b, T2 + 12 * MIN)
    ts = [t for t, n in w.log if n == "close_market"]
    mid = (held(w), n1, len(ts), min(y - x for x, y in zip(ts[5:], ts[6:])) >= 3 * MIN, bool(b.av["plan"]), sent(w, "place_market")[1:], stops(w),
           A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 60))
    go(w, b, T2 + 20 * MIN)
    chk("M2 減倉 / 反向那一腿一直被拒(下單端點壞 13 分鐘)→ 前 6 張隔 20 秒,之後每 3 分鐘一張、不放棄;舊的一側沒平完不開新方向;端點恢復後當天做完反向",
        (mid, held(w), b.av["last_ok"], b.av["last"]["no_cut"], b.av["last"]["no_add"], [s[:2] for s in stops(w)]),
        (((10.0, 0.0), 6, 9, True, True, [], STOP20, 15.0), (0.0, 10.0), "2026-12-17", {}, None, [("SHORT", "BUY")]))
    w, b = day2_at(0.2)
    w.fail["close"] = lambda: E1008 if w.now < T2 + 13 * MIN else None
    go(w, b, T2 + 90_000, px=32.0)
    early = stops(w)
    go(w, b, T2 + 6 * MIN, px=32.0)
    mid = (held(w), stops(w), bool(b.av["plan"]), b.av["halt"])
    gen = b.av["gen"]
    go(w, b, T2 + 10 * MIN, px=32.0)
    same = b.av["gen"] == gen
    go(w, b, T2 + 20 * MIN, px=32.0)
    chk("M2 減倉腿改成每 3 分鐘補送的這段時間(最長到視窗結束),停損不會一直停在上一次決策的:先照今天的實際部位換一張(只換一次);減倉做完之後再照新的部位換",
        (early, mid, same, held(w), stops(w), b.av["last_ok"], b.av["last"]["no_cut"]),
        (STOP20, ((10.0, 0.0), [("LONG", "SELL", stop_px(10.0, 32.0), 10.0)], True, None), True, (6.25, 0.0), [("LONG", "SELL", stop_px(6.25, 32.0), 6.25)], "2026-12-17", {}))
    w, b = start(0.3)
    w.fail["open"] = lambda: E1008
    go(w, b, TT + 6 * MIN)
    chk("M2 開倉腿的次數上限不變:最多補送 5 次(共 6 張),之後今天不加", (held(w), len([1 for t, n in w.log if n == "place_market"]), b.av["last"]["no_add"], b.av["last_ok"]),
        ((0.0, 0.0), 6, "max_tries", "2026-12-16"))
    w, b = day2_at(0.2)
    w.fail["close_after"], w.fail["trades"] = [ERESET], (lambda: E503 if w.now < T2 + 3 * MIN else None)
    w.ord_lag = w.pos_lag = 120_000
    go(w, b, T2 + 100_000)
    mid = len(sent(w, "close_market"))
    go(w, b, T2 + 7 * MIN)
    w2, b2 = day2_at(0.2)
    w2.child = [0.6]
    w2.fail["close_after"], w2.fail["trades"] = [ERESET], (lambda: E503 if w2.now < T2 + 3 * MIN else None)
    w2.ord_lag = w2.pos_lag = 120_000
    go(w2, b2, T2 + 8 * MIN)
    chk("減倉單被說「沒有這張單」、之後先用部位認定成交了 2 張 → 這張單不再拿去對成交紀錄(否則同樣的 2 張會算兩次);剩下的 1.34 張另外補送,減到目標",
        (held(w2), [c[2] for c in sent(w2, "close_market")], b2.av["book"]["LONG"]["qty"], b2.av["halt"]), ((6.66, 0.0), ["3.34", "1.34"], 6.66, None))
    chk("M5 減倉腿維持原本的做法:交易所說沒有這張單 → 成交紀錄查不到就等(不補送),查得到、確認成交了就記帳",
        (mid, held(w), [c[2] for c in sent(w, "close_market")], b.av["book"]["LONG"]["qty"]), (1, (6.66, 0.0), ["3.34"], 6.66))
    w, b = day2_at(0.2)
    w.fail["close"] = lambda: E1008
    go(w, b, D2["close_ms"] + 125 * MIN)
    chk("M2 減倉腿到決策視窗結束都沒成功 → 才以實際部位為準並告警(停損照實際部位留著)",
        (held(w), b.av["last"]["no_cut"], b.av["last_ok"], stops(w), b.said("沒有完全做完")), ((10.0, 0.0), {"LONG": "window_over"}, "2026-12-17", STOP20, 1))
    got = []
    for tgt2, exp in ((-0.3, (0.0, 10.0)), (0.2, (6.66, 0.0))):
        w, b = day2_at(tgt2)
        w.fail["close"] = [E2015]
        go(w, b, T2 + 90_000)
        ts = [t for t, n in w.log if n == "close_market"]
        got.append((held(w), len(ts), ts[-1] - ts[0] >= 20_000, b.av["last"]["no_cut"], b.av["last_ok"]))
    chk("M2 減倉 / 反向那一腿碰到一次 -2015 → 20 秒後補送、當天做完(不是當天放棄)", got, [(exp, 2, True, {}, "2026-12-17") for exp in ((0.0, 10.0), (6.66, 0.0))])
    w, b = start(0.3)
    w.fail["open"] = [E2015]
    go(w, b, TT + 90_000)
    ts = [t for t, n in w.log if n == "place_market"]
    chk("M2 開倉腿碰到一次 -2015 → 一樣當成暫時性:20 秒後補送", (held(w), len(ts), ts[-1] - ts[0] >= 20_000, stops(w)), ((10.0, 0.0), 2, True, STOP20))
    w, b = day2_at(0.2)
    w.fail["close"] = [E2022]
    go(w, b, T2 + 3 * MIN)
    chk("F2 減倉腿被確定性的錯誤拒絕(-2022 超過部位)→ 當天不再試", (held(w), len([1 for t, n in w.log if n == "close_market"]), b.av["last"]["no_cut"]), ((10.0, 0.0), 1, {"LONG": "rejected"}))
    got = []
    for err in (E1008, E4131):
        w, b = start(0.3)
        w.fail["open"] = [err]
        go(w, b, TT + 15_000)
        mid = held(w)
        go(w, b, TT + 60_000)
        ts = [t for t, n in w.log if n == "place_market"]
        got.append((mid, held(w), len(ts), ts[-1] - ts[0] >= 20_000, stops(w)))
    chk("F2 開倉腿被暫時性錯誤(-1008 過載、-4131 對手價超出範圍)拒絕一次 → 隔 20 秒以上補送", got, [((0.0, 0.0), (10.0, 0.0), 2, True, STOP20)] * 2)
    w, b = start(0.3)
    w.fail["open"] = lambda: "HTTP 429 slow" if w.now < TT + 15_000 else None
    go(w, b, TT + 15_000)
    mid = held(w)
    go(w, b, TT + 90_000)
    ops = [o for o in b.av["orders"].values() if o["kind"] == "op"]
    chk("F2 開倉腿被限速(429)擋住 15 秒:同一張單先原地重試 2 次(間隔 1.5 秒),還是不行 → 隔 20 秒以上換一張補送",
        (mid, held(w), [o["st"] for o in ops], ops[-1]["t0"] - ops[0]["t0"] >= 20_000, len([1 for t, n in w.log if n == "place_market"]), stops(w)),
        ((0.0, 0.0), (10.0, 0.0), ["SEND_FAIL", "FILLED"], True, 4, STOP20))
    w, b = start(0.3)
    w.gate = types.SimpleNamespace(precheck=lambda: (w.now >= TT + 60_000, 30.0))
    go(w, b, TT + 50_000)
    mid = (held(w), sent(w, "place_market"))
    go(w, b, TT + 2 * MIN)
    chk("F2 rate-gate 冷卻中 → 不送單(也不算次數),冷卻結束才送", (mid, held(w), len(sent(w, "place_market")), stops(w)), (((0.0, 0.0), []), (10.0, 0.0), 1, STOP20))
    for name, kw in (("查單落後 120 秒", dict(ord_lag=120_000)), ("查單與部位讀數都落後 120 秒", dict(ord_lag=120_000, pos_lag=120_000))):
        w, b = start(0.3)
        w.fail["open_after"] = [ERESET]
        for k, v in kw.items():
            setattr(w, k, v)
        go(w, b, TT + 5 * MIN)
        chk(f"F6 開倉單回應遺失(其實成交了)、{name}(交易所說沒有這張單)→ 補送前查成交紀錄,找到就記帳、不補送",
            (held(w), len(sent(w, "place_market")), max(w.accepted.values()), stops(w), b.said("成交紀錄裡找到 10 張"), b.av["last"]["no_add"]), ((10.0, 0.0), 1, 1, STOP20, 1, None))
    w, b = start(0.3)
    once = [1]
    w.fail["open_after"] = lambda: (setattr(w, "now", w.now + 15_000), "The read operation timed out")[1] if once and not once.clear() else None
    w.ord_lag = w.pos_lag = 120_000
    go(w, b, TT + 5 * MIN)
    chk("F6 開倉單的回應 15 秒後才逾時、查單與部位都落後 → 成交紀錄要從「送出那一刻」找起(不是從逾時之後),才找得到那筆成交、記成這張單的成交(不是當成沒成交、之後才靠讀數接手)",
        (held(w), len(sent(w, "place_market")), stops(w), b.said("成交紀錄裡找到 10 張"), b.av["last"]["no_add"]), ((10.0, 0.0), 1, STOP20, 1, None))
    w, b = start(0.3)
    w.fail["open_after"], w.ord_lag, w.fail["trades"] = [ERESET], 200_000, (lambda: E503 if w.now < TT + 150_000 else None)
    w.pos_lag = 200_000
    go(w, b, TT + 140_000)
    mid = (len(sent(w, "place_market")), b.av["last_ok"], b.av["last"]["no_add"], b.av["book"]["LONG"]["qty"])
    go(w, b, TT + 8 * MIN)
    chk("M5 開倉單回應遺失,查單、部位、成交紀錄都落後 / 查不到 → 不補送(當沒成交、今天不加);部位之後出現 → 走「變多」接手並補停損,只買一次",
        (mid, held(w), len(sent(w, "place_market")), stops(w), b.av["book"]["LONG"]["qty"], b.said("已接手並重掛停損")),
        ((1, "2026-12-16", "unknown", 0.0), (10.0, 0.0), 1, STOP20, 10.0, 1))
    w, b = start(0.3)
    w.child, w.slow_child = [0.4], 4000
    go(w, b, TT + 1000)
    w._trade("BUY", "LONG", 6.0)
    w.slow_child = 0
    go(w, b, TT + 3 * MIN)
    chk("F6 補送之前,交易所的部位已經比帳上多 → 不送(確認過的部位 + 要加的不可以超過目標),等核對後接手",
        (held(w), len(sent(w, "place_market")), stops(w), b.av["book"]["LONG"]["qty"]), ((10.0, 0.0), 1, STOP20, 10.0))
    TODAY, PREV = "2026-12-16", "2026-12-15"
    base = {"SOXX": [(r[0], r[1], r[2], r[3]) for r in HIST] + [(TODAY, 151.0, 149.0, 150.0)], "^VIX": [(r[0], r[4], r[4], r[4]) for r in HIST],
            "SOXL": [(r[0], r[5], r[5], r[5]) for r in HIST]}
    FR = lambda **edit: _raises(lambda: A.frame({k: (edit[k.strip("^")](list(v)) if k.strip("^") in edit else v) for k, v in base.items()}, TODAY, PREV, 30.0, False), A.NotReady)
    chk("F5 SOXX 最近 60 個已完成的列要和交易日曆逐日相符:缺倒數第 3 / 30 / 60 個 → 不交易;第 61 個以前不比",
        [FR(SOXX=lambda r, k=k: r[:-k - 1] + r[-k:]) for k in (3, 30, 60, 61, 200)], ["NotReady:gap_SOXX"] * 3 + [None, None])
    chk("F5 SOXX 有重複的日期、或多出一個不是交易日的日期(週六)→ 不交易;SOXL、VIX 中間缺一天不擋(SOXL 只用前收、VIX 沿用前值)",
        [FR(SOXX=lambda r: r[:-5] + [r[-5]] + r[-5:]), FR(SOXX=lambda r: sorted(r + [("2026-12-12", 150.0, 149.0, 149.5)])),
         FR(SOXL=lambda r: r[:-10] + r[-9:]), FR(VIX=lambda r: r[:-10] + r[-9:])], ["NotReady:gap_SOXX", "NotReady:gap_SOXX", None, None])
    hj = make_history(date(2026, 1, 15))
    jq = lambda cut=None: {"SOXX": [r[:4] for r in hj if r[0] != cut] + [("2026-01-15", hj[-1][3] + 1, hj[-1][3] - 1, hj[-1][3])],
                           "^VIX": [(r[0], r[4], r[4], r[4]) for r in hj], "SOXL": [(r[0], r[5], r[5], r[5]) for r in hj]}
    chk("F5 年初:往回 60 列跨到假日表沒涵蓋的年份 → 只比涵蓋的那幾列(不出錯);那幾列缺一天照樣擋,沒涵蓋的年份缺一天不擋",
        [_raises(lambda c=c: A.frame(jq(c), "2026-01-15", "2026-01-14", hj[-1][5], False), A.NotReady) for c in (None, "2026-01-08", hj[-20][0])],
        [None, "NotReady:gap_SOXX", None])
    hot = {**base, "SOXX": base["SOXX"][:-1] + [(TODAY, 193.0, 150.0, 192.0)]}
    chk("X22 今天離前收的 30% 檢查要用實際採用的收盤(永續推估 +31.5%),不是 Yahoo 的最新價(+28%)→ 不交易",
        _raises(lambda: A.frame(hot, TODAY, PREV, 58.35, False), A.NotReady), "NotReady:jump")
    w, b = start(0.3)
    w.yf_edit = lambda t, rows: rows[:-7] + rows[-6:] if t == "SOXX" else rows
    go(w, b, TT + 60_000)
    chk("F5 整條路:Yahoo 的 SOXX 少了一天 → 不交易、推播原因", (held(w), b.said("和交易日曆對不上"), b.av["last_ok"]), ((0.0, 0.0), 1, None))
    w, b = day2_at(0.5)
    w.fail["cancel"] = lambda: EHARD
    go(w, b, T2 + 10 * MIN)
    n1 = len(sent(w, "cancel"))
    both = sorted(STOP20 + [("LONG", "SELL", stop_px(16.66, 30.0), 16.66)])
    chk("L1 舊停損撤不掉 → 不卡住:當天照樣算決策完成、推播一次、之後每分鐘重試(兩張停損並存)",
        (b.av["last_ok"], b.av["plan"], stops(w), b.said("撤不掉"), 5 <= n1 <= 12), ("2026-12-17", None, both, 1, True))
    next_day(w, b, 0.5, px=33.0)
    mid = (b.av["last_ok"], len(w.algos))
    w.fail.pop("cancel")
    go(w, b, w.now + 2 * MIN)
    chk("L1 隔天照常決策(換新停損,這時有三張並存);撤得掉之後舊的都清掉,只剩一張", (mid, [s[3] for s in stops(w)], b.said("撤不掉")), (("2026-12-18", 3), [16.66], 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w.child = [0.0] * 400
    b.ctx.guards["soxl_avg"] = False
    t0 = w.now
    go(w, b, t0 + 2 * MIN)
    ts = [t for t, n in w.log if n == "close_market" and t >= t0]
    mid = (8 <= len(ts) <= 14, min([y - x for x, y in zip(ts, ts[1:])] or [0]) >= 3000, len(w.algos))
    go(w, b, t0 + 11 * MIN)
    mid2 = (held(w), b.said("全部平倉還沒平完"), len(w.algos))
    w.child = []
    go(w, b, w.now + 60_000)
    chk("L3 全部平倉時市價單一直失效 → 兩張之間至少隔 3 秒(不是每秒一張)、不設上限、超過 10 分鐘告警、停損留到平完",
        (mid, mid2, clean(w)), ((True, True, 1), ((10.0, 0.0), 1, 1), True))
    w, b = decided(0.3, equity=20.0)
    go(w, b, CLOSE + 10 * MIN)
    w.min_on_close = True
    b.ctx.guards["soxl_avg"] = False
    t0 = w.now
    go(w, b, t0 + 25 * MIN, px=24.0)
    ts = [t for t, n in w.log if n == "close_market" and t >= t0]
    mid = (len(ts), min([y - x for x, y in zip(ts, ts[1:])] or [0]) >= 10 * MIN, b.said("平倉單被拒"), held(w), len(w.algos), bool(b.av["closing"]))
    w.min_on_close = False
    go(w, b, w.now + 11 * MIN, px=24.0)
    chk("小部位全部平倉被 -4164 拒絕 → 同一個原因 10 分鐘才再試一次、一天推播一次、停損留著;交易所肯收之後平完",
        (mid, clean(w)), ((3, True, 1, (0.2, 0.0), 1, True), True))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    t0 = w.now
    w.gate = types.SimpleNamespace(precheck=lambda: (w.now >= t0 + 2 * MIN, 30.0))
    b.ctx.guards["soxl_avg"] = False
    go(w, b, t0 + 110_000)
    mid = (held(w), [n for t, n in w.log if t >= t0 and n == "close_market"], len(w.algos))
    go(w, b, t0 + 4 * MIN)
    chk("全部平倉:rate-gate 冷卻中不送平倉單(送了也出不去),冷卻結束才送;停損留到平完", (mid, clean(w)), (((10.0, 0.0), [], 1), True))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.guards["soxl_avg"] = False
    w.fail["close"], w.child, t0 = [EHARD], [0.4], w.now
    go(w, b, t0 + 4 * MIN)
    ts = [t for t, n in w.log if n == "close_market" and t >= t0]
    chk("H1 全部平倉:平倉單被非暫時性的錯誤(-2019)拒絕一次 → 20 秒後再送(不是 10 分鐘);收下但只成交一部分 → 照 3 秒的間隔補平;有停損時推播寫「停損單還掛著」",
        (clean(w), len(ts), 15_000 <= ts[1] - ts[0] <= 30_000, ts[-1] - ts[1] < 15_000, b.said("20 秒後再試(停損單還掛著)")), (True, 3, True, True, 1))
    w, b = day2_at(0.3)
    w.fail["place"] = lambda: E2015 if w.now < T2 + 6 * MIN else None
    go(w, b, T2 + 70_000, px=32.0)
    early = (len([1 for t, n in w.log if n == "place_stop" and t >= T2 - 1000]), b.av["last_ok"])
    go(w, b, T2 + 150_000, px=32.0)
    ts = [t for t, n in w.log if n == "place_stop" and t >= T2 - 1000]
    mid = (len(ts), [y - x >= g for x, y, g in zip(ts, ts[1:], (20_000, 20_000, 60_000))], stops(w), b.av["halt"], b.av["closing"], b.av["last_ok"],
           b.said("舊的停損單還掛著、數量足夠"), sent(w, "close_market"))
    go(w, b, T2 + 5 * MIN + 50_000, px=32.0)
    n_fail = len([o for o in b.av["orders"].values() if o["kind"] == "sl" and o["st"] == "SEND_FAIL"])
    go(w, b, T2 + 8 * MIN, px=32.0)
    chk("M3 換停損時新單一直掛不上、舊停損還在而且數量夠 → 不平倉、不停機:前 3 次隔 20 秒、之後每 60 秒再試並告警,當天照樣算決策完成;掛得上之後換成新的、撤舊的",
        (early, mid, n_fail <= 4, held(w), stops(w), b.av["halt"]),
        ((3, "2026-12-17"), (4, [True, True, True], STOP20, None, None, "2026-12-17", 1, []), True, (10.0, 0.0), [("LONG", "SELL", stop_px(10.0, 32.0), 10.0)], None))
    w, b = day2_at(0.5)
    w.fail["place"] = lambda: E2015
    go(w, b, T2 + 3 * MIN)
    ts = [t for t, n in w.log if n == "place_stop" and t >= T2 - 1000]
    chk("M3 加碼後新停損掛不上、舊停損數量小於目前部位 → 3 次(彼此至少隔 20 秒)之後全部平倉並停機",
        (len(ts), [y - x >= 20_000 for x, y in zip(ts, ts[1:])], clean(w), (b.av["halt"] or {}).get("reason")), (3, [True, True], True, "no_stop"))
    w, b = start(0.3)
    w.fail["place"] = lambda: E2015
    w.fail["close"] = [E2015]
    go(w, b, TT + 5 * MIN)
    ts = [t for t, n in w.log if n == "close_market"]
    chk("H1 沒有停損的部位要平倉、平倉單被 -2015 拒絕一次 → 25 秒內送下一張(不是等 10 分鐘);推播寫明沒有停損單",
        (clean(w), (b.av["halt"] or {}).get("reason"), len(ts), len(ts) > 1 and ts[1] - ts[0] <= 25_000, b.said("20 秒後再試(注意:這個部位現在沒有停損單)"), b.said("停損單還掛著")),
        (True, "no_stop", 2, True, 1, 0))
    late = date(2027, 11, 15)
    w, b = start(0.0, now=B.session(late)["open_ms"], hist=make_history(late))
    b.tick(); w.move(30.0, 60_000); b.tick()
    w2, b2 = start(0.0)
    b2.tick()
    chk("L4 交易日落在假日表最後一年的最後 60 天內 → 啟動時推播一次提醒更新日曆;平常不推", (b.said("美股假日表只到 2027 年底"), b2.said("美股假日表")), (1, 0))
    w, b = decided(0.3)
    go(w, b, CLOSE + 30 * MIN)
    t0 = w.now
    w._trade("BUY", "LONG", 6.0)
    w.fail["trades"] = lambda: E503
    go(w, b, t0 + 2 * MIN)
    orig = A.LS._filters
    A.LS._filters = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    go(w, b, w.now + 6000)
    A.LS._filters = orig
    n_err = len([e for e in b.events if e["type"] == "error" and e.get("where") == "_manage"])
    go(w, b, t0 + 6 * MIN + 30_000)
    chk("X05 管理流程出錯一輪 → 核對部位的計時不歸零:還是在第一次看到之後 5 分鐘左右接手", (n_err >= 1, b.av["book"]["LONG"]["qty"], b.said("讀數連續 5 分鐘都一樣")), (True, 16.0, 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w._trade("BUY", "LONG", 6.0)
    go(w, b, w.now + 3 * MIN)
    mid = b.av["book"]["LONG"]["qty"]
    go(w, b, w.now + 20 * MIN)
    w.pos_edit = lambda r: [{**x, "positionAmt": "22"} if x["positionSide"] == "LONG" else x for x in r]
    go(w, b, w.now + 3 * MIN)
    chk("X07 佐證用的成交紀錄只從上次對得上的時刻查起:20 分鐘前已經接手過的那 6 張,不能拿來佐證這次(讀數錯誤)又多出來的 6 張",
        (mid, b.av["book"]["LONG"]["qty"], [s[3] for s in stops(w)]), (16.0, 16.0, [16.0]))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w.fail["position"] = lambda: E503
    go(w, b, w.now + 30_000)
    w.place_stop(S, "SELL", "18", "LONG", "10", client_id="pt-not-mine")
    n1 = len(w.algos)
    go(w, b, w.now + 3 * MIN)
    n2 = len(w.algos)
    w.fail.pop("position")
    go(w, b, w.now + 2 * MIN)
    chk("X17 部位讀不到的時候不清外來的條件單;讀得到、和帳上一致之後才清", (n1, n2, len(w.algos), stops(w)), (2, 2, 1, STOP20))
    w, b = day2_at(0.2)
    w.fail["close_after"] = [ERESET]
    w.ord_lag = w.pos_lag = 120_000
    go(w, b, T2 + 6 * MIN)
    chk("X19 減倉單被說「沒有這張單」之後,成交紀錄裡找得到它(這一邊的賣出)→ 記帳、不補送(方向看反就會再減一次)",
        (held(w), [c[2] for c in sent(w, "close_market")], b.av["book"]["LONG"]["qty"], [s[3] for s in stops(w)], b.said("成交紀錄裡找到")), ((6.66, 0.0), ["3.34"], 6.66, [6.66], 1))
    w, b = day2_at(0.2)
    w.fail["close"] = [ERESET]
    go(w, b, T2 + 25_000)
    w.pos_edit = lambda r: [{**x, "positionAmt": "7"} if x["positionSide"] == "LONG" else x for x in r]
    go(w, b, T2 + 6 * MIN)
    mid = (b.av["book"]["LONG"]["qty"], stops(w), b.av["halt"], b.av["closing"], len([1 for t, n in w.log if n == "close_market"]), b.said("已補記成它的成交"))
    w.pos_edit = None
    go(w, b, T2 + 9 * MIN)
    chk("M1 沒送到的減倉單(交易所說沒有、成交紀錄裡也查過沒有)不能拿來解釋之後的「讀數變少」:讀數出錯 6 分鐘 → 帳與停損不動、不補送;讀數恢復後才補送、減到目標",
        (mid, held(w), b.av["book"]["LONG"]["qty"], [s[3] for s in stops(w)], b.av["halt"]), ((10.0, STOP20, None, None, 1, 0), (6.66, 0.0), 6.66, [6.66], None))
    w, b = start(0.3)
    w.fail["place"] = [ERESET]
    go(w, b, TT + 3 * MIN)
    n_sl = len([o for o in b.av["orders"].values() if o["kind"] == "sl" and o["st"] == "ABSENT"])
    w.pos_edit = lambda r: [{**x, "positionAmt": "4"} if x["positionSide"] == "LONG" else x for x in r]
    go(w, b, w.now + 6 * MIN)
    mid = (b.av["book"]["LONG"]["qty"], stops(w), b.av["halt"], b.av["closing"], b.said("已補記成它的成交"))
    w.pos_edit = None
    go(w, b, w.now + 2 * MIN)
    chk("M1 沒掛成的停損單(交易所說沒有這張單)不能拿來解釋之後的「讀數變少」(否則會當成停損成交 → 平倉並停機):帳與停損不動",
        (n_sl, mid, held(w), stops(w), b.av["halt"]), (1, (10.0, STOP20, None, None, 0), (10.0, 0.0), STOP20, None))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.st = {"pos": {}}
    go(w, b, w.now + 3 * MIN)
    chk("X08 狀態檔遺失後接手:成交紀錄的查詢視窗限制在 6 天內(超過 7 天交易所會拒絕)→ 3 分鐘內靠成交紀錄接手、補上自己的停損",
        (b.av["book"]["LONG"]["qty"], b.said("成交紀錄對得上"), len(w.algos) >= 1), (10.0, 1, True))
    w, b = start(0.3)
    seen = []
    w.fail["open"] = [E1008]
    w.fail["position"] = lambda: seen.append(w.now)
    go(w, b, TT + 18_000)
    chk("X20 調整卡住(等補送)的那幾輪,每一輪只跑一次管理流程(不是回報「有進展」連跑 8 次)",
        (max(seen.count(t) for t in set(seen) if t > TT + 3000) <= 2, held(w)), (True, (0.0, 0.0)))
    w, b = halted()
    go(w, b, w.now + MIN)
    code = b.av["halt"]["code"]
    w.px = 30.0
    w._trade("BUY", "LONG", 3.0)
    go(w, b, w.now + 3 * MIN, px=30.0)
    chk("R07 停機期間又出現部位 → 確認後市價平掉,維持停機(代號不變)", (clean(w), (b.av["halt"] or {}).get("code") == code, [c[2] for c in sent(w, "close_market")]), (True, True, ["3"]))
    w, b = day2_at(0.34, 10_000)
    w._trade("BUY", "LONG", 6.0)
    go(w, b, T2 + 30_000)
    mid = (b.av["plan"], b.av["last_ok"], b.said("部位讀數還沒穩定"))
    go(w, b, T2 + 6 * MIN)
    chk("決策時部位和帳上不同 → 先不決策(拿帳上的 10 張算會得到「差距不到 25%、不動」);核對、接手 16 張之後才決策:目標 34% = 11.33 張 → 減倉",
        (mid, held(w), b.av["last_ok"], [s[3] for s in stops(w)]), ((None, "2026-12-16", 1), (11.33, 0.0), D2["date"], [11.33]))
    w, b = start(0.3)
    w.child = [0.4]
    w.fail["position"] = lambda: "timed out" if sent(w, "place_market") and w.now < TT + 10_000 else None
    w.fail["place_after"] = [ERESET]
    w.fail["algo_query"] = w.fail["algos"] = lambda: E503 if w.now < TT + 40_000 else None
    go(w, b, TT + 30_000)
    mid = (held(w), len(sent(w, "place_stop")), [s[3] for s in stops(w)])
    go(w, b, TT + 3 * MIN)
    chk("先掛的那張停損結果不明、這時部位數量又變了(補送成交)→ 查清楚之前不再送第二張;查到之後照實際數量換一張、撤掉舊的",
        (mid, held(w), [s[3] for s in stops(w)], len(sent(w, "place_stop")), b.av["halt"]), (((10.0, 0.0), 1, [4.0]), (10.0, 0.0), [10.0], 2, None))
    w, b = day2_at(0.5, 90_000)
    w.child = [0.5]
    w.fail["close"] = lambda: "HTTP 429 slow" if w.now < T2 + 2 * MIN else None
    w.move(19.9)
    go(w, b, T2 + 90_000, px=19.9)
    mid = (bool(b.av["closing"]), [e["type"] for e in b.events if e["type"] in ("avg_decision", "avg_wait") and e.get("date") == D2["date"]])
    go(w, b, T2 + 4 * MIN, px=19.9)
    chk("R09 正在全部平倉時到了決策時點 → 不做新的決策(也不推「還不能決策」);平完停機",
        (mid, clean(w), (b.av["halt"] or {}).get("reason"), b.av["last_ok"]), ((True, []), True, "stop", "2026-12-16"))
    w, b = day2_at(0.0)
    w.fail["cancel"] = lambda: EHARD
    go(w, b, T2 + 3 * MIN)
    b.ctx.guards["soxl_avg"] = False
    chk("R10 空手了但還有一張自己的停損單撤不掉 → 仍然算「還有東西要管」(主程式不會讓 B1 進來、關旗標後還會繼續撤)",
        (held(w), b.av["last_ok"], len(w.algos), bool(A.holding(b.ctx.st)), bool(lt._avg_active(b.ctx.guards, "real", b.ctx.st))),
        ((0.0, 0.0), D2["date"], 1, True, True))
    w.fail.pop("cancel")
    go(w, b, w.now + 3 * MIN)
    chk("R10 撤得掉之後才算收工", (clean(w), bool(A.holding(b.ctx.st))), (True, False))
    chk("R25 紐約日期要跟著夏令時間:7 月 1 日 04:30 UTC = 紐約 7 月 1 日 00:30(冬令時間的算法會變成 6 月 30 日)",
        [A.ny_date(int(datetime(y, m, d, h, 30, tzinfo=timezone.utc).timestamp() * 1000)).isoformat() for y, m, d, h in ((2027, 7, 1, 4), (2027, 7, 1, 3), (2027, 1, 5, 4), (2027, 1, 5, 5))],
        ["2027-07-01", "2027-06-30", "2027-01-04", "2027-01-05"])
    w, b = day2_at(-0.3)
    w.slow_child = 4000
    go(w, b, T2 + 1000)
    mid = (sent(w, "close_market")[-1][2], len(sent(w, "place_market")), bool(b.av["plan"]))
    b.ctx.guards["soxl_avg"] = False
    w.slow_child = 0
    go(w, b, T2 + 2 * MIN)
    chk("R12 反向做到一半(舊的已平、新的還沒開)時關旗標 → 不再開新方向", (mid, held(w), len(sent(w, "place_market")), len(w.algos)), (("10", 1, True), (0.0, 0.0), 1, 0))
    w, b = start(0.3)
    w.fail["open_after"] = ["HTTP 429 slow"]
    go(w, b, TT + 60_000)
    chk("R13 同一張單號重送被回「單號重複」= 上一次其實送成了:當成收下、用原單號查成交,不換單號重送",
        (held(w), len(sent(w, "place_market")), sorted(w.accepted.values()), len(w.by_cid), b.av["last"]["no_add"], stops(w)), ((10.0, 0.0), 2, [1, 1], 1, None, STOP20))
    Xh = pd.DataFrame({"high": [r[1] for r in HIST], "low": [r[2] for r in HIST], "close": [r[3] for r in HIST]}, index=pd.to_datetime([r[0] for r in HIST]))
    Vh = pd.Series([r[4] for r in HIST], index=Xh.index)
    hi = int(np.argmax(Vh.to_numpy()[-300:])) + len(Vh) - 300
    v_gap = REAL_ADVICE(Xh.iloc[:hi + 4], Vh.drop(Vh.index[hi + 1:hi + 4]))
    v_ff = REAL_ADVICE(Xh.iloc[:hi + 4], pd.concat([Vh.iloc[:hi + 1], pd.Series([Vh.iloc[hi]] * 3, index=Vh.index[hi + 1:hi + 4])]))
    chk("R21 VIX 缺的日子沿用前值(和研究一致),不是變成沒有值", (v_gap["vix"], v_gap["b"], v_gap["target"], v_gap["b"] > 0), (float(Vh.iloc[hi]), v_ff["b"], v_ff["target"], True))
    w, b = decided(0.3, guards={"max_symbol_notional_pct": 40.0})
    next_day(w, b, 0.5)
    chk("R29 pre_trade_check 要把本模組已有的部位算進同標的名目:30% + 要加的 20% > 上限 40% → 不加",
        (held(w), b.av["last"]["no_add"], len(sent(w, "place_market"))), ((10.0, 0.0), "風控:max_symbol_notional_pct", 1))
    import pt_userstream as US
    w, b = decided(0.3)
    raw = [{"e": "ORDER_TRADE_UPDATE", "E": w.now, "o": {"s": S, "c": next(iter(A.own_client_ids(b.ctx.st))), "X": "FILLED", "x": "TRADE", "S": "SELL", "ps": "LONG",
                                                         "o": "STOP_MARKET", "z": "10", "ap": "20", "rp": "-100"}},
           {"e": "ORDER_TRADE_UPDATE", "E": w.now, "o": {"s": S, "c": "pt-x", "X": "FILLED", "x": "TRADE", "S": "BUY", "ps": "LONG", "o": "MARKET", "z": "10", "ap": "30", "rp": "0"}},
           {"e": "ACCOUNT_UPDATE", "E": w.now, "a": {"m": "ORDER", "P": [{"s": S, "ps": "LONG", "pa": "0", "ep": "0"}]}}]
    b.ctx.ustream = types.SimpleNamespace(keepalive_degraded=False, maybe_keepalive=lambda: None, drain=lambda: [US.reduce_event(r) for r in raw])
    snap, n0 = json.dumps(b.ctx.st), len(b.events)
    hints = lt._drain_userstream(b.ctx)
    chk("userstream:SOXLUSDT 的停損成交 / 市價成交 / 部位更新事件只寫進 log,不產生平倉提示、不改任何狀態(提示只認 lane 的部位)",
        (hints, json.dumps(b.ctx.st) == snap, [e["type"] for e in b.events[n0:]]), (set(), True, ["userstream_event"] * 3))
    b.ctx.st["pos"]["LANE_X"] = {"symbol": S, "ps": "LONG", "dir": 1, "qty": 1.0, "entry": 30.0}
    chk("userstream(對照):只有 portfolio 裡真的有 SOXLUSDT 的 lane 時才會有提示;那種設定本模組本來就不進場(lane_conflict)",
        (lt._drain_userstream(b.ctx), A._blocked(types.SimpleNamespace(**{**b.ctx.__dict__, "lanes": {"LANE_X": {"symbol": S}}}))), ({(S, "LONG")}, "lane_conflict"))
    del b.ctx.st["pos"]["LANE_X"]

    class Rx2:
        def _req(self, m, p, q):
            return [r for r in w._req(m, p, {"symbol": S}) if float(r["positionAmt"])]

        def open_algos(self, sym):
            return w.open_algos(sym)
    g2 = {**GUARDS, "startup_reconcile": True, "reserve_untracked_symbols": True}
    _dp, lt.discord_push = lt.discord_push, (lambda wh, m: None)
    w._trade("BUY", "LONG", 2.0)
    rec = lt._startup_reconcile(Rx2(), b.ctx.st, [], g2, "real", lambda e: None, "")
    lt.discord_push = _dp
    b.ctx.guards, b.ctx.reserved_sides = g2, G.resolve_reserved_sides(g2, rec)
    chk("保留清單:開機對帳因為數量不符把 SOXLUSDT 列進去(reserve_untracked_symbols)→ 只擋 lane 的進場;本模組只看使用者明列的清單,不會被自己的部位擋住",
        (sorted(b.ctx.reserved_sides.get(S, [])), A._blocked(b.ctx), A._blocked(types.SimpleNamespace(**{**b.ctx.__dict__, "guards": {**g2, "reserved_symbols": [S]}}))),
        (["LONG"], None, "reserved"))
    go(w, b, w.now + 2 * MIN)
    chk("保留清單:開機對帳報數量不符之後,本模組照自己的規則核對、接手(主程式不撤單、不平倉)", (held(w), [s[3] for s in stops(w)], b.av["book"]["LONG"]["qty"]), ((12.0, 0.0), [12.0], 12.0))

if section("開關"):
    chk("旗標:只有實盤模式生效", [A.flag_on({"soxl_avg": True}, m) for m in ("real", "paper")] + [A.flag_on({}, "real")], [True, False, False])
    chk("互斥:soxl_avg 為 true 時 soxl_b1 的旗標視為關", [B.flag_on({"soxl_b1": True, "soxl_avg": True}, "real"), B.flag_on({"soxl_b1": True}, "real"),
                                               B.flag_on({"soxl_b1": True, "soxl_avg": False}, "real")], [False, True, True])
    w, b = decided(0.3, guards={"soxl_avg_dry": True})
    chk("dry:只計算、記錄、推播目標部位,完全不送單不撤單", ([c[0] for c in w.calls if c[0] != "yahoo"], held(w), b.av["last_ok"], b.said("🧪 dry"), b.said("目標 +30.0% 權益"), b.said("LONG 10")),
        ([], (0.0, 0.0), "2026-12-16", 1, 1, 1))
    w, b = decided(0.3)
    b.ctx.guards["soxl_avg_dry"] = True
    w.place_stop(S, "SELL", "5", "LONG", "3", "manual-1")
    n = len(w.calls)
    next_day(w, b, 0.0)
    chk("dry:帳上已有部位與停損也一律不動(不平倉、不撤單、不清外來的單)", ([c[0] for c in w.calls[n:] if c[0] != "yahoo"], held(w), len(w.algos), b.av["last_ok"]), ([], (10.0, 0.0), 2, "2026-12-17"))
    for r in (0.0, -1.0, 2.5):
        w, b = start(0.3, guards={"soxl_avg_risk": r})
        go(w, b, TT + 3 * MIN)
        chk(f"風險倍數 {r:g} 超出範圍(0 < r ≤ 2)→ 不交易並推播一次", (held(w), sent(w, "place_market"), b.said("soxl_avg_risk 超出範圍"), b.av["last_ok"]), ((0.0, 0.0), [], 1, None))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.guards["soxl_avg"] = False
    go(w, b, w.now + 2 * MIN)
    n = len(w.calls)
    go(w, b, w.now + 5 * MIN)
    chk("關旗標後重啟、帳上還有部位與停損 → 市價平倉、撤單、推播;對帳完之後不再動作",
        (clean(w), b.av["halt"], b.said("已全部平倉、沒有掛單:策略已關閉"), A.needs_tick(b.ctx.st), lt._avg_active(b.ctx.guards, "real", b.ctx.st), w.calls[n:]), (True, None, 1, False, False, []))
    next_day(w, b, 0.3)
    chk("旗標關著:之後的交易日不決策、不抓 Yahoo", (clean(w), b.av["last_ok"]), (True, "2026-12-16"))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.guards["soxl_avg"] = False
    w.place_stop(S, "SELL", "5", "LONG", "3", "manual-1")
    go(w, b, w.now + 2 * MIN)
    chk("關旗標收工:連不在自己紀錄裡的 SOXLUSDT 條件單也撤掉,交易所上才算乾淨", (clean(w), A.holding(b.ctx.st)), (True, False))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.guards["soxl_avg"] = False
    w._trade("BUY", "LONG", 2.0)
    go(w, b, w.now + 30_000)
    mid = (held(w), bool(A.holding(b.ctx.st)), bool(b.av["closing"]), b.said("已全部平倉"))
    go(w, b, w.now + 3 * MIN)
    chk("關旗標收工:帳上平完了、交易所還有部位 → 不算結束(不推「已全部平倉」),對上之後繼續平到交易所真的空手才推一次",
        (mid, clean(w), [c[2] for c in sent(w, "close_market")], b.said("已全部平倉")), (((2.0, 0.0), True, True, 0), True, ["10", "2"], 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.guards["soxl_avg"] = False
    w._trade("SELL", "LONG", 4.0)
    go(w, b, w.now + 3 * MIN)
    chk("關旗標收工:交易所的部位比帳上少 → 第一張平倉單送實際的數量(送帳上的數量會被拒絕);帳上多出來的 50 秒後認定,不停機也不留倉",
        (clean(w), [c[2] for c in sent(w, "close_market")][:1], b.av["halt"] is not None, A.holding(b.ctx.st)), (True, ["6"], True, False))
    w, b = start(0.3, guards={"soxl_avg": False})
    go(w, b, TT + 5 * MIN)
    chk("從沒開過:完全不動作、狀態檔裡沒有這個模組", (w.calls, "avg" in b.ctx.st, lt._avg_active(b.ctx.guards, "real", b.ctx.st)), ([], False, False))
    w, b = decided(0.3)
    b.ctx.mode = "paper"
    n = len(w.calls)
    go(w, b, w.now + 5 * MIN)
    chk("模擬模式:不動作", w.calls[n:], [])
    w, b = decided(0.3, guards={"soxl_avg_leverage": 5})
    chk("開倉前把槓桿設成 soxl_avg_leverage(已經是全倉就不動保證金模式)", ([c for c in w.calls if c[0] in ("leverage", "margin")], held(w)), ([("leverage", 5)], (10.0, 0.0)))
    w, b = start(0.3)
    w.margin = "isolated"
    go(w, b, TT + 5000)
    chk("逐倉 → 開倉前改成全倉", ([c for c in w.calls if c[0] in ("leverage", "margin")], held(w), w.margin), ([("margin", "CROSSED")], (10.0, 0.0), "cross"))
    w, b = start(0.3)
    w.margin, w.margin_locked = "isolated", True
    go(w, b, TT + 5000)
    chk("逐倉改不成全倉 → 不開倉並說明原因", (held(w), sent(w, "place_market"), b.av["last"]["no_add"], b.said("改不成全倉模式")), ((0.0, 0.0), [], "margin_type", 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    trip(w, b)
    t0 = w.now
    go(w, b, t0 + 61_000)
    n1 = len([1 for t, n in w.log if n == "close_market" and t >= t0])
    go(w, b, t0 + 2 * MIN)
    ts = [t for t, n in w.log if n == "close_market" and t >= t0]
    chk("M4 真的日虧損到上限:第一次看到斷路器的那一輪先不清倉,隔 5 秒自己重讀帳戶權益確認之後才清倉(只多幾秒)", (n1, len(ts), ts[0] - t0 <= 75_000), (0, 1, True))
    chk("帳戶斷路器清倉(kill_switch_flatten)清掉本模組的部位 = 停機:市價平倉、撤停損、給停機代號",
        (clean(w), (b.av["halt"] or {}).get("reason"), (b.av["halt"] or {}).get("code"), b.said("🛑 停機:帳戶斷路器清倉")), (True, "kill_switch", "2026-12-16", 1))
    b.ctx.ks_tripped = False
    next_day(w, b, 0.3)
    chk("斷路器解除後不會自己再進場(要恢復代號)", (clean(w), (b.av["halt"] or {}).get("code"), sent(w, "place_market")[1:]), (True, "2026-12-16", []))
    b.ctx.guards["soxl_avg_resume"] = "2026-12-16"
    next_day(w, b, 0.3)
    chk("設了恢復代號(重啟)之後才照常進場", (held(w), b.av["halt"]), ((10.0, 0.0), None))
    w, b = decided(0.3, guards={"kill_switch_flatten": False})
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.ks_tripped = True
    next_day(w, b, 0.5)
    chk("斷路器只擋新倉、不清倉的設定:部位與停損照舊、不加碼、不停機", (held(w), stops(w), b.av["halt"], b.av["last"]["no_add"]), ((10.0, 0.0), STOP20, None, "kill_switch"))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    w.child = [0.0]
    w.move(19.9)
    trip(w, b)
    go(w, b, w.now + 2 * MIN)
    chk("停損觸發但沒成交、帳戶斷路器也跳了 → 不管誰先(重掛停損發現價格已越過 / 斷路器確認),都是平倉並停機",
        (clean(w), (b.av["halt"] or {}).get("reason") in ("stop_crossed", "kill_switch"), b.said("🛑 停機")), (True, True, 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.guards["soxl_avg"] = False
    w.fail["close"] = lambda: "HTTP 429 slow" if w.now < CLOSE + 12 * MIN else None
    go(w, b, CLOSE + 11 * MIN)
    trip(w, b)
    go(w, b, CLOSE + 15 * MIN)
    chk("已經在平倉(關旗標,本來不用停機)時帳戶斷路器跳了 → 平完記成停機,原因 = 斷路器",
        (clean(w), (b.av["halt"] or {}).get("reason"), b.said("🛑 停機:帳戶斷路器清倉")), (True, "kill_switch", 1))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.guards["daily_loss_limit_pct"], b.ctx.st["day_start_equity"] = 10.0, 1000.0
    b.ctx.ks_tripped = True
    go(w, b, w.now + 3 * MIN)
    mid = (held(w), stops(w), b.av["closing"], b.av["halt"], b.said("可能是讀數錯誤觸發"), sent(w, "close_market"))
    b.ctx.ks_tripped = False
    next_day(w, b, 0.5)
    chk("M4 假斷路器(主程式的旗標跳了,模組重讀的帳戶權益正常)→ 不清倉、不停機,推播一次;旗標還在的期間不加碼,解除後照常",
        (mid, held(w), b.av["halt"], "ks" in b.av), (((10.0, 0.0), STOP20, None, None, 1, []), (16.66, 0.0), None, False))
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    b.ctx.guards["daily_loss_limit_pct"], b.ctx.st["day_start_equity"] = 10.0, 1000.0
    b.ctx.ks_tripped = True
    go(w, b, w.now + 1000)
    b.ctx.ks_tripped = False
    go(w, b, w.now + 2 * MIN)
    chk("M4 斷路器只跳一輪就解除 → 不清倉、不停機,推播一次", (held(w), stops(w), b.av["halt"], b.said("跳了一下就解除"), "ks" in b.av), ((10.0, 0.0), STOP20, None, 1, False))
    got = []
    for bad in ("fail", "zero"):
        w, b = decided(0.3)
        go(w, b, CLOSE + 10 * MIN)
        trip(w, b)
        t0, eq = w.now, w.equity
        if bad == "fail":
            w.fail["equity"] = lambda: E503 if w.now < t0 + 2 * MIN else None
        else:
            w.equity = 0.0
        go(w, b, t0 + 110_000)
        mid = (held(w), stops(w), b.av["closing"], b.av["halt"])
        w.equity = eq
        go(w, b, t0 + 4 * MIN)
        got.append((mid, clean(w), (b.av["halt"] or {}).get("reason")))
    chk("M4 重讀帳戶權益失敗(讀不到 / 讀到 0)→ 先不清倉(停損還在)、每輪再讀;讀得到而且日虧損仍然成立 → 才清倉並停機",
        got, [(((10.0, 0.0), STOP20, None, None), True, "kill_switch")] * 2)
    w, b = decided(0.3, equity=20.0)
    go(w, b, CLOSE + 10 * MIN)
    w.min_on_close = True
    b.ctx.guards["soxl_avg"], t0 = False, w.now
    go(w, b, t0 + 3 * MIN, px=24.0)
    n1 = len([1 for t, n in w.log if n == "close_market" and t >= t0])
    trip(w, b)
    t1 = w.now
    go(w, b, t1 + 90_000, px=24.0)
    ts = [t for t, n in w.log if n == "close_market" and t >= t1]
    chk("H1 平倉單被 -4164 拒絕後在等 10 分鐘,這時帳戶斷路器(確認後)要清倉 → 不被這個等待拖住,確認完馬上再送一次;原因改成斷路器",
        (n1, len(ts), bool(ts) and ts[0] - t1 <= 75_000, b.av["closing"]["halt"], b.av["closing"]["reason"]), (1, 1, True, True, "kill_switch"))
    w, b = start(0.3, now=OPEN - 40 * MIN, px=100.0, guards={"soxl_b1": True, "soxl_avg": False}, b1=True)
    w.done[-1] = (*w.done[-1][:5], 100.0)
    b.tick()
    w.now = OPEN
    w.move(100.0, 100); b.tick()
    w.move(104.2); b.tick()
    go(w, b, w.now + MIN, px=104.2)
    b1_pos, b1_stops = held(w), stops(w)
    b.ctx.guards.update(soxl_b1=False, soxl_avg=True)
    n = len(w.calls)
    go(w, b, CLOSE - 5000, px=104.2)
    chk("互斥:soxl_b1 還有部位時,本模組完全不送單不撤單(B1 的停損沒被當成外來的單撤掉);B1 照常管理到收盤",
        (b1_pos, b1_stops, [c for c in w.calls[n:] if c[0] in ("place_market", "close_market", "place_stop", "cancel")], stops(w), b.av.get("last_ok")),
        ((1.0, 0.0), [("LONG", "SELL", 96.0, 1.0)], [], [("LONG", "SELL", 96.0, 1.0)], None))
    go(w, b, CLOSE + 30_000, px=104.2)
    mid = (held(w), stops(w), bool(B.needs_tick(b.ctx.st)), sent(w, "place_market"))
    go(w, b, CLOSE + 3 * MIN, px=104.2)
    chk("互斥:B1 16:00 平倉、對完帳之後,本模組在視窗內補做當天的決策",
        (mid, held(w), stops(w), b.av["last_ok"], bool(B.needs_tick(b.ctx.st)), b.ctx.st["b1"]["n_closed"]),
        (((0.0, 0.0), [], True, []), (2.87, 0.0), [("LONG", "SELL", stop_px(2.87, 104.2), 2.87)], "2026-12-16", False, 1))
    b.ctx.guards.update(soxl_b1=True, soxl_avg=False)
    pre = bool(lt._b1_yields(b.ctx))
    w.fail["close"] = [E503, E503]
    go(w, b, w.now + 20_000, px=104.2)
    chk("互斥:本模組還在收尾時 B1 不動作(不接手部位、不撤本模組的停損)",
        (pre, bool(lt._b1_yields(b.ctx)), held(w), len(w.algos), [e["type"] for e in b.events if e["type"] in ("b1_takeover", "b1_stray_order")]), (True, True, (2.87, 0.0), 1, []))
    go(w, b, w.now + 5 * MIN, px=104.2)
    chk("互斥:本模組關旗標後平倉、撤單、收工,之後 B1 才接回去(沒有東西可以接手)",
        (clean(w), bool(A.holding(b.ctx.st)), bool(lt._b1_yields(b.ctx)), b.said("已全部平倉、沒有掛單:策略已關閉"), [e["type"] for e in b.events if e["type"] == "b1_takeover"]),
        (True, False, False, 1, []))
    w, b = decided(0.3, guards={"soxl_b1": True}, b1=True)
    chk("兩個旗標同時為 true(設定錯誤):兩個模組都不開新倉", (held(w), w.algos, "b1" in b.ctx.st, b.av["last"]["no_add"]), ((0.0, 0.0), {}, False, "b1_conflict"))
    w, b = decided(0.3)
    b.ctx.guards["soxl_b1"] = True
    next_day(w, b, 0.5)
    chk("設定錯誤時既有部位照常管理(不加碼、停損照掛)", (held(w), stops(w), b.av["last"]["no_add"]), ((10.0, 0.0), STOP20, "b1_conflict"))

def covered(w, b):
    for s in A.SIDES:
        q = w.pos[s][0]
        sp = (b.av.get("stop") or {}).get(s)
        if q > 0 and not (sp and sp.get("none")) and sum(a["quantity"] for a in w.algos.values() if a["positionSide"] == s) < q - 1e-9:
            return False
    return True


def snapshot(setup):
    import copy
    w0, b0 = setup()
    tgt = TARGET[0]

    def again():
        A._YF.clear()
        A.advice, TARGET[0] = fake_advice, tgt
        w, b = copy.deepcopy((w0, b0))
        b.ctx.emit = b.events.append
        return w, b
    return again


def crash_run(setup, px, n, secs=360):
    w, b = setup()
    w.n_hooks, w.crash_at = 0, n
    crashed, naked, worst, was, end = False, 0.0, 0.0, True, w.now + secs * 1000
    while w.now < end:
        step = min(A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 60), max(0.001, (end - w.now) / 1000.0))
        w.move(px, max(1, int(step * 1000)))
        naked = 0.0 if was else naked + step
        worst = max(worst, naked)
        try:
            b.tick()
        except Crash:
            crashed = True
            b.restart()
        was = covered(w, b)
    return crashed, w, b, worst


def day2(target, px0=30.0):
    def setup():
        w, b = decided(0.3)
        go(w, b, CLOSE + 3 * MIN)
        w.close_day()
        TARGET[0] = target
        go(w, b, D2["close_ms"] - 60_000 - 3 * MIN, cap=600)
        return w, b
    return setup


def day1(target):
    def setup():
        w, b = start(target, now=TT - 3 * MIN)
        return w, b
    return setup


def stopout():
    w, b = decided(0.3)
    go(w, b, CLOSE + 10 * MIN)
    return w, b


if section("當機"):
    total = 0
    for label, setup, px, exp, alt in (
            ("開倉", day1(0.3), 30.0, ((10.0, 0.0), STOP20), ((0.0, 0.0), [])),
            ("加碼", day2(0.5), 30.0, ((16.66, 0.0), [("LONG", "SELL", stop_px(16.66, 30.0), 16.66)]), ((10.0, 0.0), STOP20)),
            ("減倉", day2(0.2), 30.0, ((6.66, 0.0), [("LONG", "SELL", stop_px(6.66, 30.0), 6.66)]), None),
            ("反向", day2(-0.3), 30.0, ((0.0, 10.0), [("SHORT", "BUY", 40.0, 10.0)]), ((0.0, 0.0), [])),
            ("平倉", day2(0.0), 30.0, ((0.0, 0.0), []), None), ("不動但換停損", day2(0.33), 33.0, ((10.0, 0.0), [("LONG", "SELL", 23.0, 10.0)]), None),
            ("停損成交 → 停機", stopout, 19.9, ((0.0, 0.0), []), None)):
        setup = snapshot(setup)
        _, w0, b0, _ = crash_run(setup, px, None)
        base, hooks, bad, naked_max, n_crash, skipped = (held(w0), stops(w0)), w0.n_hooks, [], 0.0, 0, 0
        for n in range(1, hooks + 1):
            crashed, w, b, worst = crash_run(setup, px, n)
            n_crash += crashed
            naked_max = max(naked_max, worst)
            got = (held(w), stops(w))
            if alt is not None and got == alt and b.av["last"]["no_add"] == "unknown":
                skipped, got = skipped + 1, exp
            if got != exp or max(w.accepted.values(), default=0) > 1 or b.av.get("plan") or b.av.get("closing") or worst > 40 \
                    or (label.startswith("停損") and not b.av.get("halt")):
                bad.append((n, got, max(w.accepted.values(), default=0), worst))
        total += n_crash
        chk(f"當機重啟({label}):在 {hooks} 個呼叫點逐一當機,結果都和沒當機一樣(只有開倉單送出那一刻當機是「當天不加」)、沒有重複下單、沒有長時間裸倉(最長 {naked_max:.0f} 秒)",
            (base, bad[:3], n_crash, skipped), (exp, [], hooks, 0 if alt is None else 1))
    chk("當機重啟:確實每個呼叫點都當過", total > 200, True)

if section("接線"):
    import tempfile, time as _time
    _c = lambda g, st: [types.SimpleNamespace(guards=g, mode="real", st=st, bx=types.SimpleNamespace(clock_offset_ms=0, time_offset_ms=0))]
    _t = lt._srv_now_ms
    lt._srv_now_ms = lambda bx: TT - 30_000
    chk("主迴圈間隔:沒開這個模組完全不變;開了 → T 準時醒來", (lt._sleep_s(_c(dict(G.DEFAULTS), {"settle_pending": [1]}), 60), round(lt._sleep_s(_c(GUARDS, {}), 60), 1)), (60, 30.2))
    w, b = decided(0.3)
    lt._srv_now_ms = lambda bx: D2["close_ms"] - 60_000 - 15 * MIN - 4000
    chk("主迴圈間隔:T − 15 分鐘準時醒來;旗標已關但還在收尾也照樣算;B1 還沒收工時用 B1 的節奏(本模組不另外加快)",
        (round(lt._sleep_s(_c(GUARDS, b.ctx.st), 60), 1), lt._sleep_s(_c({**GUARDS, "soxl_avg": False}, {**b.ctx.st, "avg": {**b.av, "urgent": True}}), 60),
         lt._sleep_s(_c(GUARDS, {**b.ctx.st, "avg": {**b.av, "urgent": True}, "b1": {"day": {"date": "x", "close_ms": 0}}}), 60)), (4.2, 5.0, 15.0))
    lt._srv_now_ms = _t

    class _Stop(BaseException):
        pass

    def boot(fails, guards=None, st=None, err="timeout"):
        n, push, keep = [0], [], {k: getattr(lt, k) for k in ("_init_equity_baseline", "_startup_clock_check", "_startup_reconcile", "symbol_filters", "Binance",
                                                               "load_state", "discord_push", "time", "LOG_DIR", "_load_config_and_lanes")}

        def eq(*a):
            n[0] += 1
            if n[0] <= fails:
                raise RuntimeError(err)

        def rec(*a):
            raise _Stop()
        lt._init_equity_baseline, lt._startup_clock_check, lt._startup_reconcile = eq, (lambda *a: None), rec
        lt.symbol_filters, lt.Binance, lt.load_state = (lambda: {}), (lambda *a: types.SimpleNamespace()), (lambda p: json.loads(json.dumps(st or {})))
        lt.discord_push, lt.time = (lambda wh, m: push.append(m)), types.SimpleNamespace(sleep=lambda s: None, time=_time.time)
        lt._load_config_and_lanes = lambda sp, mode=None: ([], {**G.DEFAULTS, **(guards or {})}, [], set())
        try:
            with contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as lt.LOG_DIR:
                lt._bootstrap([], "real", "", "", "", "")
        except _Stop:
            r = "啟動"
        except RuntimeError:
            r = "退出"
        finally:
            for k, v in keep.items():
                setattr(lt, k, v)
        return r, n[0], push
    w, b = decided(0.3)
    HELD = json.loads(json.dumps(b.ctx.st))
    r1, r2, r3, r4 = boot(3, {"soxl_avg": True}), boot(99, {"soxl_avg": True}), boot(60, {"soxl_avg": True}, HELD), boot(60, {}, HELD)
    chk("開機讀帳戶失敗:模組開著 → 重試,約 2 分鐘後才退出;還有部位 / 停損 → 一直重試並推播一次(旗標已關也一樣)",
        (r1[:2], r2[:2], r3[:2], r4[:2], [sum("[SOXL AVG] ⚠️ 重新啟動後一直讀不到帳戶" in m for m in r[2]) for r in (r1, r2, r3, r4)]),
        (("啟動", 4), ("退出", 12), ("啟動", 61), ("啟動", 61), [0, 0, 1, 1]))
    chk("開機讀帳戶失敗:沒用這個模組 → 維持原本行為(退出)", boot(1)[:2], ("退出", 1))
    chk("開機:soxl_avg 與 soxl_b1 同時為 true → 推播設定衝突(兩個模組都不開新倉);只開一個 → 不推",
        [sum("設定衝突:soxl_avg 與 soxl_b1 同時為 true" in m for m in boot(0, g)[2]) for g in ({"soxl_avg": True, "soxl_b1": True}, {"soxl_avg": True}, {"soxl_b1": True})], [1, 0, 0])

    def loop(guards, st, rounds=3):
        n, keep = [0], {k: getattr(lt, k) for k in ("_bootstrap", "_tick", "_sleep_s", "discord_push", "time")}
        ctx = types.SimpleNamespace(guards=guards, mode="real", st=st, bx=None, acct_tag="", emit=lambda e: None, webhook="")

        def tick(c):
            n[0] += 1
            if n[0] >= rounds:
                raise _Stop()
            raise OSError("disk full")
        lt._bootstrap, lt._tick, lt._sleep_s, lt.discord_push = (lambda *a, **k: ctx), tick, (lambda c, s: 0), (lambda *a: None)
        try:
            lt.run([], "real", "", "", "")
        except (_Stop, OSError):
            pass
        finally:
            for k, v in keep.items():
                setattr(lt, k, v)
        return n[0]
    with contextlib.redirect_stdout(io.StringIO()):
        got = (loop({"soxl_avg": True}, {}), loop({}, HELD), loop({}, {}))
    chk("每輪出錯:模組開著(或還有部位要管)→ 程式繼續跑;沒用 → 維持原本行為(退出)", got, (3, 3, 1))
    w, b = start(0.3)
    td = tempfile.mkdtemp()
    keep = {k: getattr(lt, k) for k in ("_drain_bot_commands", "_drain_userstream", "_refresh_clock_offset", "_reconcile_pending", "_refresh_equity", "_check_kill_switch",
                                         "_check_bot_kill_switch", "_refresh_equity_paper", "save_state", "_avg_api", "_b1_api", "_srv_now_ms")}
    real_avg_api, real_b1_api, saved = lt._avg_api, lt._b1_api, []
    for k in ("_drain_bot_commands", "_refresh_clock_offset", "_reconcile_pending", "_refresh_equity", "_check_kill_switch", "_check_bot_kill_switch"):
        setattr(lt, k, lambda c: None)
    lt._drain_userstream, lt._refresh_equity_paper, lt.save_state = (lambda c: {}), (lambda c, d: None), (lambda p, st: saved.append(json.dumps(st)))

    def _mk(real):
        def make():
            api = b._api(real)
            api.yahoo = w.yahoo
            return api
        return make
    lt._avg_api, lt._b1_api, lt._srv_now_ms = _mk(real_avg_api), _mk(real_b1_api), (lambda bx: w.now)
    c = b.ctx
    for k, v in dict(state_path=os.path.join(td, "s.json"), hb_path=os.path.join(td, "hb.json"), reserved_symbols=set(), reserved_sides={}, fp={}, bot_day_pnl=None,
                     bot_day_limit=None).items():
        setattr(c, k, v)
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            while w.now < TT + 5000:
                lt.time = T.FakeTime(w)
                w.move(30.0, max(1, int(lt._sleep_s([c], 60) * 1000)))
                lt._tick(c)
            hb = json.load(open(c.hb_path, encoding="utf-8"))
    finally:
        for k, v in keep.items():
            setattr(lt, k, v)
    held0, stops0 = held(w), stops(w)
    c.guards.update(soxl_b1=True, soxl_avg=False)
    w.fail["close"] = [E503, E503]
    for k in ("_drain_bot_commands", "_refresh_clock_offset", "_reconcile_pending", "_refresh_equity", "_check_kill_switch", "_check_bot_kill_switch"):
        setattr(lt, k, lambda c: None)
    lt._drain_userstream, lt._refresh_equity_paper, lt.save_state = (lambda c: {}), (lambda c, d: None), (lambda p, st: None)
    lt._avg_api, lt._b1_api, lt._srv_now_ms = _mk(real_avg_api), _mk(real_b1_api), (lambda bx: w.now)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(30):
                lt.time = T.FakeTime(w)
                w.move(30.0, 5000)
                lt._tick(c)
    finally:
        for k, v in keep.items():
            setattr(lt, k, v)
    chk("真的 _tick:本模組收尾時 B1 不動作(不接手、不撤單),收完之後 B1 才開始跑", (clean(w), [e["type"] for e in b.events if e["type"] in ("b1_takeover", "b1_stray_order")],
                                                             "b1" in c.st, bool(A.holding(c.st))), (True, [], True, False))
    chk("真的 _tick:T 準時決策、開倉、掛停損;每輪存檔;heartbeat 帶 soxl_avg 摘要;console 那一行有持倉",
        (held0, stops0, len(saved) > 3, hb["soxl_avg"]["last_ok"], hb["soxl_avg"]["book"]["LONG"]["qty"], "SOXL AVG 持倉 LONG 10(上次決策 2026-12-16)" in out.getvalue(),
         "SOXL AVG 空手(上次決策 None)" in out.getvalue()), ((10.0, 0.0), STOP20, True, "2026-12-16", 10.0, True, True))

viol, kinds, checked, n_dec = [], {"停機": 0, "部位以交易所為準": 0, "調整沒做完": 0, "狀態檔遺失": 0}, 0, 0
FUZZ_DAYS = [B.session(date(2026, 12, k)) for k in (16, 17, 18, 21)]
FUZZ_FROM = int(os.environ.get("AVG_FUZZ_FROM", "0"))
for seed in range(FUZZ_FROM, FUZZ_FROM + int(os.environ.get("AVG_FUZZ", "40")) if section("隨機") else 0):
    rng = random.Random(seed)
    w, b = start(0.0, now=OPEN)
    w.tids = rng.random() < 0.5
    p, lagmax, odd = rng.choice([0.0, 0.05, 0.2]), rng.choice([0, 0, 3000, 20_000]), rng.random() < 0.5
    on = [True]
    flaky = lambda errs: (lambda: rng.choice(errs) if on[0] and rng.random() < p else None)
    w.lag = lambda: rng.randint(0, lagmax) if on[0] and lagmax else 0
    for k in ("klines", "position", "algo_query", "algos", "trades", "equity", "query", "ticker", "yahoo"):
        w.fail[k] = flaky([E503, "HTTP 429 slow", ERESET])
    for k in ("place", "cancel", "close", "open"):
        w.fail[k] = flaky([E503, "HTTP 429 slow", EHARD, ERESET])
    for k in ("place_after", "close_after", "cancel_after", "open_after", "save"):
        w.fail[k] = flaky([E503, ERESET])
    px, vol, reset, naked, was, cap, forced = 30.0, rng.choice([0.002, 0.006, 0.015]), False, 0.0, True, {s: 0.0 for s in A.SIDES}, False
    for ses in FUZZ_DAYS:
        TARGET[0] = rng.choice([0.0, 0.3, 0.5, -0.3, 0.12, -0.05, 0.33, 0.3, -0.4, 0.07])
        crash_day = rng.random() < 0.12
        while w.now < ses["close_ms"] + 6 * MIN:
            quiet = w.now < ses["close_ms"] - 25 * MIN
            mine = sorted(c for c, o in (b.av.get("orders") or {}).items() if o["kind"] == "sl" and not o["final"])
            same = bool(b.av.get("book")) and all(abs(w.pos[s][0] - b.av["book"][s]["qty"]) < 1e-9 for s in A.SIDES) \
                and sorted(a["clientAlgoId"] for a in w.algos.values()) == mine
            step = 1500.0 if quiet and same and not (b.av.get("urgent") or b.av.get("near")) else A.next_wake_s(b.ctx.st, b.ctx.guards, "real", w.now, 60)
            px = max(1.0, round(px * (1 + rng.gauss(0, vol * (3 if quiet else 0.3))), 2))
            if crash_day and quiet and rng.random() < 0.2:
                px, crash_day = max(1.0, round(px * rng.choice([0.55, 1.6]), 2)), False
            w.move(px, max(1, int(step * 1000)))
            naked = 0.0 if was else naked + step
            if odd and on[0]:
                w.slow_child, w.slow_part = rng.choice([0, 0, 4000, 15_000]), rng.choice([0, 0.5])
                if rng.random() < 0.03:
                    w.child = [rng.choice([0.0, 0.3, 0.7])]
                if rng.random() < 0.005:
                    w.no_child = 1
                if rng.random() < 0.004:
                    w.slow_child = 10 ** 9
                if rng.random() < 0.002:
                    b.ctx.st, reset = {"pos": {}}, True
                if rng.random() < 0.004 and any(held(w)):
                    ps = "LONG" if w.pos["LONG"][0] else "SHORT"
                    w._trade(B.EXIT[ps], ps, round(w.pos[ps][0] * rng.choice([0.5, 1.0]), 2))
                    forced = True
            b.tick()
            for s in A.SIDES:
                for src in (b.av.get("plan"), b.av.get("last")):
                    cap[s] = max(cap[s], ((src or {}).get("want") or {}).get(s, 0.0))
                if reset:
                    cap[s] = max(cap[s], w.pos[s][0])
            was = covered(w, b)
            if naked > (300 if p or lagmax or odd else 45):
                viol.append((seed, "沒有停損太久", naked, dict(w.pos), stops(w))); break
            if any(w.pos[s][0] > cap[s] + 1e-9 for s in A.SIDES):
                viol.append((seed, "超量", dict(w.pos), cap)); break
            h = b.av.get("halt")
            if h and rng.random() < 0.3:
                b.ctx.guards["soxl_avg_resume"] = h["code"]
        n_dec += b.av.get("last_ok") == ses["date"]
        if ses["date"] in w.sess and w.done[-1][0] != ses["date"]:
            w.close_day()
    on[0] = False
    w.slow_child, w.child, w.no_child = 0, [], 0
    b.ctx.guards["soxl_avg"] = False
    go(w, b, w.now + 12 * MIN)
    if not clean(w) or A.holding(b.ctx.st):
        viol.append((seed, "沒收乾淨", dict(w.pos), stops(w), b.av.get("closing"), {c: (o["kind"], o["st"]) for c, o in b.av.get("orders", {}).items() if not o["final"]}))
    if max(w.accepted.values(), default=0) > 1:
        viol.append((seed, "重複送單", [c for c, n in w.accepted.items() if n > 1]))
    recs = b.av.get("closed") or []
    if recs and not reset and all(c.get("src") == "trades" for c in recs) and b.av["n_closed"] == len(recs):
        checked += 1
        if abs(b.av["cum_pnl"] - w.truth()) > 1e-6:
            viol.append((seed, "損益對不上", b.av["cum_pnl"], w.truth(), forced))
    for k, word in (("停機", "🛑 停機"), ("部位以交易所為準", "已改以交易所的部位為準"), ("調整沒做完", "沒有完全做完")):
        kinds[k] += b.said(word)
    kinds["狀態檔遺失"] += reset
if section("隨機") and int(os.environ.get("AVG_FUZZ", "40")):
    chk(f"隨機測試:4 個交易日 × API 失敗 + 讀數延遲 + 部分成交 + 強制減倉 + 狀態檔遺失,不變式成立({kinds};完成決策 {n_dec} 天;核對損益 {checked} 組)", viol[:3], [])

bad = [c for c in CASES if not c[1]]
for c in CASES:
    print(("  ok  " if c[1] else "  XX  ") + c[0] + ("" if c[1] else "  " + c[2]))
print(f"soxl_avg selftest: {len(CASES) - len(bad)}/{len(CASES)} 通過")
sys.exit(1 if bad else 0)
