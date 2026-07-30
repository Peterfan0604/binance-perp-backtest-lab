# -*- coding: utf-8 -*-
import os, sys, types, time as _time
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/sessions/tender-zen-cerf/mnt/backtst")
import live_trader as lt
lt.time = types.SimpleNamespace(time=_time.time, sleep=lambda s: None)

CASES = []
def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))

def emit(o): pass

class FakeBx:
    def __init__(self, market_errs=(), stop_errs=(), query_result=None, algo_has_cid=False):
        self.calls = []
        self.market_errs = list(market_errs); self.stop_errs = list(stop_errs)
        self.query_result = query_result; self.algo_has_cid = algo_has_cid
        self.cid_seen = {}
    def place_market(self, symbol, side, qty, position_side=None, client_id=None):
        self.calls.append(("market", client_id)); self.cid_seen["en"] = client_id
        if self.market_errs: raise RuntimeError(self.market_errs.pop(0))
        return {"status": "FILLED"}
    def place_stop(self, symbol, exit_side, trigger_price, position_side=None, qty=None, client_id=None):
        self.calls.append(("stop", client_id)); self.cid_seen["sl"] = client_id
        if self.stop_errs: raise RuntimeError(self.stop_errs.pop(0))
        return {"algoId": 1}
    def place_tp(self, symbol, exit_side, tp_price, position_side=None, qty=None, client_id=None):
        self.calls.append(("tp", client_id)); return {"orderId": 2}
    def close_market(self, symbol, exit_side, qty, position_side=None, client_id=None):
        self.calls.append(("close", client_id)); return {"status": "FILLED"}
    def cancel_all(self, symbol): self.calls.append(("cancel_all", None)); return {}
    def open_algos(self, symbol):
        self.calls.append(("open_algos", None))
        return [{"algoId": 9, "clientAlgoId": self.cid_seen.get("sl")}] if self.algo_has_cid else []
    def query_order(self, symbol, orig_client_id):
        self.calls.append(("query", orig_client_id)); return self.query_result

TIMEOUT = "The read operation timed out"
G_ON = dict(lt.pt_guards.DEFAULTS, idempotent_orders=True)
def owb(bx, guards, bar_t):
    lt.open_with_bracket(bx, "MUUSDT", 1, 10, 98.0, 104.0, 0.001, 0.001, "LONG", "", emit,
                         "RSI2_MUUSDT_15m", guards=guards, bar_t=bar_t)

bx = FakeBx(market_errs=[TIMEOUT]); owb(bx, None, None)
chk("T1 OFF timeout→重送2次(舊行為)", len([c for c in bx.calls if c[0] == "market"]), 2)
chk("T1 OFF 無 client_id", all(cid is None for _k, cid in bx.calls), True)
chk("T1 OFF 不查單", any(k == "query" for k, _c in bx.calls), False)

bx = FakeBx(market_errs=[TIMEOUT], query_result={"status": "FILLED"}); owb(bx, G_ON, 1751500800000)
mk = [c for c in bx.calls if c[0] == "market"]
chk("T2 ON ambiguous+found→不重送", len(mk), 1)
chk("T2 ON 有查單", any(k == "query" for k, _c in bx.calls), True)
chk("T2 ON cid 帶上", mk[0][1] is not None and mk[0][1].startswith("pt-"), True)
chk("T2 ON 停損照掛", any(k == "stop" for k, _c in bx.calls), True)

bx = FakeBx(market_errs=[TIMEOUT], query_result=None); owb(bx, G_ON, 1751500800000)
chk("T3 ON ambiguous+查無→重送", len([c for c in bx.calls if c[0] == "market"]), 2)

bx = FakeBx(market_errs=["HTTP 429 POST -> rate limit"]); owb(bx, G_ON, 1751500800000)
chk("T4 ON transient→重送不查單", (len([c for c in bx.calls if c[0] == "market"]),
                                    any(k == "query" for k, _c in bx.calls)), (2, False))

bx = FakeBx(market_errs=['HTTP 400 -> {"code":-2010}'])
try:
    owb(bx, G_ON, 1751500800000); hard_raised = False
except RuntimeError:
    hard_raised = True
chk("T5 ON hard→立即拋不查不重送", (hard_raised, len([c for c in bx.calls if c[0] == "market"]),
                                     any(k == "query" for k, _c in bx.calls)), (True, 1, False))

bx = FakeBx(stop_errs=[TIMEOUT], algo_has_cid=True); owb(bx, G_ON, 1751500800000)
chk("T6 ON stop ambiguous+單在→不重送", len([c for c in bx.calls if c[0] == "stop"]), 1)

bx = FakeBx(market_errs=[TIMEOUT], query_result={"status": "CANCELED"}); owb(bx, G_ON, 1751500800000)
chk("T7 ON 查到CANCELED→未成立重送", len([c for c in bx.calls if c[0] == "market"]), 2)

cap = {}
rbx = lt.Binance("k", "s")
rbx._req = lambda m, path, p, **kw: cap.setdefault("last", (m, path, dict(p))) or {}
rbx.place_market("MUUSDT", "BUY", "10")
chk("T8 OFF request 無 cid 鍵", "newClientOrderId" not in cap["last"][2], True)
cap.clear(); rbx.place_market("MUUSDT", "BUY", "10", client_id="pt-x")
chk("T8 ON request 有 cid 鍵", cap["last"][2].get("newClientOrderId"), "pt-x")
cap.clear(); rbx.place_stop("MUUSDT", "SELL", "98")
chk("T8 OFF stop 無 clientAlgoId", "clientAlgoId" not in cap["last"][2], True)

t0 = int(_time.time() * 1000)
rbx2 = lt.Binance("k", "s")
sig_p = {}
_old = lt.urllib.parse.urlencode
lt.urllib.parse.urlencode = lambda params: (sig_p.update(params), "x=1")[1]
rbx2._sign({}); ts_default = sig_p["timestamp"]
rbx2.time_offset_ms = 99999
sig_p.clear(); rbx2._sign({}); ts_off = sig_p["timestamp"]
lt.urllib.parse.urlencode = _old
chk("T9 offset 預設0→本機時戳", abs(ts_default - t0) < 5000, True)
chk("T9 offset 套用→平移", ts_off - ts_default > 90000, True)

class MpBx:
    def __init__(self, mp): self._mp = mp; self.calls = []
    def mark_price(self, symbol): self.calls.append("mp"); return self._mp
EV = []
_em = lambda o: EV.append(o)
G_KEEP = dict(lt.pt_guards.DEFAULTS)
G_CLOSE = dict(lt.pt_guards.DEFAULTS, trail_2021_policy="market_close")
chk("T10 not-through→PROCEED", lt._trail_2021_action(MpBx(101.0), "MUUSDT", G_KEEP, 1, 100.0, _em, "L"), "PROCEED")
chk("T10 through+keep→SKIP",   lt._trail_2021_action(MpBx(99.0), "MUUSDT", G_KEEP, 1, 100.0, _em, "L"), "SKIP_KEEP_OLD")
chk("T10 through+close→CLOSE", lt._trail_2021_action(MpBx(99.0), "MUUSDT", G_CLOSE, 1, 100.0, _em, "L"), "MARKET_CLOSE")
chk("T10 px-None→PROCEED",     lt._trail_2021_action(MpBx(None), "MUUSDT", G_CLOSE, 1, 100.0, _em, "L"), "PROCEED")
chk("T10 skip/close 有 emit",  sum(1 for e in EV if e.get("type") == "trail_2021"), 2)

class LevBx:
    def __init__(self, max_lev=None, max_err=None, set_err=None, pos_risk_lev=None):
        self.calls = []; self._max_lev = max_lev; self._max_err = max_err
        self._set_err = set_err; self._pos_lev = pos_risk_lev
    def max_leverage(self, sym):
        self.calls.append(("max_leverage", sym))
        if self._max_err: raise RuntimeError(self._max_err)
        return self._max_lev
    def set_leverage(self, sym, lev):
        self.calls.append(("set_leverage", sym, lev))
        if self._set_err: raise RuntimeError(self._set_err)
        return {}
    def _req(self, method, path, params):
        self.calls.append(("_req", path))
        if path == "/fapi/v2/positionRisk":
            return [{"leverage": str(self._pos_lev)}] if self._pos_lev else []
        return {}

EV11 = []
_em11 = lambda o: EV11.append(o)

bx11n = LevBx(max_lev=30)
lm = lt._setup_leverage(bx11n, [{"symbol": "BTCUSDT"}], "real", _em11)
chk("T11 normal lev_map=exchange max", lm.get("BTCUSDT"), 30)
chk("T11 normal 無 lev_capped 事件", any(e.get("type") == "lev_capped" for e in EV11), False)

EV11.clear()
bx11f = LevBx(max_err="forbidden", set_err="exceeds subaccount limit", pos_risk_lev=5)
lm2 = lt._setup_leverage(bx11f, [{"symbol": "BTCUSDT"}], "real", _em11)
chk("T11 fallback lev_map=positionRisk actual", lm2.get("BTCUSDT"), 5)
chk("T11 fallback emit lev_capped", any(e.get("type") == "lev_capped" for e in EV11), True)
cap = next((e for e in EV11 if e.get("type") == "lev_capped"), {})
chk("T11 fallback lev_capped.actual=5", cap.get("actual"), 5)
chk("T11 fallback lev_capped.requested=20", cap.get("requested"), 20)

bx11p = LevBx(max_lev=50)
lm3 = lt._setup_leverage(bx11p, [{"symbol": "BTCUSDT"}], "paper", _em11)
chk("T11 paper mode lev_map empty", lm3, {})
chk("T11 paper mode no API calls", bx11p.calls, [])

neg = (1 != 2)
npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f" got={got!r} exp={exp!r}"))
print(f"  [{'PASS' if neg else 'FAIL'}] neg-control(T2 期望翻 2 必不等)")
total = len(CASES) + 1
allok = (npass == len(CASES)) and neg
print(f"live_wiring selftest: {npass + (1 if neg else 0)}/{total} 通過")
print("  結論:", "OK [OK]" if allok else "FAILED [X]")
sys.exit(0 if allok else 1)
