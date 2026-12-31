# -*- coding: utf-8 -*-
import io, os, sys, types, urllib.error
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_trader as lt
import pt_rategate as R

CASES = []
def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))

SLEEPS = []
_real_time = lt.time
lt.time = types.SimpleNamespace(time=_real_time.time, monotonic=_real_time.monotonic,
                                sleep=lambda s: SLEEPS.append(s))


class FakeResp:
    def __init__(self, body, headers=None):
        self._body = (body if isinstance(body, bytes) else str(body).encode())
        self.headers = headers or {}
    def read(self):
        return self._body
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False


def make_http_error(code, headers=None, detail="{}"):
    return urllib.error.HTTPError("http://x", code, "err", headers or {}, io.BytesIO(detail.encode()))


class Urlopen:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
    def __call__(self, req, timeout=None):
        self.calls += 1
        if not self.script:
            return FakeResp('{"ok":1}')
        kind, payload = self.script.pop(0)
        if kind == "ok":
            return FakeResp(payload[0], payload[1])
        raise payload


def fresh_bx(cfg=None, clock=None):
    bx = lt.Binance("k", "s")
    bx.gate = R.RateGate(clock=clock or _real_time.monotonic)
    bx.rl_cfg = dict(R.RL_DEFAULTS, **(cfg or {}))
    bx.emit = None
    return bx


class Clk:
    def __init__(self, t=1000.0): self.t = t
    def __call__(self): return self.t
    def advance(self, d): self.t += d

clk = Clk()
bx = fresh_bx(clock=clk)
uo = Urlopen([("err", make_http_error(418, {"Retry-After": "30"}))])
lt.urllib.request.urlopen = uo
banned = False
try:
    bx._req("GET", "/fapi/v1/klines", {"symbol": "MUUSDT"}, signed=False)
except lt.RateLimitedError:
    banned = True
chk("T1 418→RateLimitedError", banned, True)
chk("T1 418 set banned", bx.gate.is_banned(), True)
chk("T1 cooldown≈30", round(bx.gate.remaining_ban_s(), 1), 30.0)
chk("T1 urlopen called once", uo.calls, 1)
calls_before = uo.calls
short = False
try:
    bx._req("GET", "/fapi/v1/premiumIndex", {"symbol": "MUUSDT"}, signed=False)
except lt.RateLimitedError:
    short = True
chk("T1 second call short-circuits", short, True)
chk("T1 urlopen NOT called during cooldown", uo.calls, calls_before)
clk.advance(31.0)
uo.script = [("ok", ('{"ok":1}', {}))]
res = bx._req("GET", "/fapi/v1/premiumIndex", {"symbol": "MUUSDT"}, signed=False)
chk("T1 recovered after expiry", res, {"ok": 1})

SLEEPS.clear()
bx = fresh_bx()
uo = Urlopen([("err", make_http_error(429, {})), ("ok", ('{"done":1}', {}))])
lt.urllib.request.urlopen = uo
res = bx._req("GET", "/fapi/v1/klines", {"symbol": "MUUSDT"}, signed=False)
chk("T2 429 read retried→success", res, {"done": 1})
chk("T2 429 slept backoff 8", SLEEPS and SLEEPS[0], 8.0)
chk("T2 429 urlopen twice", uo.calls, 2)

SLEEPS.clear()
bx = fresh_bx()
uo = Urlopen([("err", make_http_error(418, {"Retry-After": "20"}))])
lt.urllib.request.urlopen = uo
raised = False
try:
    bx._req("POST", "/fapi/v1/order", {"symbol": "MUUSDT", "side": "BUY"})
except lt.RateLimitedError:
    raised = True
chk("T3 POST 418→RateLimitedError", raised, True)
chk("T3 POST 418 NOT retried (1 send)", uo.calls, 1)
chk("T3 POST 418 set cooldown", bx.gate.is_banned(), True)

SLEEPS.clear()
bx = fresh_bx()
uo = Urlopen([("err", make_http_error(429, {}))])
lt.urllib.request.urlopen = uo
msg = None
try:
    bx._req("POST", "/fapi/v1/order", {"symbol": "MUUSDT", "side": "BUY"})
except lt.RateLimitedError:
    msg = "RATELIMITED"
except RuntimeError as e:
    msg = str(e)
chk("T4 POST 429 not retried (1 send)", uo.calls, 1)
chk("T4 POST 429 raises HTTP-format (idempotency 可分類)", msg is not None and "HTTP 429" in msg, True)
chk("T4 POST 429 no sleep (write never backs off)", SLEEPS, [])

SLEEPS.clear()
bx = fresh_bx()
uo = Urlopen([("err", make_http_error(429, {}))] * 10)
lt.urllib.request.urlopen = uo
gaveup = None
try:
    bx._req("GET", "/fapi/v1/klines", {"symbol": "MUUSDT"}, signed=False)
except RuntimeError as e:
    gaveup = str(e)
chk("T5 read 429 max 3 retries → 4 sends", uo.calls, 4)
chk("T5 read 429 exhausted raises HTTP 429", gaveup is not None and "HTTP 429" in gaveup, True)

clk2 = Clk()
lt._PUBLIC_GATE = R.RateGate(clock=clk2)
lt._PUBLIC_RL_CFG = dict(R.RL_DEFAULTS)
lt._PUBLIC_EMIT = None
uo = Urlopen([("err", make_http_error(418, {"Retry-After": "15"}))])
lt.urllib.request.urlopen = uo
pub_banned = False
try:
    lt._public_get(f"{lt.FAPI}/fapi/v1/klines", {"symbol": "MUUSDT", "interval": "15m"})
except lt.RateLimitedError:
    pub_banned = True
chk("T6 public_get 418→banned", (pub_banned, lt._PUBLIC_GATE.is_banned()), (True, True))
before = uo.calls
short2 = False
try:
    lt._public_get(f"{lt.FAPI}/fapi/v1/exchangeInfo", {})
except lt.RateLimitedError:
    short2 = True
chk("T6 public_get cooldown short-circuit", (short2, uo.calls), (True, before))

SLEEPS.clear()
bx = fresh_bx(cfg={"rate_limit_respect_retry_after": False})
uo = Urlopen([("err", make_http_error(429, {"Retry-After": "25"})), ("ok", ('{"d":1}', {}))])
lt.urllib.request.urlopen = uo
bx._req("GET", "/fapi/v1/klines", {"symbol": "MUUSDT"}, signed=False)
slept_off = SLEEPS[0] if SLEEPS else None
SLEEPS.clear()
bx = fresh_bx()
uo = Urlopen([("err", make_http_error(429, {"Retry-After": "25"})), ("ok", ('{"d":1}', {}))])
lt.urllib.request.urlopen = uo
bx._req("GET", "/fapi/v1/klines", {"symbol": "MUUSDT"}, signed=False)
slept_on = SLEEPS[0] if SLEEPS else None
chk("FI respect-on 睡 Retry-After 25", slept_on, 25.0)
chk("FI respect-off 睡 backoff 8", slept_off, 8.0)
FI_RED = (slept_on != slept_off)

neg = (uo.calls != 99)

npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f" got={got!r} exp={exp!r}"))
print(f"  [{'PASS' if FI_RED else 'FAIL'}] 失敗注入-red(respect_retry_after off 改變睡眠 {slept_on}→{slept_off})")
print(f"  [{'PASS' if neg else 'FAIL'}] neg-control")
total = len(CASES) + 2
allok = (npass == len(CASES)) and FI_RED and neg
print(f"rl1_wiring selftest: {npass + (1 if FI_RED else 0) + (1 if neg else 0)}/{total} 通過")
print("  結論:", "OK [OK]" if allok else "FAILED [X]")
sys.exit(0 if allok else 1)
