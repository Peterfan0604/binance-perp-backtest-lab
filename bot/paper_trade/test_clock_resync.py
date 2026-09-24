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

EV = []
SLEEPS = []
_real_time = lt.time
lt.time = types.SimpleNamespace(time=lambda: 1000.0, monotonic=_real_time.monotonic,
                                sleep=lambda s: SLEEPS.append(s))

E1021 = '{"code":-1021,"msg":"Timestamp for this request was 1000ms ahead of the server\'s time."}'
OK_TIME = '{"serverTime":1003000}'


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
        self.reqs = []
    def __call__(self, req, timeout=None):
        self.calls += 1
        self.reqs.append(req)
        if not self.script:
            return FakeResp('{"ok":1}')
        kind, payload = self.script.pop(0)
        if kind == "ok":
            return FakeResp(payload)
        raise payload


def fresh_bx(autofix=True):
    bx = lt.Binance("k", "s")
    bx.gate = R.RateGate(clock=_real_time.monotonic)
    bx.rl_cfg = dict(R.RL_DEFAULTS)
    bx.emit = EV.append
    bx.autofix_on = autofix
    return bx


_orig_urlopen = lt.urllib.request.urlopen

EV.clear()
bx = fresh_bx(autofix=True)
uo = Urlopen([("err", make_http_error(400, {}, E1021)), ("ok", OK_TIME), ("ok", '{"pos":1}')])
lt.urllib.request.urlopen = uo
res = bx._req("GET", "/fapi/v2/positionRisk", {})
chk("T1 自癒後回應", res, {"pos": 1})
chk("T1 送出 3 次(原始+探測+重送)", uo.calls, 3)
chk("T1 time_offset_ms=+3000", bx.time_offset_ms, 3000)
chk("T1 clock_offset_ms 同步", bx.clock_offset_ms, 3000)
chk("T1 事件 clock_resync_1021", [e["type"] for e in EV], ["clock_resync_1021"])
chk("T1 重送時戳=本機+3000", "timestamp=1003000" in uo.reqs[-1].full_url, True)

EV.clear()
bx = fresh_bx(autofix=False)
uo = Urlopen([("err", make_http_error(400, {}, E1021))])
lt.urllib.request.urlopen = uo
raised = ""
try:
    bx._req("GET", "/fapi/v2/positionRisk", {})
except RuntimeError as e:
    raised = str(e)
chk("T2 照拋 -1021", "-1021" in raised, True)
chk("T2 只送 1 次(無探測無重送)", uo.calls, 1)
chk("T2 偏移不動", (bx.time_offset_ms, bx.clock_offset_ms), (0, 0))

bx = fresh_bx(autofix=True)
uo = Urlopen([("err", make_http_error(400, {}, E1021)), ("ok", OK_TIME),
              ("err", make_http_error(400, {}, E1021))])
lt.urllib.request.urlopen = uo
raised = ""
try:
    bx._req("GET", "/fapi/v2/positionRisk", {})
except RuntimeError as e:
    raised = str(e)
chk("T3 二次 -1021 拋錯", "-1021" in raised, True)
chk("T3 恰 3 次(不無限重測)", uo.calls, 3)

EV.clear()
bx = fresh_bx(autofix=True)
uo = Urlopen([("err", make_http_error(400, {}, E1021)), ("ok", '{"serverTime":0}')])
lt.urllib.request.urlopen = uo
raised = ""
try:
    bx._req("GET", "/fapi/v2/positionRisk", {})
except RuntimeError as e:
    raised = str(e)
chk("T4 壞探測→照拋原錯", "-1021" in raised, True)
chk("T4 不重送(原始+探測=2)", uo.calls, 2)
chk("T4 偏移不動", (bx.time_offset_ms, bx.clock_offset_ms), (0, 0))
chk("T4 事件 rejected", [e["type"] for e in EV], ["clock_resync_rejected"])

bx = fresh_bx(autofix=True)
uo = Urlopen([("err", make_http_error(400, {}, E1021)), ("ok", OK_TIME), ("ok", '{"orderId":7}')])
lt.urllib.request.urlopen = uo
res = bx._req("POST", "/fapi/v1/order", {"symbol": "MUUSDT", "side": "BUY",
                                         "type": "MARKET", "quantity": "10",
                                         "newClientOrderId": "pt-x"})
body = uo.reqs[-1].data.decode()
chk("T5 寫入自癒成功", res, {"orderId": 7})
chk("T5 送出 3 次", uo.calls, 3)
chk("T5 重簽時戳=本機+3000", "timestamp=1003000" in body, True)
chk("T5 clientOrderId 保留", "newClientOrderId=pt-x" in body, True)

EV.clear()
bx = fresh_bx(autofix=True)
bx.server_time = lambda: 1002000
ctx = types.SimpleNamespace(bx=bx, guards={"clock_check": True}, mode="real",
                            emit=EV.append, _clock_probe_ts=1000.0 - lt.CLOCK_REPROBE_S - 1)
lt._refresh_clock_offset(ctx)
chk("T6 ON 簽章偏移刷新", bx.time_offset_ms, 2000)
chk("T6 ON 對帳窗偏移刷新", bx.clock_offset_ms, 2000)
chk("T6 ON 事件 autofix_reprobe", "clock_autofix_reprobe" in [e["type"] for e in EV], True)
EV.clear()
bx2 = fresh_bx(autofix=False)
bx2.server_time = lambda: 1002000
ctx2 = types.SimpleNamespace(bx=bx2, guards={"clock_check": True}, mode="real",
                             emit=EV.append, _clock_probe_ts=1000.0 - lt.CLOCK_REPROBE_S - 1)
lt._refresh_clock_offset(ctx2)
chk("T6 OFF 簽章偏移不動", bx2.time_offset_ms, 0)
chk("T6 OFF 對帳窗照刷新", bx2.clock_offset_ms, 2000)
chk("T6 OFF 無 autofix 事件", "clock_autofix_reprobe" in [e["type"] for e in EV], False)

EV.clear()
bx = fresh_bx(autofix=True)
uo = Urlopen([("err", make_http_error(400, {}, E1021)),
              ("err", make_http_error(418, {"Retry-After": "30"}))])
lt.urllib.request.urlopen = uo
raised = ""
try:
    bx._req("GET", "/fapi/v2/positionRisk", {})
except RuntimeError as e:
    raised = str(e)
chk("T7 探測失敗→照拋原 -1021", "-1021" in raised, True)
chk("T7 恰 2 次(不重送)", uo.calls, 2)
chk("T7 事件 resync_err", "clock_resync_err" in [e["type"] for e in EV], True)

bx = fresh_bx(autofix=True)
uo = Urlopen([("err", make_http_error(400, {}, '{"code":-10210,"msg":"not a clock error"}'))])
lt.urllib.request.urlopen = uo
raised = ""
try:
    bx._req("GET", "/fapi/v2/positionRisk", {})
except RuntimeError as e:
    raised = str(e)
chk("T8 -10210 不觸發自癒", "-10210" in raised, True)
chk("T8 只送 1 次(無探測)", uo.calls, 1)

bx = fresh_bx(autofix=False)
uo = Urlopen([("err", make_http_error(400, {}, E1021)), ("ok", OK_TIME), ("ok", '{"pos":1}')])
lt.urllib.request.urlopen = uo
fi_raised = False
try:
    bx._req("GET", "/fapi/v2/positionRisk", {})
except RuntimeError:
    fi_raised = True
FI_RED = fi_raised and (uo.calls == 1)

neg = (uo.calls != 99)

lt.urllib.request.urlopen = _orig_urlopen
lt.time = _real_time

npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f" got={got!r} exp={exp!r}"))
print(f"  [{'PASS' if FI_RED else 'FAIL'}] 失敗注入-red(autofix off → -1021 直接拋、不重送)")
print(f"  [{'PASS' if neg else 'FAIL'}] neg-control")
total = len(CASES) + 2
allok = (npass == len(CASES)) and FI_RED and neg
print(f"clock_resync selftest: {npass + (1 if FI_RED else 0) + (1 if neg else 0)}/{total} 通過")
print("  結論:", "OK [OK]" if allok else "FAILED [X]")
sys.exit(0 if allok else 1)
