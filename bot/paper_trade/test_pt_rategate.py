# -*- coding: utf-8 -*-
import os, sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pt_rategate as R

CASES = []
def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))


class Clock:
    def __init__(self, t=1000.0):
        self.t = t
    def __call__(self):
        return self.t
    def advance(self, dt):
        self.t += dt


SAFE = dict(R.RL_DEFAULTS)

chk("retry_after dict",        R.parse_retry_after({"Retry-After": "30"}), 30.0)
chk("retry_after missing→def", R.parse_retry_after({"X": "1"}, default=None), None)
chk("retry_after None hdrs",   R.parse_retry_after(None), None)
chk("retry_after junk→def",    R.parse_retry_after({"Retry-After": "abc"}, default=7), 7)
chk("status 418",              R.parse_http_status("HTTP 418 GET /fapi/v1/klines -> x"), 418)
chk("status 429",              R.parse_http_status("HTTP 429 POST /fapi/v1/order -> y"), 429)
chk("status none",            R.parse_http_status("HTTP 400 -> {code:-2010}"), None)
chk("used_weight int",         R.used_weight({"X-MBX-USED-WEIGHT-1M": "1234"}), 1234)
chk("used_weight missing",     R.used_weight({"a": "1"}), None)

chk("throttle over pct",  R.throttle_needed({"X-MBX-USED-WEIGHT-1M": str(int(0.9 * R.IP_WEIGHT_LIMIT_1M))}, SAFE), True)
chk("throttle under pct", R.throttle_needed({"X-MBX-USED-WEIGHT-1M": "10"}, SAFE), False)
chk("throttle pct<=0 off", R.throttle_needed({"X-MBX-USED-WEIGHT-1M": "9999"}, dict(SAFE, rate_limit_used_weight_pct=0)), False)
chk("throttle no header",  R.throttle_needed({}, SAFE), False)

a = R.decide_error_action(418, False, 0, {"Retry-After": "45"}, SAFE)
chk("418 read →COOLDOWN 45", a, ("COOLDOWN", 0.0, 45.0))
a = R.decide_error_action(418, True, 0, {"Retry-After": "60"}, SAFE)
chk("418 write→COOLDOWN 60", a, ("COOLDOWN", 0.0, 60.0))
a = R.decide_error_action(418, False, 0, {}, SAFE)
chk("418 no-RA→COOLDOWN backoff", a, ("COOLDOWN", 0.0, 8.0))
a = R.decide_error_action(429, False, 0, {}, SAFE)
chk("429 read no-RA→RETRY 8", a, ("RETRY", 8.0, 0.0))
a = R.decide_error_action(429, False, 1, {}, SAFE)
chk("429 read attempt1→RETRY 16", a, ("RETRY", 16.0, 0.0))
a = R.decide_error_action(429, False, 0, {"Retry-After": "12"}, SAFE)
chk("429 read RA=12→RETRY 12", a, ("RETRY", 12.0, 0.0))
a = R.decide_error_action(429, False, 3, {}, SAFE)
chk("429 read exhausted→GIVEUP", a, ("GIVEUP", 0.0, 0.0))
a = R.decide_error_action(429, True, 0, {}, SAFE)
chk("429 WRITE→GIVEUP no-retry", a, ("GIVEUP", 0.0, 0.0))
a = R.decide_error_action(503, True, 0, {}, SAFE)
chk("503 WRITE→GIVEUP", a, ("GIVEUP", 0.0, 0.0))
a = R.decide_error_action(500, False, 0, {}, SAFE)
chk("500 read→RETRY", a[0], "RETRY")
a = R.decide_error_action(None, False, 0, {}, SAFE)
chk("hard→RAISE", a, ("RAISE", 0.0, 0.0))

clk = Clock(1000.0)
g = R.RateGate(clock=clk)
chk("gate init not banned", g.is_banned(), False)
ok, wait = g.precheck()
chk("gate init precheck allow", (ok, wait), (True, 0.0))
act, w, cd = R.decide_error_action(418, False, 0, {"Retry-After": "30"}, SAFE)
g.set_cooldown(cd)
chk("gate banned after 418", g.is_banned(), True)
ok, wait = g.precheck()
chk("gate precheck short-circuit", (ok, round(wait, 1)), (False, 30.0))
g.set_cooldown(10.0)
chk("cooldown never shrinks", round(g.remaining_ban_s(), 1), 30.0)
clk.advance(29.0)
chk("still banned before expiry", g.precheck()[0], False)
clk.advance(2.0)
chk("recovered after expiry", g.precheck()[0], True)
chk("remaining 0 after expiry", g.remaining_ban_s(), 0.0)

g2 = R.RateGate(clock=Clock())
g2.note_headers({"X-MBX-USED-WEIGHT-1M": "555"})
chk("gate notes used_weight", g2.last_used_weight, 555)

UNSAFE = dict(R.RL_DEFAULTS, rate_limit_respect_retry_after=False)
a_safe = R.decide_error_action(429, False, 0, {"Retry-After": "12"}, SAFE)
a_flip = R.decide_error_action(429, False, 0, {"Retry-After": "12"}, UNSAFE)
chk("FI respect-on→睡 Retry-After 12", a_safe[1], 12.0)
chk("FI respect-off→睡 backoff 8 (不再是12)", a_flip[1], 8.0)
FI_RED = (a_safe[1] != a_flip[1])

NO418 = dict(R.RL_DEFAULTS, rate_limit_cooldown_on_418=False)
a_cd = R.decide_error_action(418, False, 0, {"Retry-After": "30"}, SAFE)
a_no = R.decide_error_action(418, False, 0, {"Retry-After": "30"}, NO418)
chk("FI cooldown-on→COOLDOWN", a_cd[0], "COOLDOWN")
chk("FI cooldown-off→not COOLDOWN", a_no[0] != "COOLDOWN", True)

neg = (R.decide_error_action(429, True, 0, {}, SAFE)[0] != "RETRY")

npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    if not ok:
        print(f"  [FAIL] {label}: got={got!r} exp={exp!r}")
print(f"pt_rategate 測試(決策表+失敗注入 {len(CASES)} + FI-red + 負控)")
print(f"  [{'PASS' if FI_RED else 'FAIL'}] 失敗注入-red(關 respect_retry_after 必改變睡眠)")
print(f"  [{'PASS' if neg else 'FAIL'}] neg-control(418 write 期望翻 RETRY 必不等)")
total, allok = len(CASES) + 2, (npass == len(CASES)) and FI_RED and neg
print(f"pt_rategate selftest: {npass + (1 if FI_RED else 0) + (1 if neg else 0)}/{total} 通過")
print("  結論:", "OK [OK]" if allok else "FAILED [X]")
sys.exit(0 if allok else 1)
