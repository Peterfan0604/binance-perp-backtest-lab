# -*- coding: utf-8 -*-
import os
import sys
import types

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import live_trader as lt
import pt_guards as G
import test_run_golden as trg

CASES = []


def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))


chk("P0 DEFAULTS err_throttle_s=0(off=位元同前)", G.DEFAULTS["err_throttle_s"], 0)
t0 = G.ErrThrottle(0)
chk("P1 window=0 → 永遠放行、suppressed=0", [t0.check("k", 1.0), t0.check("k", 1.0), t0.check("k", 2.0)],
    [(True, 0), (True, 0), (True, 0)])

t = G.ErrThrottle(600)
chk("P2 首見放行", t.check("k", 1000.0), (True, 0))
chk("P2b 窗內第二筆 → 不放行、計 1", t.check("k", 1001.0), (False, 1))
chk("P2c 窗內第三筆 → 不放行、計 2", t.check("k", 1599.9), (False, 2))
chk("P2d 窗剛好到期(=window)→ 放行、suppressed=2", t.check("k", 1600.0), (True, 2))
chk("P2e 放行後立刻再來 → 又被吞(計數歸零重數)", t.check("k", 1600.5), (False, 1))
chk("P2f 下一窗放行 suppressed=1(不是累計 3)", t.check("k", 2300.0), (True, 1))

t = G.ErrThrottle(600)
t.check("A", 0.0); t.check("A", 1.0)
chk("P3 不同 key 互不影響(B 首見照放行)", t.check("B", 1.0), (True, 0))
chk("P3b A 仍在窗內", t.check("A", 2.0), (False, 2))
chk("P3c tuple key(type,lane,err[:40])可用", G.ErrThrottle(10).check(("error", "L1", "x" * 40), 0.0), (True, 0))

t = G.ErrThrottle(600)
t.check("k", 5000.0)
chk("P4 時鐘倒退(NTP 步進)→ 視同窗外放行,不吞", t.check("k", 4000.0), (True, 0))

t = G.ErrThrottle(600, max_keys=3)
for i in range(3):
    t.check(f"k{i}", 0.0)
t.check("k0", 1.0)
chk("P5 未超過 max_keys 不清", len(t._last), 3)
r = t.check("k9", 700.0)
chk("P5b 新 key 進來時舊 key(已過窗)被清掉、新 key 放行", (r, sorted(t._last)), ((True, 0), ["k9"]))
t2 = G.ErrThrottle(600, max_keys=2)
t2.check("a", 0.0); t2.check("b", 0.0)
t2.check("c", 100.0)
chk("P5c 全部在窗內 → 不清、照收", sorted(t2._last), ["a", "b", "c"])
chk("P5d 窗內的 a 仍被節流(清理不會誤放)", t2.check("a", 200.0), (False, 1))

chk("P6 window 非數 → 視同 off", G.ErrThrottle("junk").check("k", 0.0), (True, 0))
chk("P6b now 非數 → 放行(不因壞時鐘吞事件)", G.ErrThrottle(10).check("k", None), (True, 0))

chk("P7 is_auth_err:-2015", G.is_auth_err('HTTP 401 GET /fapi/v2/account -> {"code":-2015,"msg":"Invalid API-key, IP, or permissions for action."}'), True)
chk("P7b is_auth_err:HTTP 401 無 code", G.is_auth_err("RuntimeError: HTTP 401 GET /fapi/v2/account -> "), True)
chk("P7c is_auth_err:-1021 不是", G.is_auth_err('HTTP 400 -> {"code":-1021,"msg":"Timestamp"}'), False)
chk("P7d is_auth_err:價格 1401.5 不是 401", G.is_auth_err("ValueError: bad price 1401.5"), False)
chk("P7e is_auth_err:-20150(非 -2015)不是", G.is_auth_err("code -20150"), False)
chk("P7f is_auth_err:None/空", (G.is_auth_err(None), G.is_auth_err("")), (False, False))
chk("P8 enabled_flags 顯示 err_throttle_s", G.enabled_flags(dict(G.DEFAULTS, err_throttle_s=600)), ["err_throttle_s=600"])
chk("P8b enabled_flags 0 不顯示", G.enabled_flags(dict(G.DEFAULTS, err_throttle_s=0)), [])


ORD = 'RuntimeError: HTTP 400 POST /fapi/v1/order -> {"code":%d,"msg":"%s"}'
E2019 = ORD % (-2019, "Margin is insufficient.")
E1111 = ORD % (-1111, "Precision is over the maximum defined for this asset.")
E4164 = ORD % (-4164, "Order's notional must be no smaller than 5")
ACC = 'RuntimeError: HTTP 400 GET /fapi/v2/account -> {"code":%d,"msg":"%s"}'
E1021 = ACC % (-1021, "Timestamp for this request was 1000ms ahead of the server's time.")
E1022 = ACC % (-1022, "Signature for this request is not valid.")
B418A = "RateLimitedError: HTTP 418 GET /fapi/v2/account -> banned, cooldown 57s"
B418B = "RateLimitedError: HTTP 418 GET /fapi/v2/account -> banned, cooldown 12s"
chk("S0 前提:三個錯誤碼的 err[:40] 相同(這就是 M4 的成因)", len({E2019[:40], E1111[:40], E4164[:40]}), 1)
chk("S1 有 code → code:-2019", G.err_signature(E2019), "code:-2019")
chk("S1b 三個錯誤碼 → 三把不同簽章", len({G.err_signature(E2019), G.err_signature(E1111), G.err_signature(E4164)}), 3)
chk("S1c 同路徑 -1021 / -1022 → 不同簽章", G.err_signature(E1021) != G.err_signature(E1022), True)
chk("S1d 同 code 不同 msg 細節 → 同簽章(同一種錯誤)", G.err_signature(E2019), G.err_signature(ORD % (-2019, "Margin is insufficient. (x)")))
chk("S2 無 code 的 HTTP 前綴 → 壓成 'Class: HTTP <status> ' + detail(detail 進得了 40 字)",
    G.err_signature("RuntimeError: HTTP 502 GET /fapi/v2/account -> <html>Bad gateway</html>"), "RuntimeError: HTTP 502 <html>Bad gateway")
chk("S2b 502 vs 503 不同簽章", G.err_signature("RuntimeError: HTTP 502 GET /x -> ") != G.err_signature("RuntimeError: HTTP 503 GET /x -> "), True)
chk("S2c 無 class 前綴的 HTTP 訊息也壓", G.err_signature("HTTP 401 GET /fapi/v2/account -> x"), "HTTP 401 x")
chk("S3 418 cooldown 秒數變動 → 同簽章(數字壓 #)", (G.err_signature(B418A) == G.err_signature(B418B), G.err_signature(B418A)),
    (True, "RateLimitedError: HTTP 418 banned, coold"))
chk("S4 非 HTTP:數字壓 #、取 40 字", G.err_signature("ValueError: bad price 1401.5"), "ValueError: bad price #.#")
chk("S4b 不同 class/訊息 → 不同簽章", G.err_signature("RuntimeError: boom") != G.err_signature("ValueError: other"), True)
chk("S4c 長訊息切 40", len(G.err_signature("KeyError: " + "x" * 100)), 40)
chk("S5 None/空 → ''", (G.err_signature(None), G.err_signature("")), ("", ""))
chk("S5b code 帶空白/正數也認", G.err_signature('{"code": 200, "msg": "x"}'), "code:200")


AUTH = 'RuntimeError: HTTP 401 GET /fapi/v2/account -> {"code":-2015,"msg":"Invalid API-key, IP, or permissions for action."}'


class Harness:
    def __init__(self, window):
        self.log, self.pushes, self.clock = [], [], [1000.0]
        self.ctx = types.SimpleNamespace(emit=self.log.append, webhook="hook",
                                         err_throttle=(G.ErrThrottle(window) if window else None))

    def __enter__(self):
        self._saved = (lt.discord_push, lt.time)
        lt.discord_push = lambda w, c: self.pushes.append((w, c))
        lt.time = types.SimpleNamespace(time=lambda: self.clock[0])
        return self

    def __exit__(self, *a):
        lt.discord_push, lt.time = self._saved

    def err(self, lane="L1", err="RuntimeError: boom", typ="error"):
        ev = {"type": typ, "lane": lane, "err": err} if lane is not None else {"type": typ, "err": err}
        return lt._emit_throttled(self.ctx, ev)


with Harness(600) as h:
    chk("W1 首筆寫 log、回 True", (h.err(), len(h.log), "suppressed" in h.log[-1]), (True, 1, False))
    h.clock[0] += 1
    chk("W2 窗內第二筆 → 不寫、回 False", (h.err(), len(h.log)), (False, 1))
    h.clock[0] += 1
    h.err()
    chk("W2b 第三筆同樣吞", len(h.log), 1)
    chk("W3 不同 lane 同錯誤 → 獨立放行", (h.err(lane="L2"), len(h.log)), (True, 2))
    chk("W3b 同 lane 不同錯誤 → 獨立放行", (h.err(err="ValueError: other"), len(h.log)), (True, 3))
    chk("W3c 無 lane 欄位的事件(equity_refresh_err)也可用", (h.err(lane=None, typ="equity_refresh_err"), len(h.log)), (True, 4))
    h.clock[0] += 600
    chk("W4 窗後放行,事件帶 suppressed=2", (h.err(), h.log[-1].get("suppressed")), (True, 2))
    chk("W4b 事件其餘欄位原樣", {k: v for k, v in h.log[-1].items() if k != "suppressed"},
        {"type": "error", "lane": "L1", "err": "RuntimeError: boom"})
    chk("W5 非認證錯誤 → 零推播", h.pushes, [])

with Harness(600) as h:
    chk("W6 -2015 首筆 → 寫 log + 推播一次", (h.err(err=AUTH), len(h.log), len(h.pushes)), (True, 1, 1))
    chk("W6b 推播用 ctx.webhook、含「認證失敗」", (h.pushes[0][0], "API 認證失敗" in h.pushes[0][1]), ("hook", True))
    h.clock[0] += 1
    h.err(err=AUTH)
    chk("W6c 窗內同 lane 重複 → 不寫不推", (len(h.log), len(h.pushes)), (1, 1))
    chk("W6d ★ 窗內另一 lane 的 -2015 → 寫 log(lane 獨立)但推播不重複(跨 lane 每窗一則)",
        (h.err(lane="L2", err=AUTH), len(h.log), len(h.pushes)), (True, 2, 1))
    h.err(lane="L3", err=AUTH); h.err(lane="L4", err=AUTH)
    chk("W6e 10 條 lane 一起 -2015 也只推一則", len(h.pushes), 1)
    h.clock[0] += 600
    h.err(err=AUTH)
    chk("W6f 下一窗 → 再推一次(「持續中」的提醒)", len(h.pushes), 2)
    chk("W6g equity_refresh_err 帶 401 也推", (h.err(lane=None, typ="equity_refresh_err", err="HTTP 401 GET /fapi/v2/account -> x"), len(h.pushes)), (True, 2))
    h.clock[0] += 600
    h.err(lane=None, typ="equity_refresh_err", err="HTTP 401 GET /fapi/v2/account -> x")
    chk("W6h 推播 key 跨事件型別共用(同窗一則)", len(h.pushes), 3)

with Harness(None) as h:
    chk("W7 節流關(None)→ 每筆直通 emit", [h.err(), h.err(), h.err()], [True, True, True])
    chk("W7b 三筆全寫、無 suppressed 鍵", (len(h.log), any("suppressed" in e for e in h.log)), (3, False))
    h.err(err=AUTH); h.err(err=AUTH)
    chk("W7c 節流關 → -2015 不推播(舊行為,不新增推播面)", h.pushes, [])
    chk("W7d 事件位元同前(無新增鍵)", h.log[0], {"type": "error", "lane": "L1", "err": "RuntimeError: boom"})


with Harness(600) as h:
    chk("W8 ★ M4:同 lane 同窗 -2019 → -1111 → -4164 三筆全寫 log", [h.err(err=E2019), h.err(err=E1111), h.err(err=E4164)], [True, True, True])
    chk("W8b 三筆各含自己的錯誤碼(後到的 code 不再消失)", ["-2019" in h.log[0]["err"], "-1111" in h.log[1]["err"], "-4164" in h.log[2]["err"]], [True, True, True])
    h.clock[0] += 1
    chk("W8c 同 code 再來 → 才算重複、吞掉", (h.err(err=E2019), len(h.log)), (False, 3))
    chk("W9 equity_refresh_err -1021 後接 -1022 → 2 筆",
        (h.err(lane=None, typ="equity_refresh_err", err=E1021), h.err(lane=None, typ="equity_refresh_err", err=E1022), len(h.log)), (True, True, 5))
    chk("W10 418 cooldown 秒數變動(57s→12s)→ 第二筆吞掉(不再每輪一把新 key)", (h.err(err=B418A), h.err(err=B418B)), (True, False))
    chk("W10b 事件 err 原文不動(簽章只影響 key)", h.log[-1]["err"], B418A)


def errs(res):
    return [e for e in res["events"] if e.get("type") == "error"]


on = trg.drive(guards=dict(trg.RISK_OFF, err_throttle_s=600), klines=trg._boom_klines, ticks=3)
chk("E1 節流開:3 輪同錯誤只 1 筆 error 事件", len(errs(on)), 1)
chk("E1b 那筆是首筆(無 suppressed;固定時鐘下窗永不到期)", "suppressed" not in errs(on)[0], True)
chk("E1c heartbeat 的 diag 照常記錄錯誤(節流只管 log/print)",
    "error" in on["heartbeat"]["lanes"]["A"], True)
chk("E1d guards_enabled 摘要列出 err_throttle_s", on["heartbeat"]["fingerprint"]["guards_enabled"], ["err_throttle_s=600"])

off = trg.drive(guards=trg.RISK_OFF, klines=trg._boom_klines, ticks=3)
chk("E2 節流關(預設):3 輪 3 筆(位元同前;證明 E1 非恆真)", len(errs(off)), 3)
chk("E2b 關閉時事件無 suppressed 鍵", any("suppressed" in e for e in errs(off)), False)


class Bx401(trg.FakeBx):
    def account_equity(self):
        self._log("account_equity")
        self._eq_n += 1
        if self._eq_n > 1:
            raise RuntimeError('HTTP 401 GET /fapi/v2/account -> {"code":-2015,"msg":"Invalid API-key, IP, or permissions for action."}')
        return self.equity


r = trg.drive(mode="real", guards=dict(trg.RISK_OFF, live_equity_refresh=True, err_throttle_s=600),
              bx=Bx401(), ticks=3)
eq_err = [e for e in r["events"] if e.get("type") == "equity_refresh_err"]
chk("E3 real:equity_refresh_err 持續 -2015 三輪 → 只 1 筆", len(eq_err), 1)
chk("E3b 錯誤原文保留(含 -2015)", "-2015" in eq_err[0]["err"], True)
r_off = trg.drive(mode="real", guards=dict(trg.RISK_OFF, live_equity_refresh=True), bx=Bx401(), ticks=3)
chk("E3c 節流關 → 3 筆(位元同前)", len([e for e in r_off["events"] if e.get("type") == "equity_refresh_err"]), 3)

_saved_check = G.ErrThrottle.check
try:
    G.ErrThrottle.check = lambda self, key, now_s: (True, 0)
    with Harness(600) as h:
        h.err(); h.clock[0] += 1; h.err()
        n_bad = len(h.log)
finally:
    G.ErrThrottle.check = _saved_check
chk("N1 注入「永遠放行」→ 第二筆照寫(2 筆)→ 證明 W2 由 check 造成", n_bad, 2)
with Harness(600) as h:
    h.err(); h.clock[0] += 1; h.err()
    chk("N1b 還原後回到 1 筆", len(h.log), 1)

_saved_auth = G.is_auth_err
try:
    G.is_auth_err = lambda e: False
    with Harness(600) as h:
        h.err(err=AUTH)
        n_push_bad = len(h.pushes)
finally:
    G.is_auth_err = _saved_auth
chk("N2 注入 is_auth_err=False → 不推播 → 證明 W6 推播由辨識函式觸發", n_push_bad, 0)

_saved_sig = G.err_signature
try:
    G.err_signature = lambda e, n=40: str(e or "")[:40]
    with Harness(600) as h:
        h.err(err=E2019); h.clock[0] += 1; h.err(err=E1111)
        n_bad3, lost = len(h.log), any("-1111" in e["err"] for e in h.log)
finally:
    G.err_signature = _saved_sig
chk("N3 注入 err[:40] 簽章 → M4 復現(1 筆、-1111 消失)", (n_bad3, lost), (1, False))
with Harness(600) as h:
    h.err(err=E2019); h.clock[0] += 1; h.err(err=E1111)
    chk("N3b 還原後 2 筆", len(h.log), 2)


npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"\n         got={got!r}\n         exp={exp!r}"))
print(f"err_throttle selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
