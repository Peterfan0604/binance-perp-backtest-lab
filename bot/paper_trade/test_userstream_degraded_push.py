# -*- coding: utf-8 -*-
import os, sys, types
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_trader as LT

CASES = []
def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))

class FakeUS:
    def __init__(self):
        self.keepalive_degraded = False
        self.keepalive_fail_n = 0
    def maybe_keepalive(self): pass
    def drain(self): return []

class OldUS:
    def maybe_keepalive(self): pass
    def drain(self): return []

def mk_ctx(us):
    ev = []
    return types.SimpleNamespace(ustream=us, emit=ev.append, webhook="hook", st={"pos": {}}, _ev=ev)

def run():
    pushes = []
    orig = LT.discord_push
    LT.discord_push = lambda w, m: pushes.append((w, m))
    try:
        us, ctx = FakeUS(), None
        ctx = mk_ctx(us)
        for _ in range(3):
            LT._drain_userstream(ctx)
        chk("未退化 → 0 推播 0 事件", (len(pushes), len(ctx._ev)), (0, 0))
        us.keepalive_degraded, us.keepalive_fail_n = True, 3
        for _ in range(5):
            LT._drain_userstream(ctx)
        chk("退化 5 輪 → 只推 1 次", len(pushes), 1)
        chk("退化事件 1 筆帶 retries=3", [e for e in ctx._ev if e["type"] == "userstream_degraded"], [{"type": "userstream_degraded", "retries": 3}])
        chk("推播內容含次數", "3 次" in pushes[0][1] and pushes[0][0] == "hook", True)
        us.keepalive_degraded, us.keepalive_fail_n = False, 0
        LT._drain_userstream(ctx); LT._drain_userstream(ctx)
        chk("恢復 → emit userstream_recovered 一次、不推播", (sum(1 for e in ctx._ev if e["type"] == "userstream_recovered"), len(pushes)), (1, 1))
        us.keepalive_degraded, us.keepalive_fail_n = True, 4
        LT._drain_userstream(ctx)
        chk("再次退化 → 第二段再推一次", len(pushes), 2)
        ctx2 = mk_ctx(OldUS())
        LT._drain_userstream(ctx2)
        chk("舊 UserStream 無屬性 → 0 推播 0 事件", (len(pushes), len(ctx2._ev)), (2, 0))
        def bad_notify(c):
            if getattr(c.ustream, "keepalive_degraded", False):
                LT.discord_push(c.webhook, "x")
        saved = LT._notify_userstream_degraded
        LT._notify_userstream_degraded = bad_notify
        try:
            before = len(pushes)
            ctx3 = mk_ctx(FakeUS()); ctx3.ustream.keepalive_degraded = True
            for _ in range(3):
                LT._drain_userstream(ctx3)
            chk("[失敗注入] 不去重的接線 → 3 輪推 3 次(斷言會咬)", len(pushes) - before, 3)
        finally:
            LT._notify_userstream_degraded = saved
    finally:
        LT.discord_push = orig
    n_ok = sum(1 for c in CASES if c[3])
    for c in CASES:
        print(("  PASS " if c[3] else "  FAIL ") + c[0] + ("" if c[3] else f"  got={c[1]!r} exp={c[2]!r}"))
    print(f"userstream_degraded_push: {n_ok}/{len(CASES)} 通過")
    print("  結論: OK" if n_ok == len(CASES) else "  結論: FAILED")
    return 0 if n_ok == len(CASES) else 1

if __name__ == "__main__":
    sys.exit(run())
