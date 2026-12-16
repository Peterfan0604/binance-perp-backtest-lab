# -*- coding: utf-8 -*-
import hashlib
from t2_sweep import *
T = TimeoutError("The read operation timed out")


def fp(name, guards=None, replace_fail=0, hook=None, tickfail=None, opened=False, mode="real"):
    fx = FX(PATHS["L_close"], now=OPEN + 366 * MIN, end=CLOSE + 5 * MIN); fx.hook = hook
    rig = Rig(fx, {"soxl_b1": False, **(guards or {})}, mode=mode); real, n = os.replace, [0]

    def bad(a, b, **k):
        if str(b).endswith("_state.json") and fx.now > OPEN + 370 * MIN and n[0] < replace_fail:
            n[0] += 1; raise PermissionError(13, "x", a, 5, b)
        return real(a, b, **k)
    ck = lt._check_kill_switch
    if tickfail:
        def boom(ctx):
            if fx.now > OPEN + 372 * MIN and tickfail[0] > 0: tickfail[0] -= 1; raise ValueError("boom")
            return ck(ctx)
        lt._check_kill_switch = boom
    os.replace = bad
    try: why = rig.run()
    finally: os.replace = real; lt._check_kill_switch = ck
    st = json.dumps(rig.state(), sort_keys=True); ev = [{k: v for k, v in e.items() if k not in ("ts",)} for e in rig.events()]
    ev = re.sub(r"b1rev_\w+|[0-9a-f]{32}|pt-[0-9a-f]+", "#", json.dumps([e for e in ev if e["type"] != "fingerprint"], ensure_ascii=False, sort_keys=True, default=str))
    h = lambda x: hashlib.md5(x.encode()).hexdigest()[:8]
    print(json.dumps({"情境": name, "結束": re.sub(r"b1rev_\w+|'[^']*'", "#", why)[:70], "請求": f"{len(fx.reqs)}/{h(str(fx.reqs))}", "睡眠": f"{len(rig.clock.sleeps)}/{h(str([s for _, s in rig.clock.sleeps]))}", "狀態": h(st),
                      "事件": h(ev), "推播": h(str([m for _, m in rig.pushes])), "距開盤分": round((fx.now - OPEN) / MIN, 1)}, ensure_ascii=False))
    rig.done()


fp("正常")
fp("存檔失敗 1 次", replace_fail=1)
fp("存檔失敗 9 次", replace_fail=9)
fp("存檔一直失敗", replace_fail=10 ** 9)
fp("每輪丟例外 1 次", tickfail=[1])
fp("開機讀帳戶逾時 1 次", hook=lambda f, m, p, q: ("pre", T) if p.endswith("v2/account") and f.now < OPEN + 367 * MIN else None)
fp("盤中全部請求斷線 5 分", hook=lambda f, m, p, q: ("pre", T) if OPEN + 375 * MIN < f.now < OPEN + 380 * MIN else None)
fp("positionRisk 回空", hook=lambda f, m, p, q: ("ret", []) if p.endswith("positionRisk") else None)
fp("paper 模式且旗標開", {"soxl_b1": True}, mode="paper")
