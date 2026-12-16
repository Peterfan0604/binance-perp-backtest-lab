# -*- coding: utf-8 -*-
from t2_sweep import *


def go(name, when, how, n=1):
    fx = fresh("L_close"); rig = Rig(fx)
    cnt = [0]
    real_replace, real_open = os.replace, open

    def bad_replace(a, b, **k):
        if str(b).endswith("_state.json") and when(fx.now) and cnt[0] < n:
            cnt[0] += 1
            raise PermissionError(13, "存取被拒。", a, 5, b)
        return real_replace(a, b, **k)
    if how == "replace":
        os.replace = bad_replace
    else:
        import builtins

        def bad_open(p, *a, **k):
            if str(p).endswith("_log.jsonl") and a[:1] == ("a",) and when(fx.now) and cnt[0] < n:
                cnt[0] += 1
                raise PermissionError(13, "log 被占用")
            return real_open(p, *a, **k)
        builtins.open = bad_open
    try:
        why = rig.run()
    finally:
        os.replace = real_replace
        import builtins
        builtins.open = real_open
    b = rig.b1()
    print(f"{name}: run() 結束={why[:110]} 時間=收盤{(fx.now - CLOSE) / 1000:+.0f}s 部位={fx.pos['LONG'][0]} 掛單={[(a['side'], a['ps'], a['trig']) for a in fx.algos.values() if a['st'] == 'NEW']}"
          f" day={'OPEN' if b.get('day') else None} last={b.get('last_result')} 失敗次數={cnt[0]}")
    rig.done()


fill = OPEN + int(372.6 * MIN)
go("持倉中,一次 os.replace 被占用(Windows 常見)", lambda t: t > fill + 60_000, "replace")
go("持倉中,磁碟一直寫不進去", lambda t: t > fill + 60_000, "replace", 10 ** 9)
go("剛好在送停損前的存檔失敗一次", lambda t: t > fill - 20_000, "replace")
go("持倉中,log 檔一次寫不進去(收盤那刻)", lambda t: t >= CLOSE, "log")
go("log 檔收盤後一直寫不進去", lambda t: t >= CLOSE, "log", 10 ** 9)
go("log 檔進場後一直寫不進去", lambda t: t >= fill - 20_000, "log", 10 ** 9)
