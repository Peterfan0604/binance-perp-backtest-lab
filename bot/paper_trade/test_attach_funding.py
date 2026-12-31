# -*- coding: utf-8 -*-
import os
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
import live_trader as lt

CASES = []


def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))


NOW_MS = int(time.time() * 1000)
SYM = "ZZTESTUSDT"
CACHE = os.path.join(lt.ROOT, "data_cache", f"fund_{SYM}_30d.csv")


def mkdf(n=50):
    ot = (NOW_MS - np.arange(n)[::-1] * 3_600_000).astype("int64")
    return pd.DataFrame(dict(open_time=ot, open=100.0, high=101.0, low=99.0,
                             close=100.0, volume=1.0, close_time=ot + 3_599_999))


def ft_tail(age_h, n=12):
    tail = NOW_MS - int(age_h * 3_600_000)
    ft = (tail - np.arange(n)[::-1] * 8 * 3_600_000).astype("int64")
    return ft, np.full(n, 0.0001)


def patch_fetch(result=None, exc=None):
    def fake(symbol, days, cache_dir, getter=None, fresh_hours=None):
        if exc is not None:
            raise exc
        return result
    lt.fetch_funding = fake


def reset(sym=SYM):
    lt._funding_fail_cnt.pop(sym, None)


def age_reset(sym=SYM):
    cnt, _ = lt._funding_fail_cnt.get(sym, (0, 0.0))
    lt._funding_fail_cnt[sym] = (cnt, 0.0)


_orig_fetch = lt.fetch_funding
events = []
emit = events.append
df = mkdf()

try:
    reset()
    lt._funding_fail_cnt[SYM] = (2, 0.0)
    patch_fetch(result=ft_tail(1.0))
    out = lt.attach_funding(df, SYM, emit=emit)
    chk("T1 新鮮 → funding 欄有值", bool(out["funding"].notna().any()), True)
    chk("T2 成功 → 計數歸零", lt._funding_fail_cnt.get(SYM, (0, 0.0))[0], 0)

    reset()
    patch_fetch(result=ft_tail(10.0))
    out = lt.attach_funding(df, SYM, emit=emit)
    chk("T3 過期 → 全 NaN", bool(out["funding"].isna().all()), True)
    chk("T4 過期 → 計數 +1", lt._funding_fail_cnt[SYM][0], 1)

    reset()
    patch_fetch(result=(np.array([], dtype="int64"), np.array([])))
    out = lt.attach_funding(df, SYM, emit=emit)
    chk("T5 空 → 全 NaN + 計數", (bool(out["funding"].isna().all()), lt._funding_fail_cnt[SYM][0]),
        (True, 1))

    reset()
    ftc, frc = ft_tail(2.0)
    pd.DataFrame({"fundingTime": ftc, "fundingRate": frc}).to_csv(CACHE, index=False)
    patch_fetch(exc=RuntimeError("boom"))
    out = lt.attach_funding(df, SYM, emit=emit)
    chk("T6 例外+新鮮快取 → 附掛成功", bool(out["funding"].notna().any()), True)
    chk("T7 快取後備仍計失敗(不歸零)", lt._funding_fail_cnt[SYM][0], 1)

    reset()
    ftc, frc = ft_tail(10.0)
    pd.DataFrame({"fundingTime": ftc, "fundingRate": frc}).to_csv(CACHE, index=False)
    patch_fetch(exc=RuntimeError("boom"))
    out = lt.attach_funding(df, SYM, emit=emit)
    chk("T8 例外+過期快取 → 全 NaN", bool(out["funding"].isna().all()), True)

    reset()
    os.remove(CACHE)
    patch_fetch(exc=RuntimeError("boom"))
    out = lt.attach_funding(df, SYM, emit=emit)
    chk("T9 例外+無快取 → 全 NaN", bool(out["funding"].isna().all()), True)

    reset()
    patch_fetch(exc=RuntimeError("boom"))
    lt.attach_funding(df, SYM, emit=emit)
    lt.attach_funding(df, SYM, emit=emit)
    chk("T10 同輪兩 lane → 計數仍 1", lt._funding_fail_cnt[SYM][0], 1)

    reset()
    events.clear()
    patch_fetch(exc=RuntimeError("boom"))
    for _ in range(5):
        lt.attach_funding(df, SYM, emit=emit)
        age_reset()
    fails = [e for e in events if e.get("type") == "funding_consecutive_fail"]
    chk("T11 連 5 輪失敗 → 只 emit 一次(n==3)", [e["consecutive"] for e in fails], [3])
finally:
    lt.fetch_funding = _orig_fetch
    if os.path.exists(CACHE):
        os.remove(CACHE)
    reset()

npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"  got={got!r} exp={exp!r}"))
print(f"attach_funding selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
