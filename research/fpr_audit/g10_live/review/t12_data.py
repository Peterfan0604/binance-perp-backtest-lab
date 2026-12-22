# -*- coding: utf-8 -*-
import os, sys, math, json, copy
from datetime import date, timedelta
sys.path.insert(0, os.environ["PT_DIR"])
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import numpy as np
import soxl_avg as A
import soxl_b1 as B
import pt_guards as G

TODAY = date(2026, 12, 23)
PREV = A.prev_session(TODAY)["date"]


def tdays(day, n):
    out, d = [], day
    while len(out) < n:
        d -= timedelta(days=1)
        ok = (B.session(d) is not None) if d.year in G.US_HOLIDAY_YEARS else d.weekday() < 5
        if ok:
            out.append(d)
    return out[::-1]


def base(n=1300, seed=3):
    rng = np.random.RandomState(seed)
    r = rng.standard_normal(n) * 0.02
    c = 250 * np.exp(np.cumsum(r) - np.cumsum(r)[-1])
    days = [d.isoformat() for d in tdays(TODAY, n)]
    soxx = [(d, float(x * 1.01), float(x * 0.99), float(x)) for d, x in zip(days, c)]
    soxl = [(d, 45.0, 45.0, 45.0) for d in days]
    vix = [(d, 18.0, 18.0, 18.0) for d in days]
    t = TODAY.isoformat()
    return {"SOXX": soxx + [(t, 252.0, 249.0, 250.5)], "SOXL": soxl + [(t, 45.3, 44.8, 45.1)], "^VIX": vix + [(t, 19.0, 19.0, 19.0)]}


def try_frame(q, perp=45.1, official=False, today=TODAY.isoformat(), prev=PREV):
    try:
        x, vix, info = A.frame(q, today, prev, perp, official)
        return "OK", info
    except A.NotReady as e:
        return e.why, e.detail
    except Exception as e:
        return f"EXC {type(e).__name__}", str(e)[:80]


CASES = []


def case(name, expect, mut, **kw):
    q = base()
    mut(q)
    got, det = try_frame(q, **kw)
    ok = got == expect if not isinstance(expect, tuple) else got in expect
    CASES.append((name, ok))
    print(f"{'  ' if ok else '!!'} {name}: 得 {got}(預期 {expect}){'' if ok else ' ← ' + str(det)[:100]}")


def drop_last_done(k):
    def f(q):
        q[k] = [r for r in q[k] if r[0] != PREV]
    return f


def set_today(k, row):
    def f(q):
        q[k] = [r for r in q[k] if r[0] != TODAY.isoformat()] + ([(TODAY.isoformat(), *row)] if row else [])
    return f


def edit(k, i, row):
    def f(q):
        d = q[k][i][0]
        q[k][i] = (d, *row)
    return f


case("基準(全部合格)", "OK", lambda q: None)
case("1 SOXX 沒更新到前一個交易日", "stale_SOXX", drop_last_done("SOXX"))
case("1 SOXL 沒更新到前一個交易日", "stale_SOXL", drop_last_done("SOXL"))
case("1 VIX 沒有前一個交易日那一列", "stale_^VIX", drop_last_done("^VIX"))
case("1 SOXX 完全沒有資料", "stale_SOXX", lambda q: q.update(SOXX=[]))
case("1 少了 SOXL 這個鍵", ("stale_SOXL",), lambda q: q.pop("SOXL"))
case("2 沒有今天的 SOXX", "no_today", set_today("SOXX", None))
case("2 今天高 < 低", "bad_today", set_today("SOXX", (249.0, 252.0, 250.5)))
case("2 今天低 = 0", "bad_today", set_today("SOXX", (252.0, 0.0, 250.5)))
case("2 今天最新價 = 0", "bad_today", set_today("SOXX", (252.0, 249.0, 0.0)))
case("2 今天高 = 低 = 收(剛開盤一筆)", "OK", set_today("SOXX", (250.5, 250.5, 250.5)))
case("永續現價 = 0", "bad_price", lambda q: None, perp=0.0)
case("永續現價是負的", "bad_price", lambda q: None, perp=-1.0)
case("SOXL 前收 = 0", ("bad_price", "bad_rows"), edit("SOXL", -2, (0.0, 0.0, 0.0)))
case("4 交叉檢查:永續 +12%(推估 +4%)而 Yahoo 沒動", "cross_check", lambda q: None, perp=45.0 * 1.12)
case("4 交叉檢查:永續 −12%", "cross_check", lambda q: None, perp=45.0 * 0.88)
case("4 交叉檢查:差 2.5%(合格)", "OK", lambda q: None, perp=45.0 * (1 + 0.025 * 3) * (250.5 / 250.0) ** 3)
case("4 SOXX 1 拆 2(歷史還沒調整,今天價格剩一半)", ("cross_check", "jump"), set_today("SOXX", (126.0, 124.5, 125.2)))
case("4 SOXL 1 拆 3(Yahoo 前收已調整成 15,永續還是 45)", ("cross_check", "jump"), edit("SOXL", -2, (15.0, 15.0, 15.0)))
case("4 SOXL 前收錯 8%(Yahoo 壞值 41.4)→ 推估偏 2.9%", ("OK", "cross_check"), edit("SOXL", -2, (41.4, 41.4, 41.4)))
case("3 歷史只有 999 列", "short_history", lambda q: q.update(SOXX=q["SOXX"][-1000:]))
case("3 歷史剛好 1,000 列", ("OK", "history"), lambda q: q.update(SOXX=q["SOXX"][-1001:]))
case("3 某一天收盤是 0", "bad_rows", edit("SOXX", -50, (250.0, 240.0, 0.0)))
case("3 某一天收盤是負的", "bad_rows", edit("SOXX", -50, (250.0, 240.0, -5.0)))
case("3 某一天收盤是 NaN(繞過解析)", "bad_rows", edit("SOXX", -50, (250.0, 240.0, float("nan"))))
case("3 某一天最高是 inf", "bad_rows", edit("SOXX", -50, (float("inf"), 240.0, 245.0)))
case("3 相鄰兩日 +35%", "jump", lambda q: q.__setitem__("SOXX", [(d, h * (1.35 if i >= 1200 else 1), l * (1.35 if i >= 1200 else 1), c * (1.35 if i >= 1200 else 1)) if i < 1300 else (d, h, l, c) for i, (d, h, l, c) in enumerate(q["SOXX"])]))
case("3 VIX 最近某一天是 0", "bad_rows", edit("^VIX", -30, (0.0, 0.0, 0.0)))
case("3 VIX 整段都沒有(只剩前一天)", ("bad_rows", "stale_^VIX"), lambda q: q.update(**{"^VIX": q["^VIX"][-2:]}))
case("VIX 沒有今天那一列(用前一日)", "OK", set_today("^VIX", None))
case("VIX 在美股休市日多一列(2026-11-26 感恩節)", "OK", lambda q: q["^VIX"].append(("2026-11-26", 20.0, 20.0, 20.0)) or q["^VIX"].sort())


def gap(k_from_end):
    def f(q):
        del q["SOXX"][-k_from_end]
    return f


print("--- 歷史中間缺一天(Yahoo 那一天回 null → 解析時整列丟掉):")
for k in (3, 6, 15, 100):
    q = base(); gap(k)(q)
    got, det = try_frame(q)
    q0 = base()
    x0, v0, _ = A.frame(q0, TODAY.isoformat(), PREV, 45.1, False)
    msg = ""
    if got == "OK":
        x1, v1, _ = A.frame(q, TODAY.isoformat(), PREV, 45.1, False)
        a0, a1 = A.advice(x0, v0), A.advice(x1, v1)
        msg = f"照樣算出目標 {a1['target']:+.4f}(完整資料 {a0['target']:+.4f};sd {a1['sd']:.4f} vs {a0['sd']:.4f})"
    print(f"{'!!' if got == 'OK' else '  '} SOXX 缺倒數第 {k} 個交易日:{got} {msg}")
print("--- 同一天兩列 / 日期重複:")
q = base(); q["SOXX"].insert(-5, q["SOXX"][-6]); print("   ", try_frame(q)[0], "(frame 不去重;yahoo_rows 會去重)")

print("--- yahoo_rows 壞回應:")


def yr(obj):
    try:
        r = A.yahoo_rows(obj)
        return f"OK {len(r)} 列 {r[-1] if r else ''}"
    except Exception as e:
        return f"EXC {type(e).__name__}: {str(e)[:50]}"


ts0 = 1797863400
good = {"chart": {"result": [{"meta": {}, "timestamp": [ts0, ts0 + 86400], "indicators": {"quote": [{"open": [1.0, 2.0], "high": [1.5, 2.5], "low": [0.5, 1.5], "close": [1.2, 2.2], "volume": [1, 1]}]}}], "error": None}}
for name, mut in (("正常", lambda o: o), ("result = null(Yahoo 的錯誤格式)", lambda o: {"chart": {"result": None, "error": {"code": "Not Found"}}}),
                  ("result = []", lambda o: {"chart": {"result": [], "error": None}}), ("沒有 timestamp(那段時間沒資料)", lambda o: (o["chart"]["result"][0].pop("timestamp"), o)[1]),
                  ("quote 陣列比 timestamp 短", lambda o: (o["chart"]["result"][0]["indicators"]["quote"][0].update(close=[1.2]), o)[1]),
                  ("close 有 null", lambda o: (o["chart"]["result"][0]["indicators"]["quote"][0].update(close=[1.2, None]), o)[1]),
                  ("close 是字串", lambda o: (o["chart"]["result"][0]["indicators"]["quote"][0].update(close=["1.2", "abc"]), o)[1]),
                  ("close 是 NaN 字面值", lambda o: (o["chart"]["result"][0]["indicators"]["quote"][0].update(close=[1.2, float("nan")]), o)[1]),
                  ("timestamp 是毫秒", lambda o: (o["chart"]["result"][0].update(timestamp=[ts0 * 1000, (ts0 + 86400) * 1000]), o)[1]),
                  ("timestamp 倒序", lambda o: (o["chart"]["result"][0].update(timestamp=[ts0 + 86400, ts0]), o)[1]),
                  ("同一天兩列(09:30 與最新成交時間)", lambda o: (o["chart"]["result"][0].update(timestamp=[ts0, ts0 + 3600]), o)[1]),
                  ("整個是 list", lambda o: []), ("整個是 None", lambda o: None)):
    print(f"    {name}: {yr(mut(copy.deepcopy(good)))}")
print("通過" if all(ok for _, ok in CASES) else "有不符預期的:" + str([n for n, ok in CASES if not ok]))
