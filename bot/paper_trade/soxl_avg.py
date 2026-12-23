# -*- coding: utf-8 -*-
import json
import math
import urllib.request
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

import listing_short as LS
import pt_guards
import soxl_b1 as B1

SPEC_VERSION = "G10-v1"
LANE_TAG = "SOXL_AVG"
SYM = B1.SYM
MIN = 60_000
DAY_MS = 86_400_000
SIDES, ENTER, EXIT, SIGN = B1.SIDES, B1.ENTER, B1.EXIT, B1.SIGN

TGT, CAP, RATIO, BAND, VIX_TH = .02, 1., 1.23, .25, (20, 25, 30)
AC_YEARS, AC_MAX, MIN_ORDER, LIMIT = 3, .10, 5., .10
MH = 10
TARGET_MAX = 1.25
MIN_ROWS = 1000
JUMP_MAX = 0.30
CAL_ROWS = 60
CROSS_MAX = 0.03
PRICE_MAX_AGE_MS = 60 * 1000
YF_URL = "https://query1.finance.yahoo.com/v8/finance/chart/%s?interval=1d&period1=%d&period2=%d&events=div%%2Csplits&includePrePost=false"
YF_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
YF_TIMEOUT_S = 10
YF_DAYS = 2200
YF_SOURCES = (("SOXX", "SOXX"), ("^VIX", "%5EVIX"), ("SOXL", "SOXL"))

OSC = {"rsi5": (lambda f: f.rsi2 < 5, lambda f: f.rsi2 > 95), "rsi10": (lambda f: f.rsi2 < 10, lambda f: f.rsi2 > 90),
       "ibs10": (lambda f: f.ibs < .1, lambda f: f.ibs > .9), "ibs20": (lambda f: f.ibs < .2, lambda f: f.ibs > .8),
       "z3": (lambda f: f.z3 < -1.25, lambda f: f.z3 > 1.25), "z5": (lambda f: f.z5 < -1.5, lambda f: f.z5 > 1.5),
       "3d": (lambda f: f.run <= -3, lambda f: f.run >= 3), "hl10": (lambda f: f.c <= f.ll10, lambda f: f.c >= f.hh10),
       "hl20": (lambda f: f.c <= f.ll20, lambda f: f.c >= f.hh20)}
TREND = {"200": (lambda f: f.c > f.sma200, lambda f: f.c < f.sma200),
         "200&50": (lambda f: (f.c > f.sma200) & (f.c < f.sma50), lambda f: (f.c < f.sma200) & (f.c > f.sma50))}
EXITS = {"sma5": (lambda f: f.c > f.sma5, lambda f: f.c < f.sma5, MH), "rsi50": (lambda f: f.rsi2 > 50, lambda f: f.rsi2 < 50, MH),
         "rsi70": (lambda f: f.rsi2 > 70, lambda f: f.rsi2 < 30, MH), "flip": (lambda f: f.r1 > 0, lambda f: f.r1 < 0, MH),
         "h1": (None, None, 1), "h3": (None, None, 3), "h5": (None, None, 5), "h10": (None, None, 10)}
FAMILY = [(o, t, x) for o in OSC for t in TREND for x in EXITS]
PANIC = [(v, o, x) for v in VIX_TH for o in OSC for x in EXITS]


def indicators(h, l, c, vix, see=None):
    s = c if see is None else see
    hi, lo = np.maximum(h, s), np.minimum(l, s)
    p, r = c.shift(1), np.log(c).diff()
    x = np.log(s / p)
    f = pd.DataFrame(dict(c=s, vix=vix, ibs=(s - lo) / (hi - lo).where(hi > lo), r1=x))
    d = c.diff()
    u, v = (q.ewm(alpha=.5, adjust=False).mean().shift(1).fillna(0) for q in (d.clip(lower=0), -d.clip(upper=0)))
    u, v = (u + (s - p).clip(lower=0)) / 2, (v + (p - s).clip(lower=0)) / 2
    f["rsi2"] = 100 - 100 / (1 + u / v)
    for n in (5, 50, 200):
        f[f"sma{n}"] = (c.rolling(n - 1).sum().shift(1) + s) / n
    a, q = r.rolling(19).sum().shift(1), (r ** 2).rolling(19).sum().shift(1)
    sd = np.sqrt((q + x * x - (a + x) ** 2 / 20) / 19)
    for n in (3, 5):
        f[f"z{n}"] = np.log(s / c.shift(n)) / (sd * n ** .5)
    g = np.sign(r)
    run = g.groupby((g != g.shift()).cumsum()).cumsum().shift(1)
    k = np.sign(x)
    f["run"] = np.where(np.sign(run) == k, run + k, k)
    for n in (10, 20):
        f[f"hh{n}"], f[f"ll{n}"] = np.maximum(c.rolling(n - 1).max().shift(1), s), np.minimum(c.rolling(n - 1).min().shift(1), s)
    f["sd"] = 3 * sd
    return f


def averages(f):
    n, no = len(f), np.zeros(len(f), bool)
    z = lambda g: g(f).fillna(False).to_numpy(bool) if g else no
    O, T, X = ({k: (z(v[0]), z(v[1])) for k, v in q.items()} for q in (OSC, TREND, EXITS))
    V = {v: (f.vix > v).to_numpy(bool) for v in VIX_TH}
    lg = [(O[o][i] & T[t][i], X[x][i], EXITS[x][2]) for i in (0, 1) for o, t, x in FAMILY] \
        + [(O[o][0] & V[v], X[x][0], EXITS[x][2]) for v, o, x in PANIC]
    E, Q = (np.array([k[i] for k in lg]).T for i in (0, 1))
    mh, m = np.array([k[2] for k in lg]), len(FAMILY)
    pos, age, a, b = np.zeros(len(lg), bool), np.zeros(len(lg), int), np.zeros(n), np.zeros(n)
    for t in range(n):
        age += 1
        pos &= ~(Q[t] | (age >= mh))
        new = E[t] & ~pos
        pos |= new
        age[new] = 0
        a[t], b[t] = np.count_nonzero(pos[:m]) - np.count_nonzero(pos[m:2 * m]), np.count_nonzero(pos[2 * m:])
    return a / m, b / len(PANIC)


def scale(sd):
    return np.nan_to_num(np.minimum(CAP, TGT / np.asarray(sd, float)))


def autocorr(c, years=AC_YEARS):
    r = np.log(c).diff()
    return r.rolling(int(252 * years)).corr(r.shift(1))


def stopped(a, b, sd, ac, ratio=RATIO):
    return (a * ~(np.asarray(ac, float) >= AC_MAX) + ratio * b) * scale(sd)


def moves(h, w, band=BAND):
    return (w == 0 and h != 0) or w * h < 0 or abs(w - h) > band * max(abs(w), abs(h), 1e-12)


def stop_price(px, w, limit=LIMIT):
    return None if not w or (w > 0 and limit / w >= 1) else px * (1 - limit / w)


def est_soxx(prev_x, prev_l, p):
    return prev_x * (1 + (p / prev_l - 1) / 3)


def advice(x, vix):
    f = indicators(x.high, x.low, x.close, vix.reindex(x.index).ffill())
    a, b = averages(f)
    c = autocorr(x.close)
    s = stopped(a, b, f.sd, c)
    if not np.isfinite(c.iloc[-1]):
        raise ValueError("歷史不足 3 年,算不出停用條款")
    return dict(day=f.index[-1], c=float(f.c.iloc[-1]), vix=float(f.vix.iloc[-1]), a=float(a[-1]), b=float(b[-1]),
                sd=float(f.sd.iloc[-1]), ac=float(c.iloc[-1]), stop=bool(c.iloc[-1] >= AC_MAX), target=float(s[-1]), prev=float(s[-2]))


DEFAULT_RISK = 1.0
DEFAULT_LEVERAGE = 3
T_BEFORE_MS = 60 * 1000
PREP_BEFORE_MS = 15 * MIN
REFRESH_BEFORE_MS = 2 * MIN
WINDOW_AFTER_MS = 120 * MIN
OFFICIAL_AFTER_MS = 2 * MIN
YF_REFETCH_MS = 5 * MIN
YF_RETRY_MS, YF_RETRY_SLOW_MS = 20 * 1000, 60 * 1000
RETRY_S = 20.0
FAST_POLL_S, NEAR_POLL_S = B1.FAST_POLL_S, B1.ACTIVE_POLL_S
HOLD_POLL_S = 60.0
NEAR_STOP = 0.03
MISS_FLATTEN = 2
RESEND_MAX = 5
CONFIRM_MS, ABSENT_MS, FIRED_MS, LOST_MS = B1.CONFIRM_MS, B1.ABSENT_MS, B1.FIRED_MS, B1.LOST_MS
OWN_GAP_MS = 30 * MIN
GAP_CONFIRM_MS = 5 * MIN
READ_GAP_MS = 20 * 1000
FILL_GRACE_MS = 15 * MIN
GAP_TRADES_EVERY_MS = 20 * 1000
TRADES_BACKOFF_MAX_MS = 10 * MIN
RETRY_GAP_MS = 20 * 1000
CUT_SLOW_MS = 3 * MIN
FLAT_GAP_MS = 3 * 1000
REJECT_GAP_MS = 10 * MIN
CANCEL_GAP_MS = MIN
STOP_SLOW_MS = MIN
KS_CONFIRM_MS = 5 * 1000
TRANSIENT_CODES = (-1003, -1008, -1015, -1016, -1021, -4131, -2014, -2015)
FINAL_CUT_CODES = (-4164, -2022, -4061, -1100, -1101, -1102, -1103, -1104, -1105, -1106, -1111, -1116, -1117, -1121, -4003, -4005)
SOFT_STOP_MS = 60 * 1000
STOP_FAIL_MAX = B1.STOP_FAIL_MAX
STOP_SEND_MAX = 20
ALERT_EVERY_MS = B1.ALERT_EVERY_MS
FEE_EST = B1.FEE_EST
FINALIZE_AFTER_MS, FINALIZE_EVERY_MS, FINALIZE_GIVEUP_MS = B1.FINALIZE_AFTER_MS, B1.FINALIZE_EVERY_MS, B1.FINALIZE_GIVEUP_MS
TRADES_CHUNK_MS = 6 * DAY_MS
KEEP_CLOSED, KEEP_ORDERS, KEEP_TIDS = 200, 40, 400
ORDER, ALGO = B1.ORDER, B1.ALGO
DONE, FIRED, BAD_STOP = B1.DONE, B1.FIRED, B1.BAD_STOP
PRICE_CAP_CODES = (-4002, -4007, -4016, -4184)
FAR_STOP = 2.0

REASON_WORDS = {"adjust": "調整部位", "stop": "停損成交(單日虧損上限)", "soft_stop": "現價越過停損價而停損單沒成交,軟體備援平倉",
                "stop_crossed": "掛停損時價格已越過停損價(-2021)", "no_stop": "停損掛不上", "external": "部位在交易所端被平掉(強平 / 強制減倉 / 不是機器人的單)",
                "stale": f"連續 {MISS_FLATTEN} 個交易日沒有完成決策,部位已過時", "flag_off": "策略已關閉", "kill_switch": "帳戶斷路器清倉(當日虧損到上限)",
                "residual": "停機期間又出現部位"}
WAIT_WORDS = {"no_yahoo": "Yahoo 日線抓不到", "stale_SOXX": "SOXX 日線還沒更新到前一個交易日", "stale_SOXL": "SOXL 日線還沒更新到前一個交易日",
              "stale_^VIX": "VIX 日線還沒更新到前一個交易日", "no_today": "Yahoo 沒有今天的 SOXX(臨時休市或資料落後)", "bad_today": "今天的 SOXX 高低價不合理",
              "bad_price": "前收或永續現價不是正數", "cross_check": "Yahoo 的 SOXX 最新價與永續推估值差太多(分割?報價錯?)",
              "short_history": "SOXX 歷史不足 1,000 個交易日", "bad_rows": "日線有缺值或非正數", "jump": "SOXX 相鄰兩日收盤變動 ≥ 30%",
              "history": "歷史不足 3 年,算不出停用條款", "target_range": "算出來的目標部位超出合理範圍(資料錯誤)", "stale_price": "永續現價太舊",
              "no_price": "永續現價讀不到", "equity": "帳戶權益讀不到", "position": "部位讀數還沒穩定(或和帳上不同)", "orders": "還有單沒查清楚",
              "filters": "SOXLUSDT 下單精度讀不到", "risk": "soxl_avg_risk 超出範圍(0 < r ≤ 2)", "error": "計算時出錯",
              "gap_SOXX": "SOXX 最近 60 個交易日的日線和交易日曆對不上(中間缺一天或多一天)"}
BLOCK_WORDS = {"one_way_mode": "帳戶不是雙向持倉模式", "reserved": "SOXLUSDT 在保留清單", "lane_conflict": "portfolio 裡有 SOXLUSDT 的 lane",
               "b1_conflict": "soxl_avg 與 soxl_b1 同時為 true(設定錯誤)", "paused": "已暫停進場", "kill_switch": "帳戶斷路器",
               "bot_kill_switch": "機器人當日虧損斷路器", "margin_type": "改不成全倉模式", "flag_off": "策略已關閉",
               "opposite_open": "反方向的部位還沒平完", "unknown": "上一張單查不到結果(不重送)", "rejected": "交易所拒絕",
               "max_tries": f"補送 {RESEND_MAX} 次仍未完成", "window_over": "決策視窗已結束", "below_min": "剩下的金額低於最低下單金額",
               "min_notional": "交易所以最低金額拒絕(-4164),這次不減"}
NOTE_WORDS = {"rounded_up": "要新增的金額不到 5 USDT,湊成 5 USDT", "below_min": "要新增的金額不到 2.5 USDT,不加"}


class NotReady(Exception):

    def __init__(self, why, detail=""):
        super().__init__(f"{why}: {detail}" if detail else why)
        self.why, self.detail = why, detail


def flag_on(guards, mode):
    return mode == "real" and bool((guards or {}).get("soxl_avg"))


def holding(st):
    av = (st or {}).get("avg")
    return isinstance(av, dict) and bool(av.get("plan") or av.get("closing") or av.get("short_ms") or any(g["qty"] > 0 for g in (av.get("book") or {}).values())
                                         or any(not o["final"] for o in (av.get("orders") or {}).values()))


def needs_tick(st):
    av = (st or {}).get("avg")
    return isinstance(av, dict) and (holding(st) or any(not c.get("final") for c in av.get("closed") or []))


def position_view(st):
    av = (st or {}).get("avg")
    book = av.get("book") if isinstance(av, dict) else None
    return {f"{LANE_TAG}:{s}": {"symbol": SYM, "ps": s, "dir": SIGN[s], "qty": g["qty"], "entry": g["cost"],
                                "notional": g["qty"] * g["cost"]} for s, g in (book or {}).items() if g["qty"] > 0}


def reconcile_view(st):
    out = position_view(st)
    av = (st or {}).get("avg")
    for o in (av.get("orders") or {}).values() if isinstance(av, dict) else ():
        k = f"{LANE_TAG}:{o['side']}"
        if o["kind"] == "op" and not o["final"] and k not in out:
            out[k] = {"symbol": SYM, "ps": o["side"], "dir": SIGN[o["side"]], "qty": o["qty"], "entry": 0.0, "notional": 0.0}
    return out


def own_client_ids(st):
    av = (st or {}).get("avg")
    return {c for c, o in (av.get("orders") or {}).items() if o["kind"] == "sl" and not o["final"]} if isinstance(av, dict) else set()


def ny_date(now_ms):
    t = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc)
    return (t + timedelta(hours=B1.ny_offset_h(t.date()))).date()


def prev_session(day):
    for k in range(1, 12):
        ses = B1.session(day - timedelta(days=k))
        if ses:
            return ses
    raise ValueError(f"{day} 之前 11 天內找不到交易日")


def missed_days(av, now_ms):
    anchor, out, d = av.get("last_ok") or av.get("since") or "", [], ny_date(now_ms)
    for _ in range(15):
        if d.isoformat() <= anchor:
            break
        ses = B1.session(d)
        if ses and ses["close_ms"] + WINDOW_AFTER_MS <= now_ms:
            out.append(ses["date"])
        d -= timedelta(days=1)
    return out[::-1]


def yahoo_get(ticker, period1, period2):
    req = urllib.request.Request(YF_URL % (ticker, int(period1), int(period2)), headers={"User-Agent": YF_UA})
    with urllib.request.urlopen(req, timeout=YF_TIMEOUT_S) as r:
        return json.loads(r.read().decode("utf-8"))


def yahoo_rows(obj):
    res = obj["chart"]["result"][0]
    q, out = res["indicators"]["quote"][0], {}
    for i, ts in enumerate(res["timestamp"]):
        try:
            o, h, l, c = (float(q[k][i]) for k in ("open", "high", "low", "close"))
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (o, h, l, c)):
            continue
        day = ny_date(int(ts) * 1000).isoformat()
        out[day] = (day, h, l, c)
    return [out[k] for k in sorted(out)]


def frame(q, today, prev_day, perp_px, official):
    done = {}
    for k in ("SOXX", "SOXL", "^VIX"):
        rows = [r for r in q.get(k) or [] if r[0] < today]
        if k == "^VIX":
            rows = [r for r in rows if r[0] <= prev_day]
        if not rows or rows[-1][0] != prev_day:
            raise NotReady("stale_" + k, f"最後一個已完成的日線是 {rows[-1][0] if rows else '(沒有)'},應該是 {prev_day}")
        done[k] = rows
    now_row = [r for r in q["SOXX"] if r[0] == today]
    if not now_row:
        raise NotReady("no_today", today)
    _, hi, lo, last = now_row[-1]
    if not (hi >= lo > 0 and last > 0):
        raise NotReady("bad_today", f"高 {hi} 低 {lo} 最新 {last}")
    prev_x, prev_l = done["SOXX"][-1][3], done["SOXL"][-1][3]
    if not (prev_x > 0 and prev_l > 0 and perp_px > 0):
        raise NotReady("bad_price", f"SOXX 前收 {prev_x} SOXL 前收 {prev_l} 永續 {perp_px}")
    est = est_soxx(prev_x, prev_l, perp_px)
    if len(done["SOXX"]) < MIN_ROWS:
        raise NotReady("short_history", f"{len(done['SOXX'])} 列")
    cal, d = [], date.fromisoformat(prev_day)
    while len(cal) < CAL_ROWS and d.year in pt_guards.US_HOLIDAY_YEARS:
        if B1.session(d):
            cal.append(d.isoformat())
        d -= timedelta(days=1)
    got = [r[0] for r in done["SOXX"][-len(cal):]] if cal else []
    if got != cal[::-1]:
        miss = sorted(set(cal) - set(got))
        raise NotReady("gap_SOXX", f"少了 {miss[-1]}" if miss else "有重複或不在交易日曆上的日期")
    close = last if official else est
    rows = done["SOXX"] + [(today, max(hi, close), min(lo, close), close)]
    x = pd.DataFrame({"high": [r[1] for r in rows], "low": [r[2] for r in rows], "close": [r[3] for r in rows]},
                     index=pd.to_datetime([r[0] for r in rows]))
    vix = pd.Series([r[3] for r in q["^VIX"] if r[0] <= today], index=pd.to_datetime([r[0] for r in q["^VIX"] if r[0] <= today]), dtype=float)
    v = vix.reindex(x.index).ffill().to_numpy()
    a = x.to_numpy(float)
    if not (np.isfinite(a).all() and (a > 0).all() and np.isfinite(v[-MIN_ROWS:]).all() and (v[-MIN_ROWS:] > 0).all()):
        raise NotReady("bad_rows")
    c = a[:, 2]
    if not (np.abs(c[1:-1] / c[:-2] - 1.0) < JUMP_MAX).all():
        raise NotReady("jump")
    if not abs(last / est - 1.0) <= CROSS_MAX:
        raise NotReady("cross_check", f"Yahoo {last:.2f}、永續推估 {est:.2f}")
    if not abs(c[-1] / c[-2] - 1.0) < JUMP_MAX:
        raise NotReady("jump")
    return x, vix, dict(est=float(est), close=float(close), high=float(rows[-1][1]), low=float(rows[-1][2]), yahoo_last=float(last),
                        prev_soxx=float(prev_x), prev_soxl=float(prev_l), official=bool(official), rows=len(rows))


def _floor_step(v, step):
    return float(f"{math.floor(v / step + 1e-9) * step:.12g}")


def _ceil_step(v, step):
    return float(f"{math.ceil(v / step - 1e-9) * step:.12g}")


def target_qty(cur, w, equity, px, step, min_qty, floor=MIN_ORDER):
    tgt = "LONG" if w > 0 else "SHORT" if w < 0 else None
    want = {s: (cur[s] if s == tgt else 0.0) for s in SIDES}
    other = any(cur[s] > 0 for s in SIDES if s != tgt)
    if tgt is None:
        return want, other, None
    h = SIGN[tgt] * cur[tgt] * px / equity
    if not moves(h, w):
        return want, other, None
    need, have, note = abs(w) * equity, cur[tgt] * px, None
    if need > have:
        add, least = need - have, max(_ceil_step(floor * 1.02 / px, step), min_qty or 0.0)
        if add >= floor:
            q = _floor_step(add / px, step)
            q = q if q * px >= floor else least
        elif add >= floor / 2:
            q, note = least, "rounded_up"
        else:
            q, note = 0.0, "below_min"
        want[tgt] = round(cur[tgt] + q, 8)
    else:
        want[tgt] = min(cur[tgt], _floor_step(need / px, step))
    return want, True, note


def next_wake_s(st, guards, mode, now_ms, default_s, slow=False):
    av = (st or {}).get("avg")
    on = flag_on(guards, mode)
    if not on and not (mode == "real" and needs_tick(st)):
        return default_s
    wait = float(default_s)
    if isinstance(av, dict) and B1.needs_tick(st):
        return wait
    if isinstance(av, dict) and not (guards or {}).get("soxl_avg_dry"):
        if holding(st):
            wait = min(wait, HOLD_POLL_S)
        if av.get("urgent"):
            wait = min(wait, FAST_POLL_S)
        elif av.get("near") and not slow:
            wait = min(wait, NEAR_POLL_S)
    if on and not (isinstance(av, dict) and av.get("halt")):
        try:
            ses = B1.session_at(now_ms)
        except ValueError:
            ses = None
        if ses and not (isinstance(av, dict) and av.get("last_ok") == ses["date"]):
            t = ses["close_ms"] - T_BEFORE_MS
            for ev in (t - PREP_BEFORE_MS, t - REFRESH_BEFORE_MS, t):
                if ev > now_ms:
                    wait = min(wait, (ev - now_ms) / 1000.0 + 0.2)
                    break
            if t <= now_ms <= ses["close_ms"] + WINDOW_AFTER_MS:
                wait = min(wait, RETRY_S)
    return max(1.0, wait)


def summary(av, entries_on, note=None):
    gp, gl = float(av.get("gross_win") or 0), float(av.get("gross_loss") or 0)
    return {"ver": SPEC_VERSION, "entries_on": entries_on, "note": note, "last_ok": av.get("last_ok"), "last": av.get("last"),
            "book": av.get("book"), "stop": {s: (g or {}).get("px_s") or (g or {}).get("none") for s, g in (av.get("stop") or {}).items()},
            "plan": bool(av.get("plan")), "closing": (av.get("closing") or {}).get("reason"), "halt": (av.get("halt") or {}).get("code"),
            "wait": av.get("wait"), "n_closed": av.get("n_closed", 0), "wins": av.get("wins", 0), "cum_pnl": round(float(av.get("cum_pnl") or 0), 4),
            "profit_factor": round(gp / gl, 3) if gl > 0 else None,
            "pending_finalize": sum(1 for c in av.get("closed") or [] if not c.get("final"))}


_YF = {}


def _cfg(ctx):
    g = ctx.guards or {}
    try:
        risk = float(g.get("soxl_avg_risk", DEFAULT_RISK)) * float(getattr(ctx, "risk_scale", 1.0) or 1.0)
    except (TypeError, ValueError):
        risk = float("nan")
    try:
        lev = int(g.get("soxl_avg_leverage", DEFAULT_LEVERAGE))
    except (TypeError, ValueError):
        lev = DEFAULT_LEVERAGE
    return {"risk": risk, "risk_ok": bool(0 < risk <= 2), "leverage": lev, "dry": bool(g.get("soxl_avg_dry")),
            "resume": str(g.get("soxl_avg_resume") or "").strip(), "mask": bool(g.get("mask_equity_push"))}


def _new_state(now):
    return {"ver": SPEC_VERSION, "born_ms": now, "since": ny_date(now).isoformat(), "last_ok": None, "last": None, "miss_told": None,
            "wait": None, "told": {}, "book": {s: {"qty": 0.0, "cost": 0.0} for s in SIDES}, "orders": {}, "seq": 0, "gen": 0,
            "stop": {s: None for s in SIDES}, "plan": None, "closing": None, "halt": None, "resumed": [],
            "ext": {s: 0.0 for s in SIDES}, "ext_ms": {}, "short_ms": {}, "breach": {}, "alerts": {}, "urgent": False, "near": False,
            "susp": {}, "filled_ms": {}, "sync_ms": {}, "px": None, "step": None, "real": _new_real(now), "closed": [], "n_closed": 0, "wins": 0, "cum_pnl": 0.0,
            "gross_win": 0.0, "gross_loss": 0.0, "tl": {s: [0.0, 0.0] for s in SIDES}, "tids": [], "t_floor": now, "fcut": now}


def _new_real(now):
    return {"from_ms": now, "gross": 0.0, "turn": 0.0, "exit_qty": 0.0, "exit_notional": 0.0, "ext": 0.0, "fills": {}}


def _push(ctx, api, msg):
    tag = f"[{ctx.acct_tag}]" if getattr(ctx, "acct_tag", "") else ""
    try:
        api.discord_push(ctx.webhook, f"{tag}[SOXL AVG] {msg}")
    except Exception:
        pass


def _err(ctx, api, where, e):
    try:
        if api.emit_throttled(ctx, {"type": "error", "lane": LANE_TAG, "where": where, "err": str(e)[:300]}):
            print(f"[{LANE_TAG}] {where}: {str(e)[:160]}")
    except Exception:
        pass


def _alert(ctx, api, av, key, now, msg):
    al = av.setdefault("alerts", {})
    if now - int(al.get(key) or 0) >= ALERT_EVERY_MS:
        al[key] = int(now)
        _push(ctx, api, msg)


def _blocked(ctx):
    why = B1._blocked(ctx)
    if why:
        return why
    if (ctx.guards or {}).get("soxl_b1"):
        return "b1_conflict"
    if not flag_on(ctx.guards, ctx.mode):
        return "flag_off"
    for attr, name in (("ks_tripped", "kill_switch"), ("entries_paused", "paused"), ("bot_ks_tripped", "bot_kill_switch")):
        if getattr(ctx, attr, False):
            return name
    return None


def _filt(ctx, api, now):
    step, min_qty, tick_sz, min_notional = LS._filters(ctx, api, SYM, now)
    if not step or not tick_sz:
        raise NotReady("filters")
    return step, min_qty, tick_sz, max(MIN_ORDER, float(min_notional or 0.0))


def _price(ctx, api):
    r = api.public_get(f"{api.FAPI}/fapi/v1/ticker/price", {"symbol": SYM})
    px, t = float(r["price"]), int(r["time"])
    if not (math.isfinite(px) and px > 0):
        raise RuntimeError(f"永續現價不合理:{px}")
    return px, int(api.now_ms(ctx)) - t


def _yahoo(ctx, api, ses, now):
    t, official_ms, c = ses["close_ms"] - T_BEFORE_MS, ses["close_ms"] + OFFICIAL_AFTER_MS, _YF
    got = c.get("ms", 0) if c.get("day") == ses["date"] and c.get("q") else None
    want = (got is None or (now >= official_ms and got < official_ms)
            or (t - REFRESH_BEFORE_MS <= now < official_ms and got < t - REFRESH_BEFORE_MS)
            or (t <= now < official_ms and now - got > YF_REFETCH_MS))
    if want and now - c.get("try_ms", 0) >= (YF_RETRY_MS if c.get("fails", 0) < 5 else YF_RETRY_SLOW_MS):
        c["try_ms"] = now
        try:
            fetch = getattr(api, "yahoo", None) or yahoo_get
            q = {k: yahoo_rows(fetch(u, now // 1000 - YF_DAYS * 86400, now // 1000)) for k, u in YF_SOURCES}
            c.update(day=ses["date"], ms=int(api.now_ms(ctx)), q=q, fails=0, err="")
            got = c["ms"]
        except Exception as e:
            c.update(fails=c.get("fails", 0) + 1, err=f"{type(e).__name__}: {str(e)[:120]}")
            _err(ctx, api, "yahoo", c["err"])
    if got is None or (now >= official_ms and got < official_ms):
        return None
    return c["q"]


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float, str)) or (isinstance(v, str) and not v.strip()):
        raise ValueError(f"不是數字:{v!r}")
    x = float(v)
    if not math.isfinite(x):
        raise ValueError(f"不是有限的數字:{v!r}")
    return x


def _read_positions(ctx):
    rows = ctx.bx._req("GET", "/fapi/v2/positionRisk", {"symbol": SYM})
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("部位讀數是空的或格式不對")
    out, both = {}, None
    for r in rows:
        if not isinstance(r, dict) or r.get("symbol") != SYM or not isinstance(r.get("positionSide"), str):
            raise RuntimeError("部位讀數的列格式不對")
        s, amt, ep = r["positionSide"].upper(), _num(r.get("positionAmt")), _num(r.get("entryPrice"))
        if s == "BOTH" and both is None:
            both = amt
        elif s in SIDES and s not in out and amt * SIGN[s] >= 0 and ep >= 0:
            out[s] = (abs(amt), ep)
        else:
            raise RuntimeError("部位讀數的列重複、方向不明,或數量的正負號和方向不符")
    if both:
        raise RuntimeError("帳戶不是雙向持倉模式,但 SOXLUSDT 有部位")
    if not out and both is not None and not getattr(ctx, "hedge", False):
        return {s: (0.0, 0.0) for s in SIDES}
    if set(out) != set(SIDES):
        raise RuntimeError("部位讀數少了 LONG 或 SHORT 那一列")
    return out


def _positions(ctx):
    try:
        return _read_positions(ctx)
    except Exception as e:
        raise NotReady("position", f"{type(e).__name__}: {str(e)[:100]}")


def _order_row(child, o, tol):
    if not isinstance(child, dict) or not isinstance(child.get("status"), str) or not child["status"].strip():
        raise ValueError("訂單查詢的回應格式不對")
    oid, q, avg = _num(child.get("orderId")), _num(child.get("executedQty")), _num(child.get("avgPrice"))
    st = child["status"].strip().upper()
    if oid <= 0 or oid != int(oid) or q < 0 or avg < 0 or q > o["qty"] + tol or (q > 0 and avg <= 0) or (st == "FILLED" and q < o["qty"] - tol):
        raise ValueError("訂單查詢的回應數字不合理")
    return int(oid), st, q, avg


def _transient(err):
    code = B1._err_code(err)
    if code is not None:
        return code in TRANSIENT_CODES
    return "cooldown" in str(err) or pt_guards.classify_order_error(err) == "TRANSIENT"


def _gated(ctx):
    try:
        gate = getattr(ctx.bx, "gate", None)
        return gate is not None and not gate.precheck()[0]
    except Exception:
        return False


def _own_oids(av):
    out = {int(o["oid"]) for o in av["orders"].values() if o.get("oid")} | {int(k) for k in av["real"]["fills"]}
    for c in av["closed"]:
        out |= {int(i) for i, _ in c.get("fills") or []}
    return out


def _side_trades(ctx, api, av, s, since_ms):
    now, bad = int(api.now_ms(ctx)), av.setdefault("trades_bad", {"n": 0, "until": 0})
    if now < bad["until"]:
        return None
    try:
        rows = ctx.bx._req("GET", "/fapi/v1/userTrades", {"symbol": SYM, "startTime": max(int(since_ms), now - TRADES_CHUNK_MS), "endTime": now + 1000,
                                                          "limit": 1000})
        if not isinstance(rows, list):
            raise ValueError("成交紀錄的回應不是清單")
        mine, net, q_in, cash, oids = _own_oids(av), 0.0, 0.0, 0.0, set()
        for r in rows:
            if r["positionSide"] != s or int(_num(r["orderId"])) in mine:
                continue
            q, px = _num(r["qty"]), _num(r["price"])
            oids.add(int(_num(r["orderId"])))
            if r["side"] == ENTER[s]:
                net, q_in, cash = net + q, q_in + q, cash + q * px
            elif r["side"] == EXIT[s]:
                net -= q
            else:
                raise ValueError("成交紀錄的方向不明")
        bad.update(n=0, until=0)
        return round(net, 8), (cash / q_in if q_in else 0.0), sorted(oids)
    except Exception as e:
        limited = any(k in str(e) for k in ("HTTP 418", "HTTP 429", "cooldown", "banned", "-1003"))
        bad["n"] = bad["n"] + 1 if limited else 0
        bad["until"] = now + min(TRADES_BACKOFF_MAX_MS, GAP_TRADES_EVERY_MS * 2 ** min(max(bad["n"] - 1, 0), 8))
        _err(ctx, api, "side_trades", f"{type(e).__name__}: {e}")
        return None


def _send(ctx, api, av, kind, s, qty, trigger=None, **tag):
    bx, now = ctx.bx, int(api.now_ms(ctx))
    av["seq"] += 1
    cid = pt_guards.make_client_id(LANE_TAG, now, kind, salt=f"{kind}_{s}{av['seq']}_{av['born_ms']}")
    q = api.fmt(api.rs(qty, av["step"], api.ROUND_DOWN))
    o = av["orders"][cid] = {"kind": kind, "side": s, "qty": float(q), "sent_ms": now, "t0": now, "acc": False, "final": False, "exec": 0.0, "avg": 0.0,
                             "st": "SENDING", "err": "", **tag}
    if trigger is not None:
        o["trig"] = trigger
    try:
        api.save_state(ctx)
    except Exception as e:
        if kind == "op":
            o.update(final=True, st="SEND_FAIL", err=f"存檔失敗:{e}"[:160])
            return o
        _err(ctx, api, "save_state", e)
    for k in range(3):
        try:
            if kind == "op":
                bx.place_market(SYM, ENTER[s], q, s, client_id=cid)
            elif kind == "cl":
                bx.close_market(SYM, EXIT[s], q, s, client_id=cid)
            else:
                r = bx.place_stop(SYM, EXIT[s], trigger, s, q, client_id=cid)
                o["algo_id"] = r.get("algoId") if isinstance(r, dict) else None
            o["acc"] = True
            break
        except Exception as e:
            if k < 2 and pt_guards.classify_order_error(e) == "TRANSIENT" and "HTTP 418" not in str(e):
                api.sleep(1.5)
                continue
            o.update(err=str(e)[:160], sent_ms=int(api.now_ms(ctx)))
            if pt_guards.is_duplicate_order_err(e):
                o["acc"] = True
            elif B1._rejected(e):
                o.update(final=True, st="SEND_FAIL")
            _err(ctx, api, "send_" + kind, e)
            break
    av["urgent"] = True
    ctx.emit({"type": "avg_order", "cid": cid, "kind": kind, "side": s, "qty": o["qty"], "trig": trigger, "acc": o["acc"], "st": o["st"],
              "err": o["err"][:120]})
    return o


def _book_fill(av, o, qty, avg, now=None):
    new = round(qty - o["exec"], 8)
    if new <= 0:
        return
    if now is not None:
        av["filled_ms"][o["side"] + ("開" if o["kind"] == "op" else "減")] = int(now)
    px = (qty * avg - o["exec"] * o["avg"]) / new if avg > 0 else 0.0
    px = px if px > 0 else (avg or av.get("px") or av["book"][o["side"]]["cost"])
    o.update(exec=qty, avg=avg)
    s, r = o["side"], av["real"]
    b = av["book"][s]
    if o.get("oid"):
        r["fills"][str(o["oid"])] = qty
    r["turn"] += new * px
    if o["kind"] == "op":
        b["cost"] = (b["qty"] * b["cost"] + new * px) / (b["qty"] + new)
        b["qty"] = round(b["qty"] + new, 8)
        return
    if o["sent_ms"] < av["ext_ms"].get(s, -1) and av["ext"][s] > 0:
        cut = min(av["ext"][s], new)
        av["ext"][s], new = round(av["ext"][s] - cut, 8), round(new - cut, 8)
        r["turn"] -= cut * px
    take = min(new, b["qty"])
    r["gross"] += SIGN[s] * (px - b["cost"]) * take
    r["exit_qty"] += take
    r["exit_notional"] += take * px
    b["qty"] = round(b["qty"] - take, 8)
    if b["qty"] <= 0:
        b.update(qty=0.0, cost=0.0)


def _infer(av, o, pos, now=None):
    q, px = pos[o["side"]]
    have, left = av["book"][o["side"]]["qty"], round(o["qty"] - o["exec"], 8)
    got = min(round(q - have, 8), left) if o["kind"] == "op" else min(round(have - q, 8), left)
    if got > 0:
        old = o["exec"] * o["avg"]
        fill_px = px if o["kind"] == "op" and px > 0 else (av.get("px") or av["book"][o["side"]]["cost"] or px)
        _book_fill(av, o, round(o["exec"] + got, 8), (old + got * fill_px) / (o["exec"] + got), now)


def _refresh(ctx, api, av, pos, now, again=True, only=None):
    tol, listing = (av.get("step") or 0.01) / 2, None
    for cid, o in av["orders"].items():
        if o["final"] or (only and o["kind"] not in only):
            continue
        row = failed = None
        try:
            if not again and o.get("q_bad") == now:
                raise RuntimeError(o.get("q_err") or "這一輪稍早查詢失敗")
            if o["kind"] != "sl":
                child = B1._get(ctx.bx, ORDER, {"symbol": SYM, "origClientOrderId": cid})
            else:
                child, a = None, B1._get(ctx.bx, ALGO, {"clientAlgoId": cid})
                if a is not None:
                    if not isinstance(a, dict) or not isinstance(a.get("algoStatus"), str) or not a["algoStatus"].strip():
                        raise ValueError("條件單查詢的回應格式不對")
                    st = a["algoStatus"].strip().upper()
                    o.update(acc=True, seen=True, algo_id=a.get("algoId") or o.get("algo_id"))
                    oid = str(a.get("actualOrderId") or "0")
                    if oid.isdigit() and int(oid) > 0:
                        o["fired"] = True
                        child = B1._get(ctx.bx, ORDER, {"symbol": SYM, "orderId": int(oid)})
                    elif st in FIRED:
                        o.update(fired=True, st=st)
                    else:
                        o.update(st=st, final=st in DONE)
                        o.pop("odd_ms", None)
                        continue
            if child is not None:
                row = _order_row(child, o, tol)
        except Exception as e:
            failed = o["q_err"] = (f"{type(e).__name__}: {e}" if o.get("q_bad") != now or again else str(e))[:160]
            o["q_bad"] = now
        if failed and o["kind"] == "sl" and not o.get("fired"):
            if listing is None:
                try:
                    listing = {a.get("clientAlgoId"): a for a in ctx.bx.open_algos(SYM, strict=True) if isinstance(a, dict) and a.get("algoId")}
                except Exception:
                    listing = {}
            if cid in listing:
                o.update(acc=True, seen=True, algo_id=listing[cid]["algoId"])
                o.pop("odd_ms", None)
                continue
        if row is not None:
            o.update(acc=True, oid=row[0], st=row[1])
            _book_fill(av, o, row[2], row[3], now)
            o["final"] = o["st"] in DONE
        if o["final"]:
            o.pop("odd_ms", None)
            continue
        since = now - int(o.setdefault("odd_ms", now))
        av["urgent"] = True
        if row is not None:
            if since >= FIRED_MS and pos is not None:
                o.update(final=True, st="STUCK")
                _infer(av, o, pos, now)
                ctx.emit({"type": "avg_order_stuck", "cid": cid, **o})
            continue
        soon = o.get("fired") or o["kind"] != "sl" or not o.get("seen")
        if pos is not None and (o["acc"] and since >= (FIRED_MS if soon else LOST_MS) or failed and not o["acc"] and now - o["sent_ms"] >= FIRED_MS):
            o.update(final=True, st="UNKNOWN")
            _infer(av, o, pos, now)
            ctx.emit({"type": "avg_order_unknown", "cid": cid, **o})
        elif not failed and not o["acc"] and now - o["sent_ms"] >= ABSENT_MS:
            o.update(final=True, st="ABSENT")
    if any(o["kind"] == "sl" and o["exec"] > 0 and not o.get("hit") for o in av["orders"].values()):
        for o in av["orders"].values():
            if o["kind"] == "sl" and o["exec"] > 0:
                o["hit"] = True
        _start_close(av, "stop", now, True)


def _cancel(ctx, api, av, pos, orders, gap_ms=0):
    now, tried = int(api.now_ms(ctx)), False
    for o in orders:
        if o.get("algo_id") and not o.get("fired") and now - int(o.get("cancel_ms") or 0) >= gap_ms:
            o["cancel_ms"], o["cancel_n"], tried = now, int(o.get("cancel_n") or 0) + 1, True
            try:
                ctx.bx.cancel_algo(o["algo_id"])
            except Exception as e:
                if not pt_guards.is_benign_cancel_err(e):
                    _err(ctx, api, "cancel", e)
    if tried:
        _refresh(ctx, api, av, pos, now)
    return [o for o in orders if not o["final"]]


def _sweep(ctx, api, keep=()):
    rows = [a for a in ctx.bx.open_algos(SYM, strict=True) if a.get("clientAlgoId") not in keep]
    for a in rows:
        ctx.emit({"type": "avg_stray_order", "cid": a.get("clientAlgoId"), "algo_id": a.get("algoId")})
        try:
            ctx.bx.cancel_algo(a["algoId"])
        except Exception as e:
            if not pt_guards.is_benign_cancel_err(e):
                _err(ctx, api, "cancel", e)
    return not rows


def _prune(av):
    gens = {(g or {}).get("gen") for g in av["stop"].values()}
    day = (av["plan"] or {}).get("date")
    old = [c for c, o in av["orders"].items() if o["final"] and o.get("gen") not in gens and (day is None or o.get("plan") != day)]
    for c in old[:-KEEP_ORDERS]:
        del av["orders"][c]


def _start_close(av, reason, now, halt):
    c = av["closing"]
    if c:
        if halt and not c["halt"]:
            c.update(halt=True, reason=reason)
        if reason == "kill_switch" and not c.get("ks"):
            c["ks"] = True
            c.pop("rej", None)
    else:
        av["closing"] = {"reason": reason, "halt": bool(halt), "ms": int(now)}
    av["urgent"] = True


def tick(ctx, api):
    st, now = ctx.st, int(api.now_ms(ctx))
    on, cfg = flag_on(ctx.guards, ctx.mode), _cfg(ctx)
    av = st.get("avg")
    if not isinstance(av, dict):
        if not on:
            return
        av = st["avg"] = _new_state(now)
        ctx.emit({"type": "avg_activate", "ver": SPEC_VERSION, "risk": cfg["risk"], "dry": cfg["dry"]})
        _push(ctx, api, f"🆕 策略啟用({SPEC_VERSION}):風險倍數 {cfg['risk']:g},每個美股交易日收盤前 60 秒決策一次"
                        + (";dry 模式:只計算與推播,不送單" if cfg["dry"] else ""))
    for k in ("susp", "filled_ms", "sync_ms"):
        av.setdefault(k, {})
    if on and not getattr(ctx, "avg_boot", False):
        ctx.avg_boot = True
        last = date(max(pt_guards.US_HOLIDAY_YEARS), 12, 31)
        if ny_date(now) > last - timedelta(days=CAL_ROWS):
            _push(ctx, api, f"📅 美股假日表只到 {last.year} 年底:請更新 pt_guards.US_MARKET_HOLIDAYS / US_HOLIDAY_YEARS 與 soxl_b1.US_HALF_DAYS;"
                            f"{last.year + 1} 年起沒有假日表就不決策")
    if B1.needs_tick(st):
        ctx.avg_diag = summary(av, on, "等 soxl_b1 收工")
        return
    h = av["halt"]
    if h and on and cfg["resume"] == h["code"]:
        av["resumed"] = (av["resumed"] + [h["code"]])[-50:]
        av.update(halt=None, since=ny_date(now).isoformat(), miss_told=None)
        ctx.emit({"type": "avg_resume", "code": h["code"]})
        _push(ctx, api, f"▶️ 已恢復(停機代號 {h['code']});下一個紐約收盤前 60 秒重新決策")
    for fn in ((_decide,) if cfg["dry"] else (_finalize, _decide, _manage)):
        try:
            for _ in range(8):
                if not fn(ctx, api, av, cfg, int(api.now_ms(ctx))):
                    break
        except Exception as e:
            _err(ctx, api, fn.__name__, f"{type(e).__name__}: {e}")
            if fn is _manage:
                av["urgent"] = True
                if holding(st):
                    _alert(ctx, api, av, "manage", now, f"⚠️ 查詢 / 管理部位時出錯,每輪重試中:{str(e)[:100]}")
    ctx.avg_diag = summary(av, on)


def _decide(ctx, api, av, cfg, now):
    if av["halt"] or av["closing"] or av["plan"] or not flag_on(ctx.guards, ctx.mode):
        return False
    try:
        ses = B1.session_at(now)
        prev = prev_session(date.fromisoformat(ses["date"])) if ses else None
    except ValueError as e:
        if av.get("calendar_alert") != now // DAY_MS:
            av["calendar_alert"] = now // DAY_MS
            _push(ctx, api, f"⚠️ {e},無法判斷開收盤時間 → 不決策,請更新假日表")
        return False
    if not ses or av["last_ok"] == ses["date"]:
        return False
    t = ses["close_ms"] - T_BEFORE_MS
    if now < t - PREP_BEFORE_MS or now > ses["close_ms"] + WINDOW_AFTER_MS:
        return False
    try:
        q = _yahoo(ctx, api, ses, now)
        if now < t:
            return False
        if not cfg["risk_ok"]:
            raise NotReady("risk", f"{cfg['risk']}")
        if q is None:
            raise NotReady("no_yahoo", _YF.get("err") or "")
        try:
            plan = _make_plan(ctx, api, av, cfg, ses, prev["date"], q, now)
        except NotReady:
            raise
        except Exception as e:
            _err(ctx, api, "make_plan", f"{type(e).__name__}: {e}")
            raise NotReady("error", f"{type(e).__name__}: {str(e)[:100]}")
    except NotReady as e:
        told = av["told"] if av["told"].get("date") == ses["date"] else {"date": ses["date"], "why": []}
        if e.why not in told["why"]:
            told["why"].append(e.why)
            ctx.emit({"type": "avg_wait", "date": ses["date"], "why": e.why, "detail": e.detail[:200]})
            _push(ctx, api, f"⏳ {ses['date']} 還不能決策:{WAIT_WORDS.get(e.why, e.why)}" + (f"({e.detail[:80]})" if e.detail else "")
                            + ";視窗內每 20 秒重試,不會下單")
        av.update(told=told, wait={"date": ses["date"], "why": e.why, "detail": e.detail[:200], "ms": now}, urgent=av["urgent"])
        return False
    av["wait"] = None
    if cfg["dry"]:
        av.update(last_ok=ses["date"], last=_plan_view(plan, None))
        ctx.emit({"type": "avg_dry", **av["last"]})
        _push(ctx, api, "🧪 dry(不送單)" + _plan_text(plan, None, cfg))
    else:
        av["plan"] = plan
        ctx.emit({"type": "avg_decision", **_plan_view(plan, None)})
    api.save_state(ctx)
    return False


def _make_plan(ctx, api, av, cfg, ses, prev_day, q, now):
    dry = cfg["dry"]
    step, min_qty, _tick, floor = _filt(ctx, api, now)
    if not dry and any(not o["final"] and (o["kind"] != "sl" or o.get("fired") or not o["acc"]) for o in av["orders"].values()):
        raise NotReady("orders")
    p1 = _positions(ctx)
    try:
        px, age = _price(ctx, api)
    except Exception as e:
        raise NotReady("no_price", f"{type(e).__name__}: {str(e)[:100]}")
    if not -PRICE_MAX_AGE_MS <= age <= PRICE_MAX_AGE_MS:
        raise NotReady("stale_price", f"{age / 1000:.0f} 秒前")
    eq = LS._equity(ctx, api, None)
    if not eq or not eq > 0:
        raise NotReady("equity")
    x, vix, info = frame(q, ses["date"], prev_day, px, now >= ses["close_ms"] + OFFICIAL_AFTER_MS)
    try:
        v = advice(x, vix)
    except ValueError as e:
        raise NotReady("history", str(e))
    if not (math.isfinite(v["target"]) and abs(v["target"]) <= TARGET_MAX):
        raise NotReady("target_range", f"{v['target']}")
    p2 = _positions(ctx)
    tol = step / 2
    cur = {s: (p2[s][0] if dry else av["book"][s]["qty"]) for s in SIDES}
    if any(abs(p1[s][0] - p2[s][0]) > tol or abs(p2[s][0] - cur[s]) > tol for s in SIDES):
        raise NotReady("position", f"讀數 {p1['LONG'][0]:g}/{p1['SHORT'][0]:g} → {p2['LONG'][0]:g}/{p2['SHORT'][0]:g},帳上 {cur['LONG']:g}/{cur['SHORT']:g}")
    w = cfg["risk"] * v["target"]
    want, go, note = target_qty(cur, w, eq, px, step, min_qty, floor)
    return {"date": ses["date"], "ms": int(now), "win_end": ses["close_ms"] + WINDOW_AFTER_MS, "E": float(eq), "P": px, "w": w,
            "h": sum(SIGN[s] * cur[s] for s in SIDES) * px / eq, "go": bool(go), "note": note, "cur": cur, "want": want,
            "limit": LIMIT * cfg["risk"], "floor": floor, "stage": "legs", "no_add": None, "no_cut": {}, "prepared": False,
            "sig": {**{k: v[k] for k in ("c", "vix", "a", "b", "sd", "ac", "stop", "target")}, **info}}


def _plan_view(p, av):
    out = {k: p[k] for k in ("date", "E", "P", "w", "h", "go", "note", "want", "no_add", "no_cut", "sig")}
    if av is not None:
        out["after"] = sum(SIGN[s] * av["book"][s]["qty"] for s in SIDES) * p["P"] / p["E"]
        out["book"] = {s: dict(av["book"][s]) for s in SIDES}
        out["stop"] = {s: (g or {}).get("px_s") or (g or {}).get("none") for s, g in av["stop"].items()}
    return out


def _plan_text(p, av, cfg):
    g = p["sig"]
    lines = [f"📊 {p['date']} 決策:SOXX {g['close']:.2f}({'官方收盤' if g['official'] else '永續推估'})、VIX {g['vix']:.1f} → "
             f"A {g['a']:+.2f}、B {g['b']:+.2f}、SOXL 日波動 {g['sd']:.1%}" + (f";自相關 {g['ac']:+.2f} ≥ {AC_MAX} → A 停用" if g["stop"] else ""),
             f"目標 {p['w']:+.1%} 權益(風險倍數 {cfg['risk']:g});原本 {p['h']:+.1%} → "
             + ("差距不到 25%,不動" if not p["go"] else "調整")]
    if av is not None:
        held = [f"{s} {av['book'][s]['qty']:g}" for s in SIDES if av["book"][s]["qty"] > 0]
        lines[-1] += f";現在 {sum(SIGN[s] * av['book'][s]['qty'] for s in SIDES) * p['P'] / p['E']:+.1%}({'、'.join(held) or '空手'})"
        for s in SIDES:
            sp = av["stop"][s]
            if sp:
                lines.append(f"單日虧損上限 {p['limit']:.0%}:{s} " + (f"停損 {sp['px_s']}" if not sp.get("none") else
                             "部位小,單日不可能賠到上限,不用掛" if sp["none"] == "small" else f"停損價 {sp['px_s']} 超出交易所價格上限,不掛(由程式盯)"))
    else:
        lines[-1] += ";目標數量 " + "、".join(f"{s} {q:g}" for s, q in p["want"].items() if q > 0) if any(p["want"].values()) else ";目標空手"
    notes = ([NOTE_WORDS.get(p["note"], p["note"])] if p["note"] else []) \
        + ([f"沒有開倉 / 加碼:{BLOCK_WORDS.get(p['no_add'], p['no_add'])}"] if p["no_add"] else []) \
        + [f"{s} 沒有減到目標:{BLOCK_WORDS.get(v, v)}" for s, v in p["no_cut"].items()]
    return "\n".join(lines + (["備註:" + ";".join(notes)] if notes else []))


def _manage(ctx, api, av, cfg, now):
    on = flag_on(ctx.guards, ctx.mode)
    if not (on or holding(ctx.st)):
        return False
    step = LS._filters(ctx, api, SYM, now)[0] or av.get("step")
    if not step:
        raise RuntimeError("SOXLUSDT 下單精度讀不到")
    av.update(step=step, urgent=False, near=False)
    tol, book, p = step / 2, av["book"], av["plan"]
    if p and not av["closing"] and "pos_bad_ms" not in av and not _gated(ctx) \
            and any(not o["final"] and o["kind"] != "sl" for o in av["orders"].values()):
        _refresh(ctx, api, av, None, now, only=("op", "cl"))
        if not av["closing"] and not any(not o["final"] and o["kind"] != "sl" for o in av["orders"].values()):
            _adjust(ctx, api, av, cfg, None, tol, now)
            av.pop("again", None)
    try:
        pos = _read_positions(ctx)
        if now - int(av.pop("pos_bad_ms", None) or now) > READ_GAP_MS:
            av["short_ms"] = {}
    except Exception as e:
        pos = None
        av.setdefault("pos_bad_ms", int(now))
        _err(ctx, api, "positions", f"{type(e).__name__}: {e}")
        if av["short_ms"]:
            av["urgent"] = True
        elif holding(ctx.st) or len(av["sync_ms"]) < len(SIDES):
            av["near"] = True
        if holding(ctx.st):
            _alert(ctx, api, av, "manage", now, f"⚠️ 部位讀不到,每輪重試中(查單、停損、軟體備援照常;核對部位與清外來的單先跳過):{str(e)[:100]}")
    _refresh(ctx, api, av, pos, now, again=False)
    for o in av["orders"].values():
        if o["st"] in ("STUCK", "UNKNOWN") and not o.get("told"):
            o["told"] = True
            _push(ctx, api, "⚠️ 有一張單送出 / 觸發後超過 60 秒還查不到完整結果,已改以實際部位為準繼續管理,請到交易所核對這張單的成交")
    if pos is not None and _reconcile(ctx, api, av, cfg, pos, tol, now):
        return True
    h, today = av["halt"], ny_date(now).isoformat()
    if h and on and h.get("told") != today:
        h["told"] = today
        _push(ctx, api, f"🛑 仍在停機({REASON_WORDS.get(h['reason'], h['reason'])});不進場。"
                        f"要恢復:把 guards.json 的 soxl_avg_resume 設成 \"{h['code']}\" 後重啟")
    held = any(book[s]["qty"] > tol for s in SIDES)
    stale = on and not av["halt"] and _missed(ctx, api, av, now)
    ks = held and bool(getattr(ctx, "ks_tripped", False) and (ctx.guards or {}).get("kill_switch_flatten"))
    if not ks and av.get("ks"):
        k = av.pop("ks")
        if held and not k["ok"] and not k["told"]:
            _push(ctx, api, "ℹ️ 帳戶斷路器跳了一下就解除(可能是帳戶讀數錯誤觸發):本模組沒有清倉")
    if held:
        why = ("residual" if av["halt"] else "kill_switch" if ks and _ks_confirmed(ctx, api, av, now)
               else "flag_off" if not on else "stale" if stale and not av["plan"] else None)
        if why and (not av["closing"] or why == "kill_switch"):
            _start_close(av, why, now, why in ("residual", "kill_switch"))
    if not av["closing"]:
        _watch_stop(ctx, api, av, tol, now)
    if av["closing"]:
        return _flatten(ctx, api, av, cfg, pos, tol, now)
    if av["plan"]:
        return _adjust(ctx, api, av, cfg, pos, tol, now)
    ok = _ensure_stops(ctx, api, av, pos, tol, now)
    if av["closing"] or av.pop("again", False):
        return True
    if ok and pos is not None and all(abs(book[s]["qty"] - pos[s][0]) <= tol for s in SIDES):
        _sweep(ctx, api, own_client_ids(ctx.st))
    _prune(av)
    return False


def _ks_confirmed(ctx, api, av, now):
    k = av.setdefault("ks", {"ms": int(now), "ok": False, "told": False})
    if k["ok"]:
        return True
    if now - k["ms"] < KS_CONFIRM_MS:
        av["urgent"] = True
        return False
    k["ms"], av["near"] = int(now), True
    try:
        eq = _num(ctx.bx.account_equity())
        if not eq > 0:
            raise ValueError(f"帳戶權益讀到 {eq}")
    except Exception as e:
        _err(ctx, api, "ks_confirm", f"{type(e).__name__}: {e}")
        return False
    st, g = ctx.st, ctx.guards or {}
    base = st.get("day_start_equity")
    if g.get("kill_switch_transfer_aware"):
        base = pt_guards.account_ks_base(base, st.get("day_transfer_net"))[0]
    if pt_guards.kill_switch_state(base, eq, g)[0]:
        k["ok"] = True
        return True
    if not k["told"]:
        k["told"] = True
        ctx.emit({"type": "avg_ks_unconfirmed", "equity": eq})
        _push(ctx, api, f"ℹ️ 帳戶斷路器跳了,但重新讀到的帳戶權益是 {eq:.2f}、沒有到日虧損上限:可能是讀數錯誤觸發 → 不清倉(斷路器解除前不加碼),持續確認中")
    return False


def _missed(ctx, api, av, now):
    try:
        days = missed_days(av, now)
        ses = B1.session_at(now)
    except ValueError:
        return False
    if days and av.get("miss_told") != days[-1]:
        av["miss_told"] = days[-1]
        w = av.get("wait") or {}
        why = WAIT_WORDS.get(w.get("why"), w.get("why")) if w.get("date") == days[-1] else "機器人沒開,或整個視窗都輪不到決策"
        ctx.emit({"type": "avg_missed", "date": days[-1], "n": len(days), "why": w.get("why") if w.get("date") == days[-1] else None})
        _push(ctx, api, f"⚠️ {days[-1]} 沒有完成決策({why})→ 部位與停損照舊" + (f";已連續 {len(days)} 個交易日" if len(days) > 1 else "")
                        + f"。連續 {MISS_FLATTEN} 個交易日且有部位就市價平倉")
    open_now = bool(ses) and av["last_ok"] != ses["date"] and \
        ses["close_ms"] - T_BEFORE_MS - PREP_BEFORE_MS <= now <= ses["close_ms"] + WINDOW_AFTER_MS
    return len(days) >= MISS_FLATTEN and not open_now


def _reconcile(ctx, api, av, cfg, pos, tol, now):
    book = av["book"]
    for s in SIDES:
        gap = round(book[s]["qty"] - pos[s][0], 8)
        key = s + ("少" if gap > 0 else "多")
        busy = any(o["side"] == s and not o["final"] and (o.get("fired") or not o["acc"] or o["kind"] != "sl") for o in av["orders"].values())
        for k in (s + "少", s + "多"):
            if k != key or abs(gap) <= tol or busy:
                av["short_ms"].pop(k, None)
            if k != key or abs(gap) <= tol:
                av["susp"].pop(k, None)
        if abs(gap) <= tol:
            av["sync_ms"][s] = int(now)
        if abs(gap) <= tol or busy:
            continue
        first = av["short_ms"].setdefault(key, now)
        if now - first < CONFIRM_MS:
            av["urgent"] = True
            continue
        mine = next((o for o in av["orders"].values() if gap > 0 and o["side"] == s and o["kind"] != "op"
                     and (o["st"] in ("UNKNOWN", "STUCK") or o["st"] == "ABSENT" and o["kind"] == "cl" and not o.get("checked"))
                     and round(o["qty"] - o["exec"], 8) >= gap - tol and now - o["sent_ms"] <= OWN_GAP_MS), None)
        if mine:
            _infer(av, mine, pos, now)
            mine["checked"] = True
            ctx.emit({"type": "avg_position_fix", "side": s, "gap": gap, "book": dict(book[s]), "own": mine["kind"]})
            _push(ctx, api, f"ℹ️ {s} 部位比帳上少 {gap:g},和先前那張查不到結果的{'停損' if mine['kind'] == 'sl' else '減倉'}單對得上,已補記成它的成交")
            if mine["kind"] == "sl":
                mine["hit"] = True
                _start_close(av, "stop", now, True)
            return True
        su = av["susp"].setdefault(key, {"ms": int(first), "try_ms": 0, "told": False})
        grace = now - int(av["filled_ms"].get(s + ("開" if gap > 0 else "減")) or 0) < FILL_GRACE_MS
        how = "trades" if su.get("ok_gap") == gap else None
        late = now - first >= GAP_CONFIRM_MS
        if how is None and now - su["try_ms"] >= (MIN if late else GAP_TRADES_EVERY_MS):
            su["try_ms"] = int(now)
            loose = [int(o.get("t0") or o["sent_ms"]) - 5000 for o in av["orders"].values()
                     if o["side"] == s and o["kind"] != "sl" and o["st"] in ("UNKNOWN", "STUCK", "ABSENT") and o["qty"] - o["exec"] > tol]
            got = _side_trades(ctx, api, av, s, min([int(av["sync_ms"].get(s) or 0) - 2 * MIN] + loose))
            if got is not None and (-got[0] if gap > 0 else got[0]) >= abs(gap) - tol:
                how, su["ok_gap"] = "trades", gap
        if how is None and gap < 0 and not grace and late:
            how = "readings"
        if how is None:
            av["near"] = av["near"] or not late
            if not su["told"] and not grace:
                su["told"] = True
                ctx.emit({"type": "avg_position_suspect", "side": s, "gap": gap})
                _push(ctx, api, f"⚠️ {s} 部位讀數比帳上{'少' if gap > 0 else '多'} {abs(gap):g}:先不進場、帳與停損都不動,"
                                + ("等成交紀錄確認(光靠讀數不改帳)" if gap > 0 else "等成交紀錄或連續 5 分鐘的讀數確認"))
            elif gap > 0 and late and not grace:
                _alert(ctx, api, av, "susp" + s, now, f"⚠️ {s} 部位讀數比帳上少 {gap:g} 已經 {(now - first) // MIN} 分鐘,成交紀錄裡沒有對應的平倉:"
                                                      "帳與停損維持不動、不進場;讀數和帳上一致就恢復正常。要重來 → 關掉 soxl_avg(平倉收工)後再開")
            continue
        if gap < 0 and not (av["stop"][s] or av["closing"] or av["halt"]):
            eq = LS._equity(ctx, api, None)
            ref = pos[s][1] if pos[s][1] > 0 else (av.get("px") or 0.0)
            if not eq or not eq > 0 or not ref > 0:
                av["urgent"] = True
                _alert(ctx, api, av, "adopt", now, f"⚠️ 交易所上有沒有紀錄的 {s} 部位,但帳戶權益或均價讀不到,暫時算不出停損價,每輪重試中")
                continue
            av["stop"][s] = _stop_spec(ctx, api, av, s, pos[s][0], ref, eq, LIMIT * (cfg["risk"] if cfg["risk_ok"] else DEFAULT_RISK),
                                       ny_date(now).isoformat(), now)
        av["short_ms"].pop(key)
        av["susp"].pop(key, None)
        av["sync_ms"][s] = int(now)
        b = book[s]
        if gap > 0:
            _gone(av, s, gap, pos[s][0], now)
            _start_close(av, "external", now, True)
        else:
            b.update(qty=round(pos[s][0], 8), cost=pos[s][1] if pos[s][1] > 0 else b["cost"])
        word = "成交紀錄對得上" if how == "trades" else "讀數連續 5 分鐘都一樣"
        ctx.emit({"type": "avg_position_fix", "side": s, "gap": gap, "book": dict(b), "how": how})
        _push(ctx, api, f"⚠️ {s} 部位和帳上差 {abs(gap):g}(交易所{'少' if gap > 0 else '多'};{word}),已改以交易所的部位為準"
                        + (";視為交易所端平倉 → 全部平倉並停機" if gap > 0 else ";已接手並重掛停損"))
        return True
    return False


def _gone(av, s, gap, left, now):
    b, r = av["book"][s], av["real"]
    px = av.get("px") or b["cost"]
    r["gross"] += SIGN[s] * (px - b["cost"]) * gap
    r["turn"] += gap * px
    r["exit_qty"] += gap
    r["exit_notional"] += gap * px
    r["ext"] += gap
    av["ext"][s], av["ext_ms"][s] = round(av["ext"][s] + gap, 8), now
    b["qty"] = round(left, 8)
    if b["qty"] <= 0:
        b.update(qty=0.0, cost=0.0)


def _stop_spec(ctx, api, av, s, qty, ref, equity, limit, day, now):
    w = SIGN[s] * qty * ref / equity
    px = stop_price(ref, w, limit)
    av["gen"] += 1
    spec = {"ref": float(ref), "w": w, "limit": limit, "day": day, "gen": av["gen"], "px": None, "px_s": None}
    if px is None or px <= 0:
        return {**spec, "none": "small"}
    px_s = api.fmt(api.rs(px, _filt(ctx, api, now)[2], api.ROUND_HALF_UP))
    return {**spec, "px": float(px_s), "px_s": px_s}


def _ensure_stops(ctx, api, av, pos, tol, now):
    return all([_ensure_stop(ctx, api, av, pos, s, tol, now) for s in sorted(SIDES, key=lambda s: av["book"][s]["qty"] <= tol)])


def _ensure_stop(ctx, api, av, pos, s, tol, now):
    spec, qty = av["stop"][s], av["book"][s]["qty"]
    stops = [o for o in av["orders"].values() if o["kind"] == "sl" and o["side"] == s and not o["final"]]
    if any(o.get("fired") or not o["acc"] for o in stops):
        av["urgent"] = True
        return False
    if qty <= tol or not spec or spec.get("none"):
        _drop_old(ctx, api, av, pos, stops, now)
        return True
    good = [o for o in stops if abs(o["qty"] - qty) < tol and o.get("trig") == spec["px_s"]][:1]
    if not good:
        tried = [o for o in av["orders"].values() if o["kind"] == "sl" and o.get("gen") == spec["gen"]]
        bad = sum(o["st"] in BAD_STOP for o in tried)
        over = bad >= STOP_FAIL_MAX or len(tried) >= STOP_SEND_MAX
        cover = sum(o["qty"] for o in stops if o.get("seen")) >= qty - tol
        if over and not cover:
            _start_close(av, "no_stop", now, True)
            return False
        if now - int(spec.get("fail_ms") or 0) < (STOP_SLOW_MS if over else RETRY_GAP_MS) or _gated(ctx):
            av["urgent"] = av["urgent"] or not over
            return over
        for k in [k for k, x in av["orders"].items() if over and x in tried and x["final"] and x["st"] in BAD_STOP][:-STOP_FAIL_MAX]:
            del av["orders"][k]
        o = _send(ctx, api, av, "sl", s, qty, spec["px_s"], gen=spec["gen"])
        code = B1._err_code(o["err"])
        if o["final"]:
            spec["fail_ms"] = int(now)
        if o["final"] and code == -2021:
            _start_close(av, "stop_crossed", now, True)
        elif o["final"] and s == "SHORT" and (code in PRICE_CAP_CODES or spec["px"] >= FAR_STOP * spec["ref"]):
            spec["none"] = "cap"
            ctx.emit({"type": "avg_stop_cap", "px": spec["px"], "err": o["err"][:120]})
            _push(ctx, api, f"ℹ️ 空單停損價 {spec['px_s']} 交易所不收(超出價格上限):不掛單,改由程式每輪比對現價")
        elif o["final"] and cover:
            _alert(ctx, api, av, "stop", now, f"⚠️ 新的停損掛不上(第 {bad + 1} 次);舊的停損單還掛著、數量足夠 → 不平倉,"
                                              f"{'60' if bad + 1 >= STOP_FAIL_MAX else '20'} 秒後再試:{o['err'][:80]}")
        elif o["final"]:
            _alert(ctx, api, av, "stop", now, f"⚠️ 停損掛不上(第 {bad + 1} 次;{STOP_FAIL_MAX} 次就市價平倉並停機):{o['err'][:80]}")
        elif o["acc"]:
            av["again"] = True
            ctx.emit({"type": "avg_stop_set", "side": s, "qty": qty, "trigger": spec["px"]})
        return over and o["final"]
    if not good[0].get("seen"):
        av["urgent"] = True
        return False
    _drop_old(ctx, api, av, pos, [o for o in stops if o is not good[0]], now)
    return True


def _drop_old(ctx, api, av, pos, olds, now):
    for o in _cancel(ctx, api, av, pos, olds, CANCEL_GAP_MS):
        if int(o.get("cancel_n") or 0) >= 2 and not o.get("told_old"):
            o["told_old"] = True
            ctx.emit({"type": "avg_old_stop_stuck", "side": o["side"], "trig": o.get("trig"), "qty": o["qty"]})
            _push(ctx, api, f"⚠️ 舊的停損單({o['side']} {o.get('trig')} × {o['qty']:g})撤不掉,每分鐘重試中;新的停損已經掛好,兩張並存不影響部位")


def _watch_stop(ctx, api, av, tol, now):
    live = [s for s in SIDES if av["book"][s]["qty"] > tol and (av["stop"][s] or {}).get("px")]
    if not live:
        av["breach"] = {}
        return
    try:
        px, age = _price(ctx, api)
    except Exception as e:
        av["near"] = True
        return _err(ctx, api, "price", f"{type(e).__name__}: {e}")
    if not -PRICE_MAX_AGE_MS <= age <= PRICE_MAX_AGE_MS:
        av["near"] = True
        return
    av["px"] = px
    for s in live:
        sp = av["stop"][s]
        if not (px <= sp["px"] if s == "LONG" else px >= sp["px"]):
            av["breach"].pop(s, None)
            av["near"] = av["near"] or abs(px / sp["px"] - 1.0) < NEAR_STOP
            continue
        av["urgent"] = True
        if sp.get("none") or now - av["breach"].setdefault(s, now) >= SOFT_STOP_MS:
            ctx.emit({"type": "avg_soft_stop", "side": s, "px": px, "stop": sp["px"]})
            _start_close(av, "soft_stop", now, True)
    for s in [k for k in av["breach"] if k not in live]:
        del av["breach"][s]


def _adjust(ctx, api, av, cfg, pos, tol, now):
    p, book = av["plan"], av["book"]
    if any(not o["final"] and o["kind"] != "sl" for o in av["orders"].values()):
        av["urgent"] = True
        return False
    mine = [o for o in av["orders"].values() if o.get("plan") == p["date"]]
    if p["stage"] == "legs":
        in_window = now <= p["win_end"]
        leg = None
        for s in SIDES:
            extra = round(book[s]["qty"] - p["want"][s], 8)
            if extra <= tol or p["no_cut"].get(s):
                continue
            sent = [o for o in mine if o["kind"] == "cl" and o["side"] == s]
            last = sent[-1] if sent else None
            code = B1._err_code(last["err"]) if last and last["st"] == "SEND_FAIL" else None
            why = ("unknown" if last and last["st"] in ("UNKNOWN", "STUCK") else "min_notional" if code == -4164
                   else "rejected" if code in FINAL_CUT_CODES else None if in_window else "window_over")
            if why:
                p["no_cut"][s] = why
                ctx.emit({"type": "avg_cut_stopped", "side": s, "why": why, "left": extra})
                continue
            leg = ("cl", s, extra, sent)
            break
        tgt = next((s for s in SIDES if p["want"][s] > 0), None)
        more = round(p["want"][tgt] - book[tgt]["qty"], 8) if tgt else 0.0
        if leg is None and more > tol and not p["no_add"]:
            sent = [o for o in mine if o["kind"] == "op"]
            last = sent[-1] if sent else None
            why = ("opposite_open" if any(book[s]["qty"] > tol for s in SIDES if s != tgt)
                   else "unknown" if last and last["st"] in ("UNKNOWN", "STUCK") or any(o["st"] == "FOUND" or o["st"] == "ABSENT" and o.get("checked") for o in sent)
                   else "rejected" if last and last["st"] == "SEND_FAIL" and not _transient(last["err"])
                   else "max_tries" if len(sent) > RESEND_MAX else "window_over" if not in_window
                   else "below_min" if sent and more * p["P"] < p["floor"] else _blocked(ctx))
            if not why:
                held = {k: v for k, v in ctx.st.get("pos", {}).items() if isinstance(v, dict)}
                allow, r = pt_guards.pre_trade_check(p["E"], {**held, **LS.position_view(ctx.st), **position_view(ctx.st)}, SYM, more * p["P"],
                                                     ctx.guards, getattr(ctx, "day_pnl", None))
                why = None if allow else "風控:" + str(r)
            if why:
                p["no_add"] = why
                ctx.emit({"type": "avg_add_stopped", "why": why, "left": more})
                return True
            leg = ("op", tgt, more, sent)
        if leg is not None:
            kind, s, qty, sent = leg
            last = sent[-1] if sent else None
            lost = [o for o in sent if o["st"] == "ABSENT" and not o.get("checked")]
            if lost:
                got = _side_trades(ctx, api, av, s, min(int(o.get("t0") or o["sent_ms"]) for o in lost) - 5000)
                if got is None and kind == "cl":
                    return _hold_legs(ctx, api, av, p, mine, pos, tol, now)
                net = 0.0 if got is None else got[0] if kind == "op" else -got[0]
                for o in lost:
                    take = min(round(net, 8), round(o["qty"] - o["exec"], 8))
                    o["checked"] = True
                    if take > tol:
                        net -= take
                        o["st"] = "FOUND"
                        if len(lost) == 1 and len(got[2]) == 1:
                            o["oid"] = got[2][0]
                        _book_fill(av, o, round(o["exec"] + take, 8), got[1] if kind == "op" and got[1] > 0 else (av.get("px") or p["P"]), now)
                        ctx.emit({"type": "avg_order_found", "kind": kind, "side": s, "qty": take})
                        _push(ctx, api, f"ℹ️ 交易所一度說沒有的那張{'開倉' if kind == 'op' else '減倉'}單,成交紀錄裡找到 {take:g} 張,已記帳,不補送")
                return True
            slow = kind == "cl" and len(sent) > RESEND_MAX
            if pos is None or abs(pos[s][0] - book[s]["qty"]) > tol or _gated(ctx) \
                    or (last and (slow or last["st"] == "SEND_FAIL") and now - last["sent_ms"] < (CUT_SLOW_MS if slow else RETRY_GAP_MS)):
                return _hold_legs(ctx, api, av, p, mine, pos, tol, now, slow)
            if kind == "op" and not p["prepared"]:
                ok, r = LS._prepare_symbol(ctx, api, SYM, cfg["leverage"])
                p["prepared"] = ok
                if not ok:
                    p["no_add"] = r
                    ctx.emit({"type": "avg_add_stopped", "why": r, "left": qty})
                    return True
            _send(ctx, api, av, kind, s, min(qty, pos[s][0]) if kind == "cl" else qty, plan=p["date"])
            return True
        for s in SIDES:
            av["stop"][s] = _plan_stop(ctx, api, av, p, mine, s, now) if book[s]["qty"] > tol else None
        p["stage"] = "stop"
        if p["no_add"] in ("unknown", "rejected", "max_tries", "opposite_open", "window_over") or any(v != "min_notional" for v in p["no_cut"].values()):
            _push(ctx, api, f"⚠️ {p['date']} 的調整沒有完全做完,以實際部位為準繼續(停損照實際部位掛):"
                            + ";".join([BLOCK_WORDS.get(p["no_add"], str(p["no_add"]))] * bool(p["no_add"])
                                       + [f"{s} {BLOCK_WORDS.get(v, v)}" for s, v in p["no_cut"].items()]))
    ok = _ensure_stops(ctx, api, av, pos, tol, now)
    if av["closing"] or av.pop("again", False):
        return True
    if not ok:
        return False
    try:
        _settle(ctx, api, av, cfg, "adjust", now)
    except Exception as e:
        _err(ctx, api, "settle", f"{type(e).__name__}: {e}")
    av.update(plan=None, last_ok=p["date"], last=_plan_view(p, av), wait=None)
    ctx.emit({"type": "avg_done", **av["last"]})
    _push(ctx, api, _plan_text(p, av, cfg))
    api.save_state(ctx)
    return False


def _plan_stop(ctx, api, av, p, mine, s, now):
    got = [o for o in mine if o["side"] == s and o["exec"] > 0 and o["avg"] > 0 and o["kind"] != "sl"]
    ref = sum(o["exec"] * o["avg"] for o in got) / sum(o["exec"] for o in got) if got else p["P"]
    return _stop_spec(ctx, api, av, s, av["book"][s]["qty"], ref, p["E"], p["limit"], p["date"], now)


def _hold_legs(ctx, api, av, p, mine, pos, tol, now, calm=False):
    for s in SIDES:
        if av["book"][s]["qty"] > tol and (not av["stop"][s] or calm and av["stop"][s].get("day") != p["date"]):
            av["stop"][s] = _plan_stop(ctx, api, av, p, mine, s, now)
    _ensure_stops(ctx, api, av, pos, tol, now)
    av["urgent"], av["near"] = av["urgent"] or not calm, True
    return bool(av["closing"] or av.pop("again", False))


def _flatten(ctx, api, av, cfg, pos, tol, now):
    c, book = av["closing"], av["book"]
    if any(not o["final"] and (o["kind"] != "sl" or o.get("fired")) for o in av["orders"].values()):
        av["urgent"] = True
        return False
    live = [s for s in SIDES if book[s]["qty"] > tol]
    if live:
        rej = c.get("rej")
        gap = FLAT_GAP_MS if not rej else REJECT_GAP_MS if rej["code"] == -4164 else RETRY_GAP_MS
        if now - c["ms"] >= 10 * MIN:
            _alert(ctx, api, av, "flatslow", now, f"⚠️ 全部平倉還沒平完(市價單失效或被拒),持續重試中;{_stop_note(av, live)}")
        if now - int(c.get("sent_ms") or 0) < gap or _gated(ctx):
            av["urgent"] = av["urgent"] or gap <= RETRY_GAP_MS
            return False
        return any([_close(ctx, api, av, pos, s, now) for s in live])
    left = _cancel(ctx, api, av, pos, [o for o in av["orders"].values() if o["kind"] == "sl" and not o["final"]], FLAT_GAP_MS)
    if any(book[s]["qty"] > tol for s in SIDES):
        return True
    av["urgent"] = True
    if left or pos is None or any(pos[s][0] > tol for s in SIDES) or not _sweep(ctx, api):
        if now - c.setdefault("wait_ms", now) >= MIN:
            _alert(ctx, api, av, "flat", now, "⚠️ 要收工,但還有單沒撤掉、查不到結果,或交易所上的部位還沒歸零(或讀不到),每輪重試中")
        return False
    try:
        _settle(ctx, api, av, cfg, c["reason"], now)
    except Exception as e:
        _err(ctx, api, "settle", f"{type(e).__name__}: {e}")
    word = REASON_WORDS.get(c["reason"], c["reason"])
    if c["halt"] and not av["halt"]:
        base, code, k = ny_date(now).isoformat(), None, 1
        while code is None or code in av["resumed"] or code == cfg["resume"]:
            code, k = (base if k == 1 else f"{base}-{k}"), k + 1
        av["halt"] = {"code": code, "reason": c["reason"], "ms": int(now), "told": ny_date(now).isoformat()}
        ctx.emit({"type": "avg_halt", "code": code, "reason": c["reason"]})
        _push(ctx, api, f"🛑 停機:{word}。已確認空手、沒有掛單;停機期間不進場。\n"
                        f"要恢復:把 guards.json 的 soxl_avg_resume 設成 \"{code}\" 後重啟")
    else:
        ctx.emit({"type": "avg_flat", "reason": c["reason"]})
        _push(ctx, api, f"⏹️ 已全部平倉、沒有掛單:{word}")
    av.update(closing=None, plan=None, stop={s: None for s in SIDES}, ext={s: 0.0 for s in SIDES}, ext_ms={}, breach={}, susp={}, urgent=False)
    api.save_state(ctx)
    return False


def _stop_note(av, sides):
    have = all(any(o["kind"] == "sl" and o["side"] == s and not o["final"] and o["acc"] and not o.get("fired") for o in av["orders"].values()) for s in sides)
    return "停損單還掛著" if have else "注意:這個部位現在沒有停損單"


def _close(ctx, api, av, pos, s, now):
    c = av["closing"]
    dead = [k for k, o in av["orders"].items() if o["kind"] == "cl" and o["final"] and not o["exec"] and o.get("flat")]
    for k in dead[:-3]:
        del av["orders"][k]
    qty = av["book"][s]["qty"]
    o = _send(ctx, api, av, "cl", s, (min(qty, pos[s][0]) or qty) if pos is not None else qty, flat=True)
    c["sent_ms"] = int(now)
    if o["final"]:
        code, day = B1._err_code(o["err"]), ny_date(now).isoformat()
        c["rej"] = {"code": code, "transient": _transient(o["err"])}
        tol = (av.get("step") or 0.01) / 2
        if code == -2022 and pos is not None and pos[s][0] <= tol and qty > tol:
            _gone(av, s, qty, 0.0, now)
            c.pop("rej", None)
            _start_close(av, "external", now, True)
            ctx.emit({"type": "avg_book_writeoff", "side": s, "qty": qty})
            _push(ctx, api, f"⚠️ {s} 帳上還有 {qty:g} 張,但交易所拒絕平倉(沒有可平的部位),部位讀數也是 0 → 視為交易所端已經平掉,帳上歸零;收工後停機")
            return True
        if c.get("rej_told") != [day, code]:
            c["rej_told"] = [day, code]
            _push(ctx, api, f"⚠️ 平倉單被拒,{'10 分鐘' if code == -4164 else '20 秒'}後再試({_stop_note(av, [s])}):{o['err'][:80]}")
    else:
        c.pop("rej", None)
    return o["acc"]


def _settle(ctx, api, av, cfg, reason, now):
    r = av["real"]
    if r["exit_qty"] <= 0:
        return
    pnl = r["gross"] - FEE_EST * r["turn"]
    ok, key = api.bot_day_add(ctx, pnl)
    rec = {"date": ny_date(now).isoformat(), "reason": reason, "qty": r["exit_qty"], "notional": r["exit_notional"], "gross": r["gross"],
           "pnl_usdt": pnl, "from_ms": r["from_ms"], "exit_ms": int(now), "final": False, "bot_day_est": pnl if ok else None, "bot_day_key": key,
           "ext": r["ext"], "fills": [[int(k), q] for k, q in r["fills"].items()]}
    keep = av["closed"] if len(av["closed"]) < KEEP_CLOSED else [c for c in av["closed"] if not c.get("final")]
    av.update(closed=keep + [rec], real=_new_real(int(now)))
    api.stats_event(ctx, "pending")
    ctx.emit({"type": "avg_closed", **{k: rec[k] for k in ("date", "reason", "qty", "gross", "pnl_usdt", "ext")}})
    if reason != "adjust":
        _push(ctx, api, f"{'📗' if pnl >= 0 else '📕'} {rec['date']} {REASON_WORDS.get(reason, reason)}:已實現損益約 {LS._usdt(pnl, cfg['mask'])};對帳後更新")


def _true_pnl(ctx, api, av, rec):
    start = max(av["t_floor"], rec["from_ms"] - 2 * MIN)
    rows, a = [], start
    while a <= rec["exit_ms"] + 15 * MIN:
        b = min(rec["exit_ms"] + 15 * MIN, a + TRADES_CHUNK_MS)
        rows += ctx.bx._req("GET", "/fapi/v1/userTrades", {"symbol": SYM, "startTime": a, "endTime": b, "limit": 1000})
        a = b + 1
    mine = {int(i): q for i, q in rec["fills"]}
    later = {int(i) for c in av["closed"] if c is not rec and not c.get("final") for i, _ in c["fills"]} | {int(i) for i in av["real"]["fills"]}
    seen, use, got, n = set(av["tids"]), [], {}, {}
    for r in sorted(rows, key=lambda r: (int(r["time"]), int(r.get("id") or 0))):
        oid = int(r["orderId"])
        n[oid] = n.get(oid, 0) + 1
        tid = str(r.get("id") or f"{oid}:{r['time']}:{n[oid]}")
        if tid in seen or not (oid in mine or oid not in later and int(r["time"]) <= rec["exit_ms"]):
            continue
        got[oid] = got.get(oid, 0.0) + float(r["qty"])
        use.append((tid, r))
    if any(got.get(i, 0.0) < q - 1e-6 for i, q in mine.items()):
        return None
    tl = {s: list(av["tl"][s]) for s in SIDES}
    fund_rows = [f for f in LS._funding_rows(api, SYM, av["fcut"] + 1, rec["exit_ms"]) if av["fcut"] < f["t"] <= rec["exit_ms"]]
    gross = fee = fund = 0.0
    last_px = tl["LONG"][1] or tl["SHORT"][1]

    def pay(until):
        nonlocal fund
        while fund_rows and fund_rows[0]["t"] < until:
            f = fund_rows.pop(0)
            fund -= (tl["LONG"][0] - tl["SHORT"][0]) * (f["mark"] or last_px) * f["rate"]
    for tid, r in use:
        s, q, px = r["positionSide"], float(r["qty"]), float(r["price"])
        if s not in SIDES:
            return None
        pay(int(r["time"]))
        last_px = px
        asset, c = str(r.get("commissionAsset") or "USDT").upper(), float(r.get("commission") or 0)
        fee += c if asset == "USDT" or not c else c * float((api.mark_prices(ctx) or {})[asset + "USDT"])
        if (r["side"] == "BUY") == (s == "LONG"):
            tl[s] = [tl[s][0] + q, (tl[s][0] * tl[s][1] + q * px) / (tl[s][0] + q)]
        elif q > tl[s][0] + 1e-6:
            return None
        else:
            gross += SIGN[s] * (px - tl[s][1]) * q
            tl[s][0] = max(0.0, tl[s][0] - q)
    pay(rec["exit_ms"] + 1)
    return gross, fee, fund, tl, [t for t, _ in use]


def _finalize(ctx, api, av, cfg, now):
    rec = next((c for c in av["closed"] if not c.get("final")), None)
    if rec is None:
        return False
    age = now - int(rec["exit_ms"])
    if rec["exit_ms"] <= av["t_floor"]:
        rec.update(final=True, src="estimate")
    elif age < FINALIZE_AFTER_MS or now - int(rec.get("try_ms") or 0) < (FINALIZE_EVERY_MS if age < 30 * MIN else ALERT_EVERY_MS):
        return False
    else:
        rec["try_ms"] = now
        got = None
        try:
            got = _true_pnl(ctx, api, av, rec)
        except Exception as e:
            _err(ctx, api, "true_pnl", f"{type(e).__name__}: {e}")
        if got:
            rec.update(gross=got[0], fee_usdt=got[1], fund_usdt=got[2], pnl_usdt=got[0] - got[1] + got[2], final=True, src="trades")
            av.update(tl=got[3], tids=(av["tids"] + got[4])[-KEEP_TIDS:], fcut=int(rec["exit_ms"]))
        elif age >= FINALIZE_GIVEUP_MS:
            rec.update(final=True, src="estimate")
            av.update(tl={s: [av["book"][s]["qty"], av["book"][s]["cost"]] for s in SIDES}, t_floor=int(now), fcut=int(now))
            _push(ctx, api, f"⚠️ {rec['date']} 的結算 24 小時後仍對不到完整的交易所成交紀錄,損益用估計值記帳,請自行核對")
        else:
            return False
    pnl = float(rec["pnl_usdt"])
    av["n_closed"] += 1
    av["wins"] += pnl > 0
    av["cum_pnl"] += pnl
    av["gross_win" if pnl > 0 else "gross_loss"] += abs(pnl)
    api.stats_event(ctx, "unknown" if rec["src"] == "estimate" else "final_from_pending", pnl, float(rec.get("fund_usdt") or 0))
    if rec.get("bot_day_est") is not None:
        api.bot_day_add(ctx, pnl - float(rec["bot_day_est"]), day_key=rec.get("bot_day_key"))
    pf = f"{av['gross_win'] / av['gross_loss']:.2f}" if av["gross_loss"] > 0 else "—"
    ctx.emit({"type": "avg_final", "date": rec["date"], "reason": rec["reason"], "src": rec["src"], "pnl_usdt": round(pnl, 6),
              "fee_usdt": rec.get("fee_usdt"), "fund_usdt": rec.get("fund_usdt"), "n": av["n_closed"]})
    _push(ctx, api, f"🧾 {rec['date']} 對帳完成({REASON_WORDS.get(rec['reason'], rec['reason'])}):損益 {LS._usdt(pnl, cfg['mask'])};"
                    f"累計 {av['n_closed']} 筆 {LS._usdt(av['cum_pnl'], cfg['mask'])},獲利因子 {pf}")
    api.save_state(ctx)
    return False
