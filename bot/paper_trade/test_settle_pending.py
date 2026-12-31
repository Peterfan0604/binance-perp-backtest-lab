# -*- coding: utf-8 -*-
import json
import os
import sys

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


NOW = trg.FIXED_MS
HOLD_MS = 6 * 60 * 1000
SKEW = -800
QTY = 40.0
T0 = NOW - HOLD_MS


def fill(ps, side, qty, t, rp=0.0, cm=0.0, leg=None):
    return {"positionSide": ps, "side": side, "qty": str(qty), "realizedPnl": str(rp),
            "commission": str(cm), "commissionAsset": "USDT", "time": int(t), "_leg": leg}


FILLS = [fill("LONG", "BUY", QTY, T0 + SKEW + 200, 0.0, 0.5, "open"),
         fill("LONG", "SELL", QTY, NOW + SKEW - 100, 12.0, 0.5, "close")]
FOREIGN = [fill("LONG", "BUY", 60, T0 + SKEW + 250, 0.0, 0.7, "open"),
           fill("LONG", "SELL", 60, NOW + SKEW - 150, -99.0, 0.7, "close")]
TRUE_PNL = 11.0
EST_PNL = -5.6


class PendBx(trg.FakeBx):

    def __init__(self, fills=None, skew=SKEW, hide_close_until=0, boom=False, **kw):
        super().__init__(**kw)
        self.fills = list(fills or [])
        self.skew = skew
        self.hide_close_until = hide_close_until
        self.boom = boom
        self.ut = 0
        self.windows = []

    def server_time(self):
        self._log("server_time")
        return int(lt.time.time() * 1000) + self.skew

    def user_trades(self, symbol, start_ms, end_ms):
        self._log("user_trades", symbol)
        self.ut += 1
        self.windows.append((int(start_ms), int(end_ms)))
        if self.boom:
            raise RuntimeError("HTTP 500 -> userTrades unavailable")
        return [f for f in self.fills
                if not (f.get("_leg") == "close" and self.ut <= self.hide_close_until)
                and int(start_ms) <= int(f["time"]) <= int(end_ms)]


BASE = dict(trg.RISK_OFF, settle_own_pnl_guard=True, clock_check=True, settle_clock_align=True,
            settle_window_grace_ms=3000.0, settle_requery_attempts=1,
            settle_requery_backoff_s=0.0, bot_daily_loss_limit_usdt=100.0)
QON = dict(BASE, settle_pending_queue=True)
QOFF = dict(BASE, settle_pending_queue=False)


def seed(day_key=None, pending=None, pos=True):
    st = {"start_equity": 1000.0, "equity": 1000.0, "stats": {},
          "pos": {"A": dict(trg.held_pos(qty=QTY), entry_ts_ms=T0)} if pos else {},
          "bot_day": {"key": day_key or G.day_key(), "realized": 0.0, "unreal_open": 0.0}}
    if pending is not None:
        st["settle_pending"] = pending
    return st


def run(guards, fills=FILLS, hide=0, ticks=1, day_key=None, pending=None, pos=True, boom=False):
    bx = PendBx(fills=fills, hide_close_until=hide, boom=boom, pos_amt={},
                marks={"MUUSDT": 100.0}, balance=10000.0)
    out = trg.drive(mode="real", guards=guards, seed_state=seed(day_key, pending, pos),
                    bx=bx, ticks=ticks)
    return out, bx


def ev(out, t):
    return [e for e in out["events"] if e.get("type") == t]


def stats(out):
    return (out["state"].get("stats") or {}).get("A") or {}


def queue(out):
    return out["state"].get("settle_pending") or []


o1, bx1 = run(QON, hide=9)
s1 = stats(o1)
chk("P1a ★realized 不動(不採用價格估計值)", s1.get("realized"), 0.0)
chk("P1b ★closed 不動(不知道賺賠就不進勝率分母)", s1.get("closed"), 0)
chk("P1c ★wins/losses 都不動", (s1.get("wins"), s1.get("losses")), (0, 0))
chk("P1d ★斷路器的當日已實現不動", (o1["state"]["bot_day"]["realized"]), 0.0)
chk("P1e 進了待對帳佇列", len(queue(o1)), 1)
chk("P1f pending 計數 = 1(→ heartbeat/!status 自動看得到)", s1.get("pending"), 1)
chk("P1g emit settle_pending_queued", len(ev(o1, "settle_pending_queued")), 1)
_c1 = ev(o1, "close")[0]
chk("P1h ★close 事件標 booked=false + 帶 tid(下游據此跳過)",
    (_c1.get("booked"), bool(_c1.get("tid"))), (False, True))
chk("P1i 平倉事件照常發(倉是真的沒了,下游必須知道)", _c1.get("pnl_est"), EST_PNL)

o1n, _ = run(QOFF, hide=9)
s1n = stats(o1n)
chk("P1-NEG ★旗標 OFF → 估計值 -5.6 照舊入帳(證明 P1 由旗標造成,非恆真)",
    (s1n.get("realized"), s1n.get("closed"), s1n.get("losses")), (EST_PNL, 1, 1))
chk("P1-NEG2 旗標 OFF → 無佇列(state 位元同舊版)", "settle_pending" in o1n["state"], False)


o2, bx2 = run(QON, hide=1, ticks=2)
b = ev(o2, "settle_backfill")
s2 = stats(o2)
chk("P2a ★第 2 輪重查對到帳 → emit settle_backfill", len(b), 1)
chk("P2b ★回填的是**真值** 11.0,不是估計值 -5.6",
    (b[0]["pnl"], b[0]["est_pnl"]) if b else None, (TRUE_PNL, EST_PNL))
chk("P2c ★計分板記真值", s2.get("realized"), TRUE_PNL)
chk("P2d 佇列清空", len(queue(o2)), 0)
chk("P2e pending 計數歸零", s2.get("pending"), 0)
chk("P2f 這時才進勝率分母", s2.get("closed"), 1)

chk("P3 ★★勝負依**真值**重判:估計 -5.6(輸)但真值 +11.0(贏)→ 記成 WIN",
    (s2.get("wins"), s2.get("losses")), (1, 0))
chk("P3b ★★(舊碼會把這筆贏單記成 -5.6 的虧損 —— ARMUSDT 就是這樣被記錯的)",
    stats(o1n).get("losses"), 1)

chk("P4 ★同日回填 → 斷路器的當日已實現跟著回沖", o2["state"]["bot_day"]["realized"], TRUE_PNL)
chk("P4b day_applied=true", b[0].get("day_applied") if b else None, True)


_yday = {"tid": "A|9", "sid": "A", "symbol": "MUUSDT", "ps": "LONG", "dir": 1, "qty": QTY,
         "entry": 100.0, "notional": 4000.0, "entry_ts_ms": T0, "entry_bar": trg.LAST_BAR,
         "window_start": T0 - 3000, "fund_usdt": 0.0, "est_pnl": EST_PNL, "reason": "bracket",
         "close_srv_ms": NOW, "day_key": "2026-07-08", "attempts": 0}
o5, _ = run(QON, pending=[dict(_yday)], pos=False)
b5 = ev(o5, "settle_backfill")
late = ev(o5, "settle_backfill_late")
chk("P5a ★跨日 → emit settle_backfill_late(誠實記錄:這筆對那天的斷路器永久缺席)", len(late), 1)
chk("P5b ★day_applied=false(不拿昨天的損益去吃今天的斷路器額度)",
    b5[0].get("day_applied") if b5 else None, False)
chk("P5c ★斷路器的當日已實現**未被污染**", o5["state"]["bot_day"]["realized"], 0.0)
chk("P5d ★但計分板仍補上真值(那是累積帳,沒有日切問題)", stats(o5).get("realized"), TRUE_PNL)
chk("P5e ★勝負一樣依真值判(贏)", (stats(o5).get("wins"), stats(o5).get("losses")), (1, 0))


o6, bx6 = run(QON, fills=FILLS + FOREIGN, ticks=2)
u6 = ev(o6, "settle_unattributable")
s6 = stats(o6)
chk("P6a ★★他人成交 → emit settle_unattributable", len(u6), 1)
chk("P6b ★★記為 unknown(不是勝也不是負)", s6.get("unknown"), 1)
chk("P6c ★★污染值**未入帳**(realized 仍為 0)", s6.get("realized"), 0.0)
chk("P6d ★★連價格估計值也沒被採用", s6.get("closed"), 0)
chk("P6e ★★斷路器未被污染", o6["state"]["bot_day"]["realized"], 0.0)
chk("P6f ★★終局:移出佇列,不再重試", len(queue(o6)), 0)
chk("P6g ★★零 settle_backfill(絕不把別人的損益回填成 bot 的)", len(ev(o6, "settle_backfill")), 0)


_stuck = {"tid": "A|1", "sid": "A", "symbol": "MUUSDT", "ps": "LONG", "dir": 1, "qty": QTY,
          "entry": 100.0, "notional": 4000.0, "entry_ts_ms": T0, "entry_bar": trg.LAST_BAR,
          "fund_usdt": 0.0, "est_pnl": EST_PNL, "reason": "bracket",
          "close_srv_ms": NOW, "day_key": G.day_key(), "attempts": 20}
o7, bx7 = run(QON, pending=[dict(_stuck)], pos=False)
a7 = ev(o7, "settle_abandoned")
s7 = stats(o7)
chk("P7a ★次數超限 → emit settle_abandoned", (len(a7), a7[0]["why"] if a7 else None), (1, "max_attempts"))
chk("P7b ★★記為 unknown,**est_pnl 未被入帳**", (s7.get("unknown"), s7.get("realized")), (1, 0.0))
chk("P7c ★放棄不觸發任何重查(次數已滿就不打 API)", bx7.ut, 0)
chk("P7d 移出佇列", len(queue(o7)), 0)

_old = dict(_stuck, attempts=0, close_srv_ms=NOW - 25 * 3600 * 1000)
o7b, _ = run(QON, pending=[_old], pos=False)
a7b = ev(o7b, "settle_abandoned")
chk("P7e ★齡超限(25h > 24h)→ 放棄", (len(a7b), a7b[0]["why"] if a7b else None), (1, "max_age"))
chk("P7f ★同樣不採用估計值", stats(o7b).get("realized"), 0.0)


CFG = {"settle_pending_max_attempts": 20, "settle_pending_max_age_h": 24.0}
_fresh = {"attempts": 0, "close_srv_ms": NOW}
chk("P8a 新鮮 + 次數未滿 → retry", G.pending_action(_fresh, NOW, CFG)[0], "retry")
chk("P8b 次數剛好滿 → abandon", G.pending_action(dict(_fresh, attempts=20), NOW, CFG),
    ("abandon", "max_attempts"))
chk("P8c 次數差一 → 仍 retry", G.pending_action(dict(_fresh, attempts=19), NOW, CFG)[0], "retry")
chk("P8d 齡剛好超 24h → abandon",
    G.pending_action({"attempts": 0, "close_srv_ms": NOW - 24 * 3600 * 1000 - 1}, NOW, CFG),
    ("abandon", "max_age"))
chk("P8e 齡 23.9h → 仍 retry",
    G.pending_action({"attempts": 0, "close_srv_ms": NOW - 23 * 3600 * 1000}, NOW, CFG)[0], "retry")
chk("P8f 壞資料 → abandon(不當作可重試而無限打 API)", G.pending_action(None, NOW, CFG)[0], "abandon")

chk("P8g ★excess(他人成交)→ 終局,重查一百次也不會變",
    G.pending_terminal("qty_mismatch", {"kind": "excess"}), False)
chk("P8h ★reserved_side → 終局", G.pending_terminal("reserved_side", {}), False)
chk("P8i ★bad_pos_qty → 終局", G.pending_terminal("bad_pos_qty", {}), False)
chk("P8j shortfall(少了自己的成交)→ 可重試", G.pending_terminal("qty_mismatch", {"kind": "shortfall"}), True)
chk("P8k no_rows(讀取失敗)→ 可重試", G.pending_terminal("no_rows", {}), True)
chk("P8l unreconciled(還沒入帳)→ 可重試", G.pending_terminal("unreconciled", {}), True)


o9, _ = run(QON, pending=[dict(_stuck, attempts=0)], pos=False, boom=True, ticks=2)
chk("P9a ★user_trades 拋例外 → 被吞掉 + emit(bot 沒掛)", len(ev(o9, "reconcile_pending_err")) >= 1, True)
chk("P9b ★主迴圈活著:heartbeat 照常寫出", bool(o9["heartbeat"]), True)
chk("P9c ★項目留在佇列等下次(不因一次 API 失敗就丟掉這筆帳)", len(queue(o9)), 1)
chk("P9d ★沒有因為對不到就退回去採用估計值", stats(o9).get("realized", 0.0), 0.0)


_booked_leftover = dict(_stuck, attempts=1, _booked=True)
o11, bx11 = run(QON, pending=[_booked_leftover], pos=False)
s11 = stats(o11)
chk("P11a ★★已入帳的殘留項目 → 只移除,不重複入帳(realized 不變)", s11.get("realized", 0.0), 0.0)
chk("P11b ★★斷路器沒有被重複灌一次", o11["state"]["bot_day"]["realized"], 0.0)
chk("P11c ★★留痕(settle_pending_dedup),不是靜默吞掉", len(ev(o11, "settle_pending_dedup")), 1)
chk("P11d ★★移出佇列", len(queue(o11)), 0)
chk("P11e ★★不重查(已入帳的東西不該再打 API)", bx11.ut, 0)

_ok_item = dict(_stuck, tid="A|ok", attempts=0, window_start=T0 - 3000)
o11b, bx11b = run(QON, pending=[dict(_ok_item)], pos=False, boom=True)
chk("P11f ★單筆 API 失敗 → 留在佇列(不丟帳)+ 留痕",
    (len(queue(o11b)), len(ev(o11b, "reconcile_pending_err"))), (1, 1))
chk("P11g ★且沒有入任何帳", stats(o11b).get("realized", 0.0), 0.0)


REENTRY_MS = NOW + SKEW + 1200
RE_FILLS = FILLS + [fill("LONG", "BUY", QTY, REENTRY_MS, 0.0, 0.5, "reentry")]


class ReentryBx(PendBx):

    def place_market(self, symbol, side, qty, position_side=None, client_id=None):
        r = super().place_market(symbol, side, qty, position_side, client_id)
        return dict(r, updateTime=REENTRY_MS)


def run_reentry(guards):
    bx = ReentryBx(fills=RE_FILLS, hide_close_until=1, pos_amt={},
                   marks={"MUUSDT": 100.0}, balance=10000.0)
    return trg.drive(mode="real", guards=guards, seed_state=seed(), bx=bx,
                     signals=trg.LONG_SIG, ticks=2), bx


o12, bx12 = run_reentry(QON)
s12 = stats(o12)
chk("P12a ★★★bot 真的再進場了(這一輪才有意義)", len(ev(o12, "open")) >= 1, True)
chk("P12b ★★★夾鉗觸發:舊項目的窗尾被夾到新倉進場之前",
    len(ev(o12, "settle_pending_clamped")), 1)
chk("P12c ★★★bot 自己的再進場**不得**被判成 excess → 零 settle_unattributable",
    len(ev(o12, "settle_unattributable")), 0)
chk("P12d ★★★舊那筆仍然對到帳,回填真值 11.0", s12.get("realized"), TRUE_PNL)
chk("P12e ★★★勝負正確(贏)", (s12.get("wins"), s12.get("losses")), (1, 0))
chk("P12f ★★★沒有被誣告成未知", s12.get("unknown", 0), 0)

_orig_clamp = lt._clamp_pending_end
try:
    lt._clamp_pending_end = lambda *a, **k: None
    o12n, _ = run_reentry(QON)
finally:
    lt._clamp_pending_end = _orig_clamp
chk("P12-NEG ★★★拆掉夾鉗 → bot 自己的新倉被誤判成他人成交(誣告第三方)",
    len(ev(o12n, "settle_unattributable")), 1)
chk("P12-NEG2 ★★★且那筆本來救得回來的真值(+11.0)就這樣被永久毀掉",
    (stats(o12n).get("realized", 0.0), stats(o12n).get("unknown", 0)), (0.0, 1))


_fresh_item = dict(_stuck, tid="A|net", attempts=0, window_start=T0 - 3000,
                   window_end=NOW + SKEW + 3000)
o13, _ = run(QON, pending=[dict(_fresh_item)], pos=False, boom=True, ticks=2)
q13 = queue(o13)
chk("P13a ★API 打不通 → 項目留在佇列(不丟帳)", len(q13), 1)
chk("P13b ★★重試額度**沒有被燒掉**(attempts 仍為 0)", q13[0].get("attempts", -1), 0)
chk("P13c ★零 settle_abandoned(沒有因為網路斷就註銷一筆查得到的交易)",
    len(ev(o13, "settle_abandoned")), 0)


o14, _ = run(QON, hide=9, ticks=2)
chk("P14a ★同一筆交易在佇列中只有一個項目", len(queue(o14)), 1)
chk("P14b ★tid 用進場時刻 → 對同一筆交易是確定性的",
    queue(o14)[0]["tid"] if queue(o14) else None, f"A|{T0}")


try:
    json.dumps(o2["state"])
    _ser = True
except Exception:
    _ser = False
chk("P10 ★state 可 JSON 序列化(否則會在 lane 下完單之後炸掉主迴圈)", _ser, True)


npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"\n         got={got!r}\n         exp={exp!r}"))
print(f"settle_pending selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
