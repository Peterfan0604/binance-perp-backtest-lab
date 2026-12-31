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

import live_trader as lt
import pt_guards as G
import test_run_golden as trg

CASES = []


def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))


class ClockBx(trg.FakeBx):

    def __init__(self, fills=None, clock_skew_ms=0, late_close_n=0, **kw):
        super().__init__(**kw)
        self.fills = list(fills or [])
        self.clock_skew_ms = clock_skew_ms
        self.late_close_n = late_close_n
        self.ut_calls = 0
        self.windows = []

    def server_time(self):
        self._log("server_time")
        return int(lt.time.time() * 1000) + self.clock_skew_ms

    def user_trades(self, symbol, start_ms, end_ms):
        self._log("user_trades", symbol)
        self.ut_calls += 1
        self.windows.append((int(start_ms), int(end_ms)))
        out = []
        for f in self.fills:
            if f.get("_leg") == "close" and self.ut_calls <= self.late_close_n:
                continue
            if int(start_ms) <= int(f["time"]) <= int(end_ms):
                out.append(f)
        return out


def fill(ps, side, qty, t, rp=0.0, cm=0.0, leg=None):
    return {"positionSide": ps, "side": side, "qty": str(qty), "realizedPnl": str(rp),
            "commission": str(cm), "commissionAsset": "USDT", "time": int(t), "_leg": leg}


NOW = trg.FIXED_MS
HOLD_MS = 6 * 60 * 1000
FILL_LAT = 200
CLOSE_LAG = 100
QTY = 40.0


def scen(skew_ms, qty=QTY, foreign=False):
    t_open_local = NOW - HOLD_MS
    t_open_srv = t_open_local + skew_ms + FILL_LAT
    t_close_srv = NOW + skew_ms - CLOSE_LAG
    fills = [fill("LONG", "BUY", qty, t_open_srv, 0.0, 0.5, leg="open"),
             fill("LONG", "SELL", qty, t_close_srv, 12.0, 0.5, leg="close")]
    if foreign:
        fills += [fill("LONG", "BUY", 60, t_open_srv + 50, 0.0, 0.7, leg="open"),
                  fill("LONG", "SELL", 60, t_close_srv - 50, -99.0, 0.7, leg="close")]
    return t_open_local, fills


def seed(entry_ts_ms, lastexit=None):
    st = {"start_equity": 1000.0, "equity": 1000.0, "stats": {},
          "pos": {"A": dict(trg.held_pos(qty=QTY), entry_ts_ms=entry_ts_ms)}}
    if lastexit:
        st["lastexit"] = dict(lastexit)
    return st


def ev(out, t):
    return [e for e in out["events"] if e.get("type") == t]


def close_of(out):
    c = ev(out, "close")
    if not c:
        return (None, None)
    return (c[0].get("pnl", c[0].get("pnl_est")), c[0].get("pnl_actual"))


FIXED = dict(trg.RISK_OFF, settle_own_pnl_guard=True, clock_check=True,
             settle_clock_align=True, settle_window_grace_ms=3000.0,
             settle_requery_attempts=3, settle_requery_backoff_s=0.0)
OLD = dict(trg.RISK_OFF, settle_own_pnl_guard=True, clock_check=False,
           settle_clock_align=False)


def run(guards, skew_ms, late_close_n=0, foreign=False, lastexit=None):
    t0, fills = scen(skew_ms, foreign=foreign)
    bx = ClockBx(fills=fills, clock_skew_ms=skew_ms, late_close_n=late_close_n, pos_amt={})
    out = trg.drive(mode="real", guards=guards, seed_state=seed(t0, lastexit), bx=bx)
    return out, bx, t0


old1, bx_old1, t0_1 = run(OLD, skew_ms=-800)
u_old1 = ev(old1, "settle_untrusted")
chk("D1a ★舊碼 + 本機偏快 → 誤報 settle_untrusted(重現事故)", len(u_old1), 1)
chk("D1b ★且症狀正是「窗內少了自己的進場成交」(open=0,不是多了別人的)",
    (u_old1[0]["window_open_qty"], u_old1[0]["window_close_qty"], u_old1[0]["pos_qty"]),
    (0.0, QTY, QTY) if u_old1 else None)
chk("D1c ★kind=shortfall(不足)——不是 excess,窗內沒有任何別人的成交",
    u_old1[0].get("kind") if u_old1 else None, "shortfall")
chk("D1d ★舊碼因此把損益記成價格估計(pnl_actual=False)", close_of(old1)[1], False)

fix1, bx_fix1, t0_1f = run(FIXED, skew_ms=-800)
chk("D2a ★修好後 → 零 settle_untrusted", len(ev(fix1, "settle_untrusted")), 0)
chk("D2b ★修好後 → 採用交易所已實現損益 12.0 - 1.0 = 11.0(pnl_actual=True)",
    close_of(fix1), (11.0, True))
chk("D2c ★窗起點被往前放寬到涵蓋進場成交",
    bx_fix1.windows[0][0] <= min(int(f["time"]) for f in bx_fix1.fills), True)
chk("D2d 修好後不需要重查(一次就對到)", bx_fix1.ut_calls, 1)


old2, bx_old2, _ = run(OLD, skew_ms=+500)
u_old2 = ev(old2, "settle_untrusted")
chk("D3a ★舊碼 + 本機偏慢 → 誤報(open 找到、close 被 endTime 切掉)",
    (len(u_old2), u_old2[0]["window_open_qty"], u_old2[0]["window_close_qty"]) if u_old2 else None,
    (1, QTY, 0.0))
chk("D3b ★舊碼只查一次,沒有任何重試", bx_old2.ut_calls, 1)
chk("D3c ★修好後 → 窗尾放寬,一次就對到帳", run(FIXED, skew_ms=+500)[0] and
    (len(ev(run(FIXED, skew_ms=+500)[0], "settle_untrusted")), close_of(run(FIXED, skew_ms=+500)[0])),
    (0, (11.0, True)))

fix2, bx_fix2, _ = run(FIXED, skew_ms=+500, late_close_n=2)
chk("D4a ★修好後 → 有界重查直到對到帳", bx_fix2.ut_calls, 3)
chk("D4b ★重查有留紀錄(settle_requery)", len(ev(fix2, "settle_requery")), 2)
chk("D4c ★最終採用交易所已實現損益(pnl_actual=True)", close_of(fix2), (11.0, True))
chk("D4d ★零 settle_untrusted(不再誣告)", len(ev(fix2, "settle_untrusted")), 0)

fix2b, bx_fix2b, _ = run(FIXED, skew_ms=+500, late_close_n=99)
u2b = ev(fix2b, "settle_untrusted")
chk("D4e 重查用盡仍未入帳 → 退回估計 + kind=shortfall(不是 excess)",
    (len(u2b), u2b[0].get("kind"), u2b[0].get("attempts")) if u2b else None, (1, "shortfall", 3))
chk("D4f 且標記 pnl_actual=False(待對帳)", close_of(fix2b)[1], False)


dirty, bx_dirty, _ = run(FIXED, skew_ms=-800, foreign=True)
ud = ev(dirty, "settle_untrusted")
chk("D5a ★★他人成交混入 → 仍拒絕採用(守門沒被 grace 放行)", len(ud), 1)
chk("D5b ★★kind=excess(窗內**多了**別人的成交,與 shortfall 相反)",
    ud[0].get("kind") if ud else None, "excess")
chk("D5c ★★窗內開倉量 100 = bot 40 + 他人 60,與 pos_qty 40 對不上",
    (ud[0]["window_open_qty"], ud[0]["pos_qty"]) if ud else None, (100.0, QTY))
chk("D5d ★★excess **不重查** → 告警不慢一毫秒", bx_dirty.ut_calls, 1)
chk("D5e ★★污染值未被採用(pnl_actual=False,退回價格估計)", close_of(dirty)[1], False)
_poison = (12.0 - 99.0) - (0.5 + 0.5 + 0.7 + 0.7)
chk("D5f ★★state 裡沒有污染值 -89.4", dirty["state"]["stats"]["A"]["realized"] == _poison, False)


res, bx_res, _ = run(dict(FIXED, reserved_symbols=["MUUSDT"]), skew_ms=-800)
ur = ev(res, "settle_untrusted")
chk("D6a 保留清單 → 仍不信任(理由不變)",
    (len(ur), ur[0]["reason"]) if ur else None, (1, "reserved_side"))
chk("D6b 保留清單 → 不重查(終局判定)", bx_res.ut_calls, 1)


t0_5, fills_5 = scen(-800)
FLOOR = int(t0_5) - 1500
PREV = int(t0_5) - 2000
fills_5 = fills_5 + [fill("LONG", "SELL", QTY, PREV, 7.0, 0.5, leg="prev")]
bx5 = ClockBx(fills=fills_5, clock_skew_ms=-800, pos_amt={})
out5 = trg.drive(mode="real", guards=FIXED,
                 seed_state=seed(t0_5, lastexit={"MUUSDT|LONG": FLOOR}), bx=bx5)
chk("D7a 地板生效:窗起點 = lastexit + 1(不是 t0-grace)", bx5.windows[0][0], FLOOR + 1)
chk("D7b 地板擋住上一輪的平倉腿 → 不誤判 excess", len(ev(out5, "settle_untrusted")), 0)
chk("D7c 且本輪兩腿仍都在窗內 → 採用交易所值", close_of(out5), (11.0, True))

bx5b = ClockBx(fills=fills_5, clock_skew_ms=-800, pos_amt={})
out5b = trg.drive(mode="real", guards=FIXED, seed_state=seed(t0_5), bx=bx5b)
u5b = ev(out5b, "settle_untrusted")
chk("D7d ★負控:沒有地板 → 上一輪成交被框進來 → excess(證明 D7b 是地板造成的)",
    (len(u5b), u5b[0].get("kind"), u5b[0]["window_close_qty"]) if u5b else None,
    (1, "excess", QTY * 2))

t0_6, fills_6 = scen(-800)
bx6 = ClockBx(fills=fills_6, clock_skew_ms=-800, pos_amt={})
out6 = trg.drive(mode="real", guards=FIXED,
                 seed_state=seed(t0_6, lastexit={"MUUSDT|LONG": int(t0_6) + 5000}), bx=bx6)
chk("D8a ★夾鉗:floor+1 晚於 t0 時,窗起點仍 = t0(絕不比舊窗窄)", bx6.windows[0][0], int(t0_6))
chk("D8b ★(沒有夾鉗的話窗起點會是 t0+5001 → 重演本次的 bug)",
    bx6.windows[0][0] <= int(t0_6), True)


esc, bx_esc, t0_e = run(dict(FIXED, clock_check=False, settle_clock_align=False), skew_ms=-800)
chk("D9a 逃生門:窗起點 = entry_ts_ms 原值(未放寬)", bx_esc.windows[0][0], int(t0_e))
chk("D9b 逃生門:只查一次(無重查)", bx_esc.ut_calls, 1)
chk("D9c 逃生門:行為回到舊碼(誤報照舊發生)", len(ev(esc, "settle_untrusted")), 1)


def row(ps, side, qty):
    return {"positionSide": ps, "side": side, "qty": str(qty),
            "realizedPnl": "0", "commission": "0", "commissionAsset": "USDT"}


_, _, d_short = G.settle_attribution([row("LONG", "BUY", 40)], 40.0, "LONG", "BUY", "SELL")
chk("E1 少了平倉腿 → kind=shortfall", d_short.get("kind"), "shortfall")
_, _, d_short2 = G.settle_attribution([row("LONG", "SELL", 40)], 40.0, "LONG", "BUY", "SELL")
chk("E2 少了進場腿 → kind=shortfall", d_short2.get("kind"), "shortfall")
_, _, d_exc = G.settle_attribution(
    [row("LONG", "BUY", 100), row("LONG", "SELL", 100)], 40.0, "LONG", "BUY", "SELL")
chk("E3 兩腿都超量(他人成交)→ kind=excess", d_exc.get("kind"), "excess")
_, _, d_mix = G.settle_attribution(
    [row("LONG", "BUY", 100), row("LONG", "SELL", 40)], 40.0, "LONG", "BUY", "SELL")
chk("E4 只要**任一**側超量就算 excess(寧可誤判成有別人,也不可漏)", d_mix.get("kind"), "excess")
chk("E5 乾淨窗 → 無 kind(trust=True)",
    G.settle_attribution([row("LONG", "BUY", 40), row("LONG", "SELL", 40)],
                         40.0, "LONG", "BUY", "SELL")[0], True)


class EntryBx(ClockBx):

    def __init__(self, srv_ms=0, **kw):
        super().__init__(**kw)
        self.srv_ms = int(srv_ms)

    def place_market(self, symbol, side, qty, position_side=None, client_id=None):
        r = super().place_market(symbol, side, qty, position_side, client_id)
        if self.srv_ms:
            r = dict(r, updateTime=self.srv_ms)
        return r


SRV_STAMP = NOW - 5000
e1 = trg.drive(mode="real", guards=FIXED, signals=trg.LONG_SIG,
               bx=EntryBx(srv_ms=SRV_STAMP, clock_skew_ms=-800, balance=10000.0))
p1 = e1["state"]["pos"]["A"]
chk("F1 ★下單回應的 updateTime 真的被讀出來當窗錨(entry_ts_src=server)",
    p1.get("entry_ts_src"), "server")
chk("F2 ★entry_ts_ms = min(本機估計, 伺服器時戳) → 取較早的伺服器時戳",
    p1.get("entry_ts_ms"), SRV_STAMP)

e2 = trg.drive(mode="real", guards=FIXED, signals=trg.LONG_SIG,
               bx=EntryBx(srv_ms=0, clock_skew_ms=-800, balance=10000.0))
p2 = e2["state"]["pos"]["A"]
chk("F3 回應無 updateTime → entry_ts_src=est(誠實標記)", p2.get("entry_ts_src"), "est")
chk("F4 ★且退回的是「本機+偏移」的伺服器時鐘估計,不是裸本機時戳",
    p2.get("entry_ts_ms"), NOW - 800)

chk("F5 ★_resp_srv_ms 認得下單回應的 updateTime", lt._resp_srv_ms({"updateTime": 123456789}), 123456789)
chk("F6 ★_resp_srv_ms **不**認得 open_with_bracket 的 wrapper(套錯層就是恆 0 → 死碼)",
    lt._resp_srv_ms({"entry_srv_ms": 123456789}), 0)


chk("H1 ★shortfall(少了自己的成交)→ info(唯一可以安心的情況)",
    G.settle_alert_level("qty_mismatch", {"kind": "shortfall"})[0], "info")
chk("H2 ★excess(窗內有別人的成交)→ warn", G.settle_alert_level("qty_mismatch", {"kind": "excess"})[0], "warn")
chk("H3 ★★reserved_side(已知有 bot 以外的行為者=最強外來訊號)→ **必須** warn",
    G.settle_alert_level("reserved_side", {})[0], "warn")
chk("H4 ★★no_rows(讀不到 userTrades,根本無從驗證)→ **必須** warn",
    G.settle_alert_level("no_rows", {})[0], "warn")
chk("H5 ★★bad_pos_qty(數量不可用,無從驗證)→ **必須** warn",
    G.settle_alert_level("bad_pos_qty", {})[0], "warn")
chk("H6 未知 reason → 預設 warn(fail-loud,不得靜默安心)",
    G.settle_alert_level("something_new_and_scary", {})[0], "warn")
chk("H7 detail=None 也不炸,且 fail-loud", G.settle_alert_level("no_rows", None)[0], "warn")
chk("H8 ★不變式:唯一會回 info 的就只有 shortfall",
    sorted({r for r in ("qty_mismatch", "reserved_side", "no_rows", "bad_pos_qty", "ok", "zzz")
            for k in (None, "excess", "shortfall", "weird")
            if G.settle_alert_level(r, {"kind": k} if k else {})[0] == "info"}
           and {k for k in ("excess", "shortfall", "weird", None)
                if G.settle_alert_level("qty_mismatch", {"kind": k} if k else {})[0] == "info"}),
    ["shortfall"])


class BadClockBx(ClockBx):
    def server_time(self):
        self._log("server_time")
        return 0


t0_g, fills_g = scen(0)
bxg = BadClockBx(fills=fills_g, pos_amt={})
out_g = trg.drive(mode="real", guards=FIXED, seed_state=seed(t0_g), bx=bxg)
chk("G1 ★荒謬偏移被拒收 → clock_offset_ms 維持 0(不採用 -56 年)",
    int(getattr(bxg, "clock_offset_ms", 0) or 0), 0)
chk("G2 ★有留下拒收紀錄(不是靜默吞掉)", len(ev(out_g, "clock_offset_rejected")) >= 1, True)
chk("G3 ★窗起點沒有被拉回 1970 年(否則會撈進整部歷史成交 → 誣告 excess)",
    bxg.windows[0][0] >= int(t0_g) - 10_000, True)
chk("G4 純函式:超界拒收、界內採用",
    (lt._adopt_clock_offset(type("B", (), {"clock_offset_ms": 0})(), 999_999, lambda e: None, "t"),
     lt._adopt_clock_offset(type("B", (), {"clock_offset_ms": 0})(), -450, lambda e: None, "t")),
    (False, True))


_orig_srv = lt._srv_now_ms
try:
    lt._srv_now_ms = lambda bx: int(lt.time.time() * 1000)
    NOGRACE = dict(FIXED, settle_window_grace_ms=0.0)
    t0_na, fills_na = scen(-800)
    neg_a = trg.drive(mode="real", guards=NOGRACE, seed_state=seed(t0_na),
                      bx=ClockBx(fills=fills_na, clock_skew_ms=-800, pos_amt={}))
    t0_nb, fills_nb = scen(+500)
    neg_b = trg.drive(mode="real", guards=NOGRACE, seed_state=seed(t0_nb),
                      bx=ClockBx(fills=fills_nb, clock_skew_ms=+500, pos_amt={}))
finally:
    lt._srv_now_ms = _orig_srv
chk("NEG1 癱瘓時鐘校正 → 本機偏快的誤報回來(證明 D2 由修補造成,非恆真)",
    len(ev(neg_a, "settle_untrusted")), 1)
chk("NEG2 癱瘓時鐘校正 → 本機偏慢的誤報也回來(證明 D3c 由修補造成)",
    len(ev(neg_b, "settle_untrusted")), 1)

npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"\n         got={got!r}\n         exp={exp!r}"))
print(f"settle_clock selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
