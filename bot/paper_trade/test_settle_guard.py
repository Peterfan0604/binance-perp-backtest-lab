# -*- coding: utf-8 -*-
import sys
import os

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


def row(ps, side, qty, rp=0.0, cm=0.0):
    return {"positionSide": ps, "side": side, "qty": str(qty),
            "realizedPnl": str(rp), "commission": str(cm), "commissionAsset": "USDT"}


ROWS_CLEAN = [row("LONG", "BUY", 40, 0.0, 0.5), row("LONG", "SELL", 40, 12.0, 0.5)]
chk("A1 side_fill_qty 只算同側同方向", G.side_fill_qty(ROWS_CLEAN, "LONG", "BUY"), 40.0)
chk("A2 side_fill_qty 反向", G.side_fill_qty(ROWS_CLEAN, "LONG", "SELL"), 40.0)
chk("A3 side_fill_qty 濾掉別的 positionSide",
    G.side_fill_qty(ROWS_CLEAN + [row("SHORT", "BUY", 99)], "LONG", "BUY"), 40.0)
chk("A4 BOTH 視為相符(one-way)", G.side_fill_qty([row("BOTH", "BUY", 7)], "LONG", "BUY"), 7.0)
chk("A5 壞欄位跳過、不當 0 混入", G.side_fill_qty([row("LONG", "BUY", "abc")], "LONG", "BUY"), 0.0)


def att(rows, qty=40.0, ps="LONG", en="BUY", ex="SELL", **kw):
    return G.settle_attribution(rows, qty, ps, en, ex, **kw)


chk("B1 乾淨窗 → 信任", att(ROWS_CLEAN)[:2], (True, "ok"))
chk("B2 rows=None(讀不到)→ 不信任", att(None)[:2], (False, "no_rows"))
chk("B3 pos_qty<=0 → 不信任", att(ROWS_CLEAN, qty=0.0)[:2], (False, "bad_pos_qty"))

TSM = [row("LONG", "BUY", 0.23, 0.0, 0.05133),
       row("LONG", "BUY", 1.98, 0.0, 0.44154),
       row("LONG", "SELL", 1.98, -2.82470, 0.43855),
       row("LONG", "SELL", 0.23, -1.68139, 0.05049)]
tsm_trust, tsm_reason, tsm_detail = att(TSM, qty=0.23)
chk("B4 ★TSM 事故重現 → 不信任", (tsm_trust, tsm_reason), (False, "qty_mismatch"))
chk("B5 ★偵測到窗內開倉量 2.21 ≠ bot 的 0.23",
    (tsm_detail["window_open_qty"], tsm_detail["window_close_qty"], tsm_detail["pos_qty"]),
    (2.21, 2.21, 0.23))
_poison = sum(float(r["realizedPnl"]) for r in TSM) - sum(float(r["commission"]) for r in TSM)
chk("B6 ★若不擋,會採用的污染值 = -5.4880(當日實際記進 bot 的數字)", round(_poison, 4), -5.4880)
_own = -1.68139 - 0.05133 - 0.05049
chk("B6b ★bot 自己那一份只有 -1.7832(結構上限)→ 誤記了 -3.70", round(_poison - _own, 4), -3.7048)

chk("B7 reserved_side(同側)→ 不信任",
    att(ROWS_CLEAN, symbol="MUUSDT", reserved_sides={"MUUSDT": {"LONG"}})[:2], (False, "reserved_side"))
chk("B8 reserved_side(BOTH)→ 不信任",
    att(ROWS_CLEAN, symbol="MUUSDT", reserved_sides={"MUUSDT": {"BOTH"}})[:2], (False, "reserved_side"))
chk("B9 reserved 只保留反向 → 本側照常信任",
    att(ROWS_CLEAN, symbol="MUUSDT", reserved_sides={"MUUSDT": {"SHORT"}})[:2], (True, "ok"))
chk("B10 reserved 是別的 symbol → 不影響",
    att(ROWS_CLEAN, symbol="MUUSDT", reserved_sides={"BTCUSDT": {"LONG"}})[:2], (True, "ok"))

SAME_BAR = ROWS_CLEAN + [row("LONG", "SELL", 40, -1.0, 0.5)]
chk("B11 降級窗 + qty 對不上 → 仍信任(qty 檢查停用,不誤報)",
    att(SAME_BAR, window_degraded=True)[:2], (True, "ok_degraded_window"))
chk("B12 ★但非降級窗時,同一批 rows 必被 qty 檢查抓到(證明 B11 不是恆真)",
    att(SAME_BAR)[:2], (False, "qty_mismatch"))
chk("B13 降級窗仍受 reserved_side 保護",
    att(SAME_BAR, symbol="MUUSDT", reserved_sides={"MUUSDT": {"LONG"}}, window_degraded=True)[:2],
    (False, "reserved_side"))

chk("B14 誤差 1% → 仍信任", att([row("LONG", "BUY", 40.4), row("LONG", "SELL", 40.4)])[0], True)
chk("B15 誤差 3% → 不信任", att([row("LONG", "BUY", 41.2), row("LONG", "SELL", 41.2)])[1], "qty_mismatch")
chk("B16 少了平倉腿(帳目延遲)→ 不信任(寧可估計也不少記)",
    att([row("LONG", "BUY", 40)])[1], "qty_mismatch")


class FakeBxUT(trg.FakeBx):

    def __init__(self, rows=None, **kw):
        super().__init__(**kw)
        self.rows = rows

    def user_trades(self, symbol, start_ms, end_ms):
        self._log("user_trades", symbol)
        self.last_window = (start_ms, end_ms)
        return self.rows


CLEAN_E2E = [row("LONG", "BUY", 40, 0.0, 0.5), row("LONG", "SELL", 40, 12.0, 0.5)]
DIRTY_E2E = CLEAN_E2E + [row("LONG", "BUY", 60, 0.0, 0.7), row("LONG", "SELL", 60, -99.0, 0.7)]
SEED_TS = {"start_equity": 1000.0, "equity": 1000.0, "stats": {},
           "pos": {"A": dict(trg.held_pos(), entry_ts_ms=trg.LAST_BAR)}}
SEED_OLD = {"start_equity": 1000.0, "equity": 1000.0, "stats": {},
            "pos": {"A": trg.held_pos()}}


def ev(out, t):
    return [e for e in out["events"] if e.get("type") == t]


def close_of(out):
    c = ev(out, "close")
    if not c:
        return (None, None)
    e = c[0]
    return (e.get("pnl", e.get("pnl_est")), e.get("pnl_actual"))


ON = dict(trg.RISK_OFF, settle_own_pnl_guard=True)

off = trg.drive(mode="real", guards=trg.RISK_OFF, seed_state=SEED_TS,
                bx=FakeBxUT(rows=DIRTY_E2E, pos_amt={},
                            realized={"reconciled": True, "realized_pnl": -99.0, "commission": 1.2}))
chk("C1 OFF → 呼叫 realized_by_side", any(c[0] == "realized_by_side" for c in off["bx_calls"]), True)
chk("C2 OFF → 不呼叫 user_trades", any(c[0] == "user_trades" for c in off["bx_calls"]), False)
chk("C3 OFF → 採用污染值(pnl_actual=True)", close_of(off), (-100.2, True))
chk("C4 OFF → 無 settle_untrusted", len(ev(off, "settle_untrusted")), 0)

on_clean = trg.drive(mode="real", guards=ON, seed_state=SEED_TS,
                     bx=FakeBxUT(rows=CLEAN_E2E, pos_amt={}))
chk("C5 ON → 改呼叫 user_trades", any(c[0] == "user_trades" for c in on_clean["bx_calls"]), True)
chk("C6 ON → 不再呼叫 realized_by_side", any(c[0] == "realized_by_side" for c in on_clean["bx_calls"]), False)
chk("C7 ON + 乾淨 → 採用 12.0 - 1.0 = 11.0(pnl_actual=True)", close_of(on_clean), (11.0, True))
chk("C8 ON + 乾淨 → 無 settle_untrusted", len(ev(on_clean, "settle_untrusted")), 0)

on_dirty = trg.drive(mode="real", guards=ON, seed_state=SEED_TS,
                     bx=FakeBxUT(rows=DIRTY_E2E, pos_amt={}))
u = ev(on_dirty, "settle_untrusted")
chk("C9 ★ON + 污染 → emit settle_untrusted", len(u), 1)
chk("C10 ★理由=qty_mismatch,且回報窗內數量", (u[0]["reason"], u[0]["window_open_qty"], u[0]["pos_qty"]),
    ("qty_mismatch", 100.0, 40.0))
_pnl, _actual = close_of(on_dirty)
chk("C11 ★污染值 -89.4 未被採用", _pnl == -89.4, False)
chk("C12 ★pnl_actual=False(標記待對帳)", _actual, False)
chk("C13 ★state 記的是估計值(與 close 事件同一個數)",
    abs(on_dirty["state"]["stats"]["A"]["realized"] - _pnl) < 1e-3, True)
chk("C13b ★state 裡也沒有污染值", on_dirty["state"]["stats"]["A"]["realized"] == -89.4, False)
chk("C13c ★close 事件用 pnl_est 鍵(非 pnl)→ 下游一眼看得出是估計",
    ("pnl_est" in ev(on_dirty, "close")[0], "pnl" in ev(on_dirty, "close")[0]), (True, False))

on_res = trg.drive(mode="real", guards=dict(ON, reserved_symbols=["MUUSDT"]), seed_state=SEED_TS,
                   bx=FakeBxUT(rows=CLEAN_E2E, pos_amt={}))
r = ev(on_res, "settle_untrusted")
chk("C14 保留 symbol → 即使 rows 乾淨也不信任", (len(r), r[0]["reason"] if r else None), (1, "reserved_side"))

on_old = trg.drive(mode="real", guards=ON, seed_state=SEED_OLD,
                   bx=FakeBxUT(rows=DIRTY_E2E, pos_amt={}))
chk("C15 舊 state → emit settle_degraded_window", len(ev(on_old, "settle_degraded_window")), 1)
chk("C16 降級窗 → 不因 qty 誤報 settle_untrusted", len(ev(on_old, "settle_untrusted")), 0)
chk("C17 降級窗 → 仍採用交易所值(pnl_actual=True)", close_of(on_old)[1], True)

bx_w = FakeBxUT(rows=CLEAN_E2E, pos_amt={})
trg.drive(mode="real", guards=ON,
          seed_state={"start_equity": 1000.0, "equity": 1000.0, "stats": {},
                      "pos": {"A": dict(trg.held_pos(), entry_ts_ms=1234567)}}, bx=bx_w)
chk("C18 ★窗起點 = entry_ts_ms(成交時刻),非 entry_bar(棒收盤)", bx_w.last_window[0], 1234567)

e_on = trg.drive(mode="real", guards=ON, signals=trg.LONG_SIG, bx=FakeBxUT(rows=None, balance=10000.0))
e_off = trg.drive(mode="real", guards=trg.RISK_OFF, signals=trg.LONG_SIG, bx=FakeBxUT(rows=None, balance=10000.0))
chk("C19 ON 開新倉 → state 含 entry_ts_ms", "entry_ts_ms" in e_on["state"]["pos"]["A"], True)
chk("C20 OFF 開新倉 → state **不含** entry_ts_ms(位元同前,golden 綠)",
    "entry_ts_ms" in e_off["state"]["pos"]["A"], False)


_orig = G.settle_attribution
try:
    G.settle_attribution = lambda *a, **k: (True, "ok", {})
    neut = trg.drive(mode="real", guards=ON, seed_state=SEED_TS,
                     bx=FakeBxUT(rows=DIRTY_E2E, pos_amt={}))
finally:
    G.settle_attribution = _orig
chk("NEG1 癱瘓 settle_attribution → 污染值 -89.4 被採用(證明 C9~C13 由守門造成)",
    close_of(neut), (-89.4, True))
chk("NEG2 癱瘓後不再 emit settle_untrusted", len(ev(neut, "settle_untrusted")), 0)


npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"\n         got={got!r}\n         exp={exp!r}"))
print(f"settle_guard selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
