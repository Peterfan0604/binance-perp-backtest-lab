# -*- coding: utf-8 -*-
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


chk("A1 pt- 前綴 → 自家單", G.is_own_client_id("pt-abc123-99-tp"), True)
chk("A2 手動單 → 非自家", G.is_own_client_id("web_manual_1"), False)
chk("A3 None → 非自家", G.is_own_client_id(None), False)
chk("A4 空字串 → 非自家", G.is_own_client_id(""), False)
chk("A5 非字串 → 非自家", G.is_own_client_id(12345), False)
chk("A6 交易所自動 id → 非自家", G.is_own_client_id("autoclose-1751500800000"), False)

ORDERS = [
    {"orderId": 1, "clientOrderId": "pt-aaaa-1-tp"},
    {"orderId": 2, "clientOrderId": "manual-stop-SOXL"},
    {"orderId": 3, "clientOrderId": None},
    "not-a-dict",
    {"orderId": 4, "clientOrderId": "pt-bbbb-1-cl"},
]
chk("A7 只挑出自家一般單", G.own_open_orders(ORDERS), ["pt-aaaa-1-tp", "pt-bbbb-1-cl"])
chk("A8 空輸入 → []", G.own_open_orders(None), [])

ALGOS = [
    {"algoId": 11, "positionSide": "LONG", "clientAlgoId": "pt-aaaa-1-sl"},
    {"algoId": 12, "positionSide": "LONG", "clientAlgoId": "manual-sl-SOXL"},
    {"algoId": 13, "positionSide": "SHORT", "clientAlgoId": "pt-cccc-1-sl"},
    {"algoId": 14, "positionSide": "BOTH", "clientAlgoId": "pt-dddd-1-sl"},
    {"algoId": None, "positionSide": "LONG", "clientAlgoId": "pt-eeee-1-sl"},
]
chk("A9 LONG 側只撤自家(不含手動、不含對側)", G.own_algo_orders(ALGOS, "LONG"), [11, 14])
chk("A10 SHORT 側只撤自家", G.own_algo_orders(ALGOS, "SHORT"), [13, 14])
chk("A11 不給方向 → 只用前綴過濾", G.own_algo_orders(ALGOS), [11, 13, 14])

chk("A12 旗標 OFF → 不啟用、無 warn", G.own_orders_mode({"cancel_own_orders_only": False}), (False, None))
_en, _w = G.own_orders_mode({"cancel_own_orders_only": True, "idempotent_orders": False})
chk("A13 ON 但 idem OFF → fail-safe 降級", _en, False)
chk("A13b 降級必帶告警", bool(_w and "idempotent_orders" in _w), True)
chk("A14 兩者皆 ON → 啟用",
    G.own_orders_mode({"cancel_own_orders_only": True, "idempotent_orders": True}), (True, None))


class Bx:
    def __init__(self, orders=None, algos=None, cancel_err=None, algo_cancel_err=None):
        self.calls = []
        self._orders = orders if orders is not None else list(ORDERS)
        self._algos = algos if algos is not None else list(ALGOS)
        self.cancel_err = cancel_err
        self.algo_cancel_err = algo_cancel_err

    def cancel_all(self, symbol):
        self.calls.append(("cancel_all", symbol)); return {}

    def cancel_algos(self, symbol, position_side=None):
        self.calls.append(("cancel_algos", symbol, position_side)); return {}

    def open_orders(self, symbol):
        self.calls.append(("open_orders", symbol)); return self._orders

    def open_algos(self, symbol, strict=False):
        self.calls.append(("open_algos", symbol)); return self._algos

    def cancel_order(self, symbol, orig_client_id):
        self.calls.append(("cancel_order", symbol, orig_client_id))
        if self.cancel_err:
            raise RuntimeError(self.cancel_err)
        return {}

    def cancel_algo(self, algo_id):
        self.calls.append(("cancel_algo", algo_id))
        if self.algo_cancel_err:
            raise RuntimeError(self.algo_cancel_err)
        return {}


OFF = dict(G.DEFAULTS)
ON = dict(G.DEFAULTS, cancel_own_orders_only=True, idempotent_orders=True)
DEGRADE = dict(G.DEFAULTS, cancel_own_orders_only=True, idempotent_orders=False)

bx = Bx(); lt._cancel_bot_orders(bx, "SOXLUSDT", OFF)
chk("B1 OFF → 走 cancel_all(舊行為位元一致)", bx.calls, [("cancel_all", "SOXLUSDT")])

bx = Bx(); lt._cancel_bot_orders(bx, "SOXLUSDT", ON)
chk("B2 ON → 絕不呼叫 cancel_all", any(c[0] == "cancel_all" for c in bx.calls), False)
chk("B3 ON → 只撤自家的兩張單",
    [c for c in bx.calls if c[0] == "cancel_order"],
    [("cancel_order", "SOXLUSDT", "pt-aaaa-1-tp"), ("cancel_order", "SOXLUSDT", "pt-bbbb-1-cl")])
chk("B4 ON → 手動單完全沒被碰",
    any("manual" in str(c) for c in bx.calls), False)

bx = Bx(); lt._cancel_bot_orders(bx, "SOXLUSDT", DEGRADE)
chk("B5 ON+idem OFF → fail-safe 降級回 cancel_all", bx.calls, [("cancel_all", "SOXLUSDT")])

bx = Bx(cancel_err='HTTP 400 -> {"code":-2011,"msg":"Unknown order sent."}')
lt._cancel_bot_orders(bx, "SOXLUSDT", ON)
chk("B6 -2011 略過不拋", len([c for c in bx.calls if c[0] == "cancel_order"]), 2)

bx = Bx(cancel_err='HTTP 400 -> {"code":-1111,"msg":"Precision"}')
try:
    lt._cancel_bot_orders(bx, "SOXLUSDT", ON); raised = False
except Exception:
    raised = True
chk("B7 非 -2011 硬錯 → 往上拋(交 _retry)", raised, True)

bx = Bx(); lt._cancel_bot_algos(bx, "SOXLUSDT", OFF, "LONG")
chk("B8 algos OFF → 走 bx.cancel_algos(舊行為)", bx.calls, [("cancel_algos", "SOXLUSDT", "LONG")])

bx = Bx(); lt._cancel_bot_algos(bx, "SOXLUSDT", ON, "LONG")
chk("B9 algos ON → 只撤自家同側(11=pt- LONG, 14=pt- BOTH)",
    [c for c in bx.calls if c[0] == "cancel_algo"], [("cancel_algo", 11), ("cancel_algo", 14)])
chk("B10 algos ON → 手動停損(12)與對側(13)未被撤",
    any(c == ("cancel_algo", 12) or c == ("cancel_algo", 13) for c in bx.calls), False)


class BracketBx(trg.FakeBx):

    def __init__(self, **kw):
        super().__init__(**kw)
        self._orders = [{"orderId": 1, "clientOrderId": "pt-aaaa-1-tp"},
                        {"orderId": 2, "clientOrderId": "manual-stop-SOXL"}]
        self._algos = [{"algoId": 11, "positionSide": "LONG", "clientAlgoId": "pt-aaaa-1-sl"},
                       {"algoId": 12, "positionSide": "LONG", "clientAlgoId": "manual-sl-SOXL"}]

    def open_orders(self, symbol):
        self._log("open_orders", symbol); return self._orders

    def open_algos(self, symbol, strict=False):
        self._log("open_algos", symbol); return self._algos

    def cancel_order(self, symbol, orig_client_id):
        self._log("cancel_order", symbol, orig_client_id); return {}


def e2e(guards):
    return trg.drive(
        mode="real", guards=guards,
        seed_state={"start_equity": 1000.0, "equity": 1000.0,
                    "pos": {"A": trg.held_pos()}, "stats": {}},
        bx=BracketBx(pos_amt={}, realized={"reconciled": True, "realized_pnl": 5.0, "commission": 0.2}))


res_on = e2e(dict(trg.RISK_OFF, cancel_own_orders_only=True, idempotent_orders=True))
calls_on = [tuple(c) for c in res_on["bx_calls"]]
chk("C1 e2e ON → 未呼叫 cancel_all", any(c[0] == "cancel_all" for c in calls_on), False)
chk("C2 e2e ON → 撤掉 bot 停利", ("cancel_order", "MUUSDT", "pt-aaaa-1-tp") in calls_on, True)
chk("C3 e2e ON → 撤掉 bot 停損 algo", ("cancel_algo", 11) in calls_on, True)
chk("C4 e2e ON → 手動停損 algo(12) 未被撤", ("cancel_algo", 12) in calls_on, False)
chk("C5 e2e ON → 手動一般單未被撤", any("manual" in str(c) for c in calls_on), False)
chk("C6 e2e ON → 仍正常平倉結算",
    [e["type"] for e in res_on["events"] if e["type"] == "close"], ["close"])

res_off = e2e(dict(trg.RISK_OFF))
calls_off = [tuple(c) for c in res_off["bx_calls"]]
chk("C7 e2e OFF → 走 cancel_all(舊行為)", ("cancel_all", "MUUSDT") in calls_off, True)
chk("C8 e2e OFF → 不查 openOrders", any(c[0] == "open_orders" for c in calls_off), False)


BAR = 1783600000000
chk("D1 idem OFF → 無 cid(舊行為)", lt._stop_cid({"idempotent_orders": False}, "A", BAR, "t1"), None)
chk("D2 無 bar_t → 無 cid", lt._stop_cid({"idempotent_orders": True}, "A", None, "t1"), None)
_c1 = lt._stop_cid({"idempotent_orders": True}, "A", BAR, "t104.0")
_c2 = lt._stop_cid({"idempotent_orders": True}, "A", BAR, "t105.0")
chk("D3 idem ON → pt- 前綴", bool(_c1 and _c1.startswith("pt-")), True)
chk("D4 同 K 棒不同停損價 → 不同 id(避開交易所去重)", _c1 != _c2, True)
chk("D5 同輸入 → 恆同 id", lt._stop_cid({"idempotent_orders": True}, "A", BAR, "t104.0"), _c1)
chk("D6 產出的 id 被自家辨識", G.is_own_client_id(_c1), True)
chk("D7 長度 <= 32", len(_c1) <= 32, True)


class TrailBx(trg.FakeBx):

    def __init__(self, **kw):
        super().__init__(**kw)
        self._algos = [{"algoId": 11, "positionSide": "LONG", "clientAlgoId": "pt-aaaa-1-sl"},
                       {"algoId": 12, "positionSide": "LONG", "clientAlgoId": "manual-sl"}]

    def open_orders(self, symbol):
        self._log("open_orders", symbol); return []

    def open_algos(self, symbol, strict=False):
        self._log("open_algos", symbol); return self._algos

    def cancel_order(self, symbol, orig_client_id):
        self._log("cancel_order", symbol, orig_client_id); return {}


res_tr = trg.drive(
    mode="real", guards=dict(trg.RISK_OFF, cancel_own_orders_only=True, idempotent_orders=True),
    klines=trg.mk_klines(close=105.5, high=106.0, low=105.0),
    seed_state={"start_equity": 1000.0, "equity": 1000.0,
                "pos": {"A": trg.held_pos(tp=None, exit_mode="trail", be=1.0, tk=2.0, ext=100.0)},
                "stats": {}},
    bx=TrailBx(pos_amt={("MUUSDT", "LONG"): 40.0}, mark=110.0))
calls_tr = [tuple(c) for c in res_tr["bx_calls"]]
_stops = [c for c in calls_tr if c[0] == "place_stop"]
chk("D8 trail 有重掛停損", len(_stops), 1)
chk("D9 trail 重掛的停損帶 client_id", _stops[0][-1] if _stops else None, True)
chk("D10 trail 只撤自家 algo(11)", ("cancel_algo", 11) in calls_tr, True)
chk("D11 trail 未撤手動 algo(12)", ("cancel_algo", 12) in calls_tr, False)
chk("D12 trail 未呼叫 cancel_all", any(c[0] == "cancel_all" for c in calls_tr), False)
chk("D13 trail 事件正常發出",
    any(e.get("type") == "trail" for e in res_tr["events"]), True)
chk("D14 trail 後記錄新停損的 algoId(不再依賴認領)",
    res_tr["state"]["pos"]["A"].get("algo_ids"), [1])


LEGACY = [
    {"algoId": 77, "positionSide": "LONG"},
    {"algoId": 78, "positionSide": "LONG", "clientAlgoId": "pt-aaaa-1-sl"},
    {"algoId": 79, "positionSide": "LONG", "clientAlgoId": "webui-manual"},
    {"algoId": 80, "positionSide": "SHORT"},
]
chk("E1 只認領同側無 clientAlgoId 的單", G.adoptable_algo_ids(LEGACY, "LONG"), [77])
chk("E2 對側只認領對側", G.adoptable_algo_ids(LEGACY, "SHORT"), [80])
chk("E3 空輸入 → []", G.adoptable_algo_ids(None, "LONG"), [])

REC_DIRTY = {"untracked_positions": [{"symbol": "SOXLUSDT"}],
             "qty_mismatch": [{"symbol": "IRENUSDT"}], "orphan_algos": [], "clean": False}
chk("E4 dirty symbols = 未追蹤 ∪ 數量不符",
    G.reconcile_dirty_symbols(REC_DIRTY), {"SOXLUSDT", "IRENUSDT"})
chk("E5 clean 報告 → 空集合", G.reconcile_dirty_symbols({"clean": True}), set())
chk("E6 None → 空集合", G.reconcile_dirty_symbols(None), set())

bx = Bx(algos=list(LEGACY))
lt._cancel_bot_algos(bx, "MUUSDT", ON, "LONG", None, own_ids=[77])
_cancelled = [c[1] for c in bx.calls if c[0] == "cancel_algo"]
chk("E7 認領的舊停損(77)與自家 pt-(78) 都撤", sorted(_cancelled), [77, 78])
chk("E8 手動(79)與對側(80) 未撤", (79 in _cancelled) or (80 in _cancelled), False)

SL, QTY, TICK = 97.5, 40.0, 0.001
MINE = {"algoId": 77, "positionSide": "LONG", "triggerPrice": "97.5", "quantity": "40"}
chk("E15 唯一一張、價量皆符 → 認領",
    G.adopt_legacy_stop([MINE], "LONG", SL, QTY, TICK), ([77], "adopted"))
chk("E16 同側兩張無標記 → 模稜兩可,放棄(保護手動單)",
    G.adopt_legacy_stop([MINE, {"algoId": 78, "positionSide": "LONG", "triggerPrice": "90.0"}],
                        "LONG", SL, QTY, TICK), ([], "ambiguous_multiple_unlabeled"))
chk("E17 觸發價不符 → 放棄",
    G.adopt_legacy_stop([dict(MINE, triggerPrice="93.0")], "LONG", SL, QTY, TICK),
    ([], "trigger_price_mismatch"))
chk("E18 數量不符 → 放棄",
    G.adopt_legacy_stop([dict(MINE, quantity="10")], "LONG", SL, QTY, TICK), ([], "qty_mismatch"))
chk("E19 無觸發價 → 放棄",
    G.adopt_legacy_stop([{"algoId": 77, "positionSide": "LONG"}], "LONG", SL, QTY, TICK),
    ([], "no_trigger_price"))
chk("E20 只有 pt- 標記單 → 無須認領",
    G.adopt_legacy_stop([{"algoId": 78, "positionSide": "LONG", "clientAlgoId": "pt-x-1-sl"}],
                        "LONG", SL, QTY, TICK), ([], "no_unlabeled_algo"))
chk("E21 容差內的觸發價 → 仍認領",
    G.adopt_legacy_stop([dict(MINE, triggerPrice="97.5015")], "LONG", SL, QTY, TICK)[0], [77])

chk("E22 -2011 → 良性", G.is_benign_cancel_err('HTTP 400 -> {"code":-2011,"msg":"Unknown order"}'), True)
chk("E23 -2013 → 良性", G.is_benign_cancel_err('{"code":-2013}'), True)
chk("E24 -1111 → 非良性", G.is_benign_cancel_err('{"code":-1111}'), False)
chk("E25 訊息含 -20110 不誤判", G.is_benign_cancel_err('{"code":-20110,"msg":"x"}'), False)
chk("E26 -4015 → 重複 id", G.is_duplicate_order_err('{"code":-4015,"msg":"..."}'), True)
chk("E27 Duplicate 字樣 → 重複 id", G.is_duplicate_order_err('Duplicate order sent.'), True)
chk("E28 一般錯誤 → 非重複", G.is_duplicate_order_err('{"code":-2010}'), False)

bx = Bx(algos=[{"algoId": 11, "positionSide": "LONG", "clientAlgoId": "pt-a-1-sl"}],
        algo_cancel_err='HTTP 400 -> {"code":-1111,"msg":"Precision"}')
try:
    lt._cancel_bot_algos(bx, "MUUSDT", ON, "LONG"); raised_algo = False
except Exception:
    raised_algo = True
chk("E29 algo 撤單硬錯 → 往上拋(疊單防線)", raised_algo, True)

bx = Bx(algos=[{"algoId": 11, "positionSide": "LONG", "clientAlgoId": "pt-a-1-sl"}],
        algo_cancel_err='HTTP 400 -> {"code":-2011,"msg":"Unknown order"}')
chk("E30 algo 撤單 -2011 → 視為已撤,不拋", lt._cancel_bot_algos(bx, "MUUSDT", ON, "LONG"), [11])


class StrictAlgoBx(trg.FakeBx):

    def open_algos(self, symbol, strict=False):
        self._log("open_algos", symbol, strict)
        if strict:
            raise RuntimeError("HTTP 500 -> openAlgoOrders unavailable")
        return []


bx = StrictAlgoBx()
try:
    lt._cancel_bot_algos(bx, "MUUSDT", ON, "LONG"); raised_get = False
except Exception:
    raised_get = True
chk("E31 open_algos GET 失敗 → 往上拋,不得靜默回空清單", raised_get, True)


def e2e_adopt(risk_rows, reconcile=True, algos=None):
    return trg.drive(
        mode="real",
        guards=dict(trg.RISK_OFF, cancel_own_orders_only=True, idempotent_orders=True,
                    startup_reconcile=reconcile),
        seed_state={"start_equity": 1000.0, "equity": 1000.0,
                    "pos": {"A": trg.held_pos()}, "stats": {}},
        bx=trg.FakeBx(pos_amt={("MUUSDT", "LONG"): 40.0}, risk_rows=risk_rows,
                      algos={"MUUSDT": algos if algos is not None else [dict(MINE)]}))


CLEAN_ROWS = [{"symbol": "MUUSDT", "positionSide": "LONG", "positionAmt": "40", "entryPrice": "100"}]
DIRTY_ROWS = [{"symbol": "MUUSDT", "positionSide": "LONG", "positionAmt": "99", "entryPrice": "100"}]

r_clean = e2e_adopt(CLEAN_ROWS)
chk("E9 e2e 乾淨 symbol → 認領舊停損寫入 state",
    r_clean["state"]["pos"]["A"].get("algo_ids"), [77])
chk("E10 e2e 認領事件已發出",
    any(e.get("type") == "adopt_legacy_algos" for e in r_clean["events"]), True)

r_dirty = e2e_adopt(DIRTY_ROWS)
chk("E11 e2e 不乾淨 symbol(SOXL 情境)→ 絕不認領",
    "algo_ids" in r_dirty["state"]["pos"]["A"], False)
chk("E12 e2e 不乾淨 → 發出 adopt_skipped",
    [e.get("reason") for e in r_dirty["events"] if e.get("type") == "adopt_skipped"],
    ["symbol_not_clean"])

r_coexist = e2e_adopt(CLEAN_ROWS,
                      algos=[dict(MINE), {"algoId": 88, "positionSide": "LONG", "triggerPrice": "90.0"}])
chk("E32 使用者同側加掛手動停損(持倉不變→clean)→ 絕不認領",
    "algo_ids" in r_coexist["state"]["pos"]["A"], False)
chk("E33 並發出 ambiguous 原因(可見)",
    [e.get("reason") for e in r_coexist["events"] if e.get("type") == "adopt_skipped"],
    ["ambiguous_multiple_unlabeled"])

r_norec = e2e_adopt(CLEAN_ROWS, reconcile=False)
chk("E13 startup_reconcile OFF → 不認領(無法驗證乾淨)",
    "algo_ids" in r_norec["state"]["pos"]["A"], False)
chk("E14 reconcile OFF → 發出 adopt_skipped(原因明確)",
    [e.get("reason") for e in r_norec["events"] if e.get("type") == "adopt_skipped"],
    ["startup_reconcile_off"])


_orig = G.is_own_client_id
try:
    G.is_own_client_id = lambda cid, prefix=G.CLIENT_ID_PREFIX: True
    bx = Bx(); lt._cancel_bot_orders(bx, "SOXLUSDT", ON)
    leaked = any("manual" in str(c) for c in bx.calls)
finally:
    G.is_own_client_id = _orig
chk("NEG 癱瘓前綴比對 → 手動單被撤(證明 B4 非恆真)", leaked, True)

_orig_dirty = G.reconcile_dirty_symbols
try:
    G.reconcile_dirty_symbols = lambda rec: set()
    r_bad = e2e_adopt(DIRTY_ROWS)
    adopted_anyway = "algo_ids" in r_bad["state"]["pos"]["A"]
finally:
    G.reconcile_dirty_symbols = _orig_dirty
chk("NEG2 拿掉乾淨前提 → 不乾淨 symbol 被認領(證明 E11 非恆真)", adopted_anyway, True)

npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"\n         got={got!r}\n         exp={exp!r}"))
print(f"cancel_own_orders selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
