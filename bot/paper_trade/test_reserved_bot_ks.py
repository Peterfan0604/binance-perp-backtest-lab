# -*- coding: utf-8 -*-
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pt_guards as G
import test_run_golden as trg

CASES = []


def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))


DAY = trg.THU.strftime("%Y-%m-%d")


REC = {"untracked_positions": [{"symbol": "SOXLUSDT", "positionSide": "LONG"}],
       "qty_mismatch": [{"symbol": "IRENUSDT", "positionSide": "SHORT"}],
       "orphan_algos": [], "clean": False}
AUTO = {"reserve_untracked_symbols": True}

chk("A1 兩旗標皆關 → 空", G.resolve_reserved_sides({}, REC), {})
chk("A2 明列 → 兩個方向都擋",
    G.resolve_reserved_sides({"reserved_symbols": ["muusdt"]}, REC),
    {"MUUSDT": {"LONG", "SHORT", "BOTH"}})
chk("A3 自動:只記對帳報出的那個 positionSide",
    G.resolve_reserved_sides(AUTO, REC), {"SOXLUSDT": {"LONG"}, "IRENUSDT": {"SHORT"}})
chk("A4 明列 ∪ 自動",
    G.resolve_reserved_sides(dict(AUTO, reserved_symbols=["BTCUSDT"]), REC),
    {"BTCUSDT": {"LONG", "SHORT", "BOTH"}, "SOXLUSDT": {"LONG"}, "IRENUSDT": {"SHORT"}})
chk("A5 reconcile 沒跑 → 只用明列",
    G.resolve_reserved_sides(dict(AUTO, reserved_symbols=["BTCUSDT"]), None),
    {"BTCUSDT": {"LONG", "SHORT", "BOTH"}})
chk("A6 one-way 帳戶(positionSide 缺 → BOTH)",
    G.resolve_reserved_sides(AUTO, {"untracked_positions": [{"symbol": "MUUSDT"}]}),
    {"MUUSDT": {"BOTH"}})
chk("A7 相容函式仍回 symbol 集合",
    G.resolve_reserved_symbols(AUTO, REC), {"SOXLUSDT", "IRENUSDT"})

RS = {"SOXLUSDT": {"LONG"}}
chk("A8 hedge:同方向(LONG)被擋",
    G.reserved_entry_block("SOXLUSDT", 1, True, RS), (True, "reserved_side_long"))
chk("A9 hedge:★對側(SHORT)放行 —— 交易所端是另一顆部位,不會合併",
    G.reserved_entry_block("SOXLUSDT", -1, True, RS), (False, None))
chk("A10 hedge:他人在 SHORT 側 → SHORT 擋、LONG 放行",
    (G.reserved_entry_block("X", -1, True, {"X": {"SHORT"}})[0],
     G.reserved_entry_block("X", 1, True, {"X": {"SHORT"}})[0]), (True, False))
chk("A11 one-way:任何方向都擋(只有一顆淨部位)",
    (G.reserved_entry_block("SOXLUSDT", 1, False, RS)[0],
     G.reserved_entry_block("SOXLUSDT", -1, False, RS)[0]), (True, True))
chk("A12 one-way 的擋單原因可辨識",
    G.reserved_entry_block("SOXLUSDT", -1, False, RS)[1], "reserved_oneway_any_side")
chk("A13 sides 含 BOTH(one-way 來源)→ hedge 下也全擋",
    G.reserved_entry_block("X", -1, True, {"X": {"BOTH"}}), (True, "reserved_side_both"))
chk("A14 不在名單 → 放行", G.reserved_entry_block("ZZZ", 1, True, RS), (False, None))
chk("A15 明列 symbol → 兩方向皆擋",
    (G.reserved_entry_block("M", 1, True, {"M": {"LONG", "SHORT", "BOTH"}})[0],
     G.reserved_entry_block("M", -1, True, {"M": {"LONG", "SHORT", "BOTH"}})[0]), (True, True))


POS = {"A": {"symbol": "MUUSDT", "entry": 100.0, "qty": 40.0, "dir": 1},
       "B": {"symbol": "BTCUSDT", "entry": 60000.0, "qty": 0.01, "dir": -1}}
u, miss = G.bot_unrealized(POS, {"MUUSDT": 101.0, "BTCUSDT": 59000.0})
chk("B1 多單獲利 + 空單獲利", round(u, 6), round(40.0 + 10.0, 6))
chk("B2 無缺漏", miss, [])
u2, _ = G.bot_unrealized(POS, {"MUUSDT": 99.0, "BTCUSDT": 61000.0})
chk("B3 兩邊都虧", round(u2, 6), round(-40.0 - 10.0, 6))
u3, miss3 = G.bot_unrealized(POS, {"MUUSDT": 100.0})
chk("B4 缺 mark → 回報 missing(呼叫端不得當成 0)", (round(u3, 6), miss3), (0.0, ["BTCUSDT"]))
chk("B5 空部位 → 0", G.bot_unrealized({}, {"MUUSDT": 1.0}), (0.0, []))
chk("B6 非 dict 部位(如 _lastbar 標記)略過",
    G.bot_unrealized({"A_lastbar": 123}, {})[0], 0.0)


BD = {"key": DAY, "realized": -3.0, "unreal_open": 2.0}
chk("C1 pnl = 已實現 + 現未實現 − 起始未實現",
    G.bot_kill_switch_state(BD, -1.0, 10.0), (False, -6.0))
chk("C2 達門檻 → 斷路", G.bot_kill_switch_state(BD, -1.0, 6.0), (True, -6.0))
chk("C3 limit=0 → 停用", G.bot_kill_switch_state(BD, -100.0, 0.0), (False, 0.0))
chk("C4 limit<0 → 停用", G.bot_kill_switch_state(BD, -100.0, -5.0), (False, 0.0))
chk("C5 bot_day 缺 → 停用", G.bot_kill_switch_state(None, -100.0, 5.0), (False, 0.0))
chk("C6 獲利不斷路", G.bot_kill_switch_state(BD, 50.0, 6.0), (False, 45.0))


UNTRACKED = [{"symbol": "MUUSDT", "positionSide": "LONG", "positionAmt": "5", "entryPrice": "100"}]
SHORT_SIG = {"A": [(-1, 1.0, trg.LAST_BAR)]}


def e2e_reserved(signals=None, **g):
    return trg.drive(
        mode="real",
        guards=dict(trg.RISK_OFF, startup_reconcile=True, **g),
        signals=signals or trg.LONG_SIG,
        bx=trg.FakeBx(balance=10000.0, risk_rows=UNTRACKED))


on = e2e_reserved(reserve_untracked_symbols=True)
chk("D1 他人持 LONG → bot 的 LONG 進場被擋",
    [e.get("reason") for e in on["events"] if e.get("type") == "skip"], ["reserved_side_long"])
chk("D2 沒有開倉", any(e.get("type") == "open" for e in on["events"]), False)
chk("D3 開機 emit reserved_symbols + sides",
    [(e.get("symbols"), e.get("sides")) for e in on["events"] if e.get("type") == "reserved_symbols"],
    [(["MUUSDT"], {"MUUSDT": ["LONG"]})])
chk("D4 heartbeat 曝露保留清單", on["heartbeat"]["reserved_symbols"], ["MUUSDT"])
chk("D5 heartbeat 曝露方向", on["heartbeat"]["reserved_sides"], {"MUUSDT": ["LONG"]})

opp = e2e_reserved(signals=SHORT_SIG, reserve_untracked_symbols=True)
chk("D6 ★ 對側(SHORT)照常開倉,不被保留名單擋",
    any(e.get("type") == "open" for e in opp["events"]), True)
chk("D7 對側開倉的 positionSide 正確",
    [c[4] for c in opp["bx_calls"] if c[0] == "place_market"], ["SHORT"])
chk("D8 對側沒有任何 skip", [e.get("reason") for e in opp["events"] if e.get("type") == "skip"], [])

off = e2e_reserved(reserve_untracked_symbols=False)
chk("D9 旗標 OFF → 同方向也照常開倉(證明 D2 非恆真)",
    any(e.get("type") == "open" for e in off["events"]), True)

explicit_l = trg.drive(
    mode="real", guards=dict(trg.RISK_OFF, reserved_symbols=["MUUSDT"]),
    signals=trg.LONG_SIG, bx=trg.FakeBx(balance=10000.0))
explicit_s = trg.drive(
    mode="real", guards=dict(trg.RISK_OFF, reserved_symbols=["MUUSDT"]),
    signals=SHORT_SIG, bx=trg.FakeBx(balance=10000.0))
chk("D10 明列保留 → LONG 擋",
    [e.get("reason") for e in explicit_l["events"] if e.get("type") == "skip"], ["reserved_side_both"])
chk("D11 明列保留 → SHORT 也擋(整個 symbol 不碰)",
    [e.get("reason") for e in explicit_s["events"] if e.get("type") == "skip"], ["reserved_side_both"])

held = trg.drive(
    mode="real", guards=dict(trg.RISK_OFF, reserved_symbols=["MUUSDT"]),
    seed_state={"start_equity": 1000.0, "equity": 1000.0,
                "pos": {"A": trg.held_pos(entry_bar=trg.LAST_BAR - 100 * trg.BAR_MS)}, "stats": {}},
    bx=trg.FakeBx(pos_amt={("MUUSDT", "LONG"): 40.0}))
chk("D12 保留 symbol 的既有部位仍會出場(時間停損)",
    [e.get("reason") for e in held["events"] if e.get("type") == "close"], ["time_stop"])


BOT_DAY_LOSS = {"key": DAY, "realized": -10.0, "unreal_open": 0.0}


def e2e_botks(limit, marks=None, marks_err=None, signals=None):
    return trg.drive(
        mode="real",
        guards=dict(trg.RISK_OFF, bot_daily_loss_limit_usdt=limit),
        specs=[trg.spec("A"), trg.spec("B", sym="BTCUSDT")],
        signals=signals or {"B": [(1, 1.0, trg.LAST_BAR)]},
        seed_state={"start_equity": 1000.0, "equity": 1000.0,
                    "pos": {"A": trg.held_pos()}, "stats": {}, "bot_day": dict(BOT_DAY_LOSS)},
        bx=trg.FakeBx(balance=10000.0, pos_amt={("MUUSDT", "LONG"): 40.0},
                      marks=marks if marks is not None else {"MUUSDT": 100.0, "BTCUSDT": 60000.0},
                      marks_err=marks_err))


trip = e2e_botks(5.0)
chk("E1 斷路事件發出", len([e for e in trip["events"] if e.get("type") == "bot_kill_switch"]), 1)
chk("E2 事件帶 bot 當日損益",
    [e.get("bot_day_pnl_usdt") for e in trip["events"] if e.get("type") == "bot_kill_switch"], [-10.0])
chk("E3 新倉被擋(reason=bot_daily_loss)",
    [e.get("reason") for e in trip["events"] if e.get("type") == "blocked"], ["bot_daily_loss"])
chk("E4 沒有開倉", any(e.get("type") == "open" for e in trip["events"]), False)
chk("E5 heartbeat 曝露 bot_kill_switch_tripped", trip["heartbeat"]["bot_kill_switch_tripped"], True)
chk("E6 heartbeat 曝露 bot_day_pnl_usdt", trip["heartbeat"]["bot_day_pnl_usdt"], -10.0)

ok = e2e_botks(50.0)
chk("E7 未達門檻 → 不斷路(證明 E1 非恆真)",
    any(e.get("type") == "bot_kill_switch" for e in ok["events"]), False)
chk("E8 未達門檻 → 照常開倉", any(e.get("type") == "open" for e in ok["events"]), True)

zero = e2e_botks(0.0)
chk("E9 limit=0 → 不呼叫 premiumIndex(零權重)",
    any(c[0] == "mark_prices" for c in zero["bx_calls"]), False)
chk("E10 limit=0 → heartbeat bot_day_pnl_usdt=None", zero["heartbeat"]["bot_day_pnl_usdt"], None)
chk("E11 limit=0 → 照常開倉", any(e.get("type") == "open" for e in zero["events"]), True)

missing = e2e_botks(5.0, marks={"BTCUSDT": 60000.0})
chk("E12 mark 缺漏 → 本輪不判定(不誤觸)",
    any(e.get("type") == "bot_kill_switch" for e in missing["events"]), False)
chk("E13 mark 缺漏 → 大聲 emit",
    [e.get("symbols") for e in missing["events"] if e.get("type") == "bot_ks_marks_missing"], [["MUUSDT"]])
chk("E14 mark 缺漏 → 不阻擋進場(未判定 ≠ 斷路)",
    any(e.get("type") == "open" for e in missing["events"]), True)

err = e2e_botks(5.0, marks_err="HTTP 500 -> premiumIndex")
chk("E15 mark 讀取失敗 → emit err、不判定",
    (any(e.get("type") == "bot_ks_marks_err" for e in err["events"]),
     any(e.get("type") == "bot_kill_switch" for e in err["events"])), (True, False))

roll = trg.drive(
    mode="real", guards=dict(trg.RISK_OFF, bot_daily_loss_limit_usdt=5.0),
    seed_state={"start_equity": 1000.0, "equity": 1000.0, "pos": {"A": trg.held_pos()}, "stats": {},
                "bot_day": {"key": "2000-01-01", "realized": -999.0, "unreal_open": 0.0}},
    bx=trg.FakeBx(pos_amt={("MUUSDT", "LONG"): 40.0}, marks={"MUUSDT": 99.0}))
chk("E16 UTC 日切換 → 重設基準,不帶入昨日虧損",
    any(e.get("type") == "bot_kill_switch" for e in roll["events"]), False)
chk("E17 日切換發出 rollover 事件",
    [e.get("day") for e in roll["events"] if e.get("type") == "bot_day_rollover"], [DAY])
chk("E18 rollover 後 realized 歸零", roll["state"]["bot_day"]["realized"], 0.0)
chk("E19 rollover 的 unreal_open = 當下未實現(-40)", roll["state"]["bot_day"]["unreal_open"], -40.0)
chk("E19b legacy rollover 不寫 equity_open(state 位元同 DD-17 前)",
    "equity_open" in roll["state"]["bot_day"], False)
chk("E19c legacy rollover 事件無 equity_open 欄位",
    ["equity_open" in e for e in roll["events"] if e.get("type") == "bot_day_rollover"], [False])

chk("E20 DEFAULTS 皆 default-safe",
    (G.DEFAULTS["bot_daily_loss_limit_usdt"], G.DEFAULTS["reserved_symbols"],
     G.DEFAULTS["reserve_untracked_symbols"]), (0.0, [], False))


def e2e_botks_pct(pct, usdt=0.0, bot_day=None, seed_eq=1000.0, bx_eq=1000.0, **bx_kw):
    return trg.drive(
        mode="real",
        guards=dict(trg.RISK_OFF, bot_daily_loss_limit_pct=pct, bot_daily_loss_limit_usdt=usdt),
        specs=[trg.spec("A"), trg.spec("B", sym="BTCUSDT")],
        signals={"B": [(1, 1.0, trg.LAST_BAR)]},
        seed_state={"start_equity": seed_eq, "equity": seed_eq,
                    "pos": {"A": trg.held_pos()}, "stats": {},
                    "bot_day": dict(bot_day if bot_day is not None else BOT_DAY_LOSS)},
        bx=trg.FakeBx(equity=bx_eq, balance=10000.0, pos_amt={("MUUSDT", "LONG"): 40.0},
                      marks={"MUUSDT": 100.0, "BTCUSDT": 60000.0}, **bx_kw))


ptrip = e2e_botks_pct(1.0)
chk("F1 pct 模式斷路(1%×1000=10,pnl=-10)",
    len([e for e in ptrip["events"] if e.get("type") == "bot_kill_switch"]), 1)
chk("F2 事件帶 limit_source=pct + 換算後門檻",
    [(e.get("limit_source"), e.get("limit_usdt")) for e in ptrip["events"]
     if e.get("type") == "bot_kill_switch"], [("pct", 10.0)])
chk("F3 heartbeat 曝露有效門檻(pct 換算後)", ptrip["heartbeat"]["bot_day_limit_usdt"], 10.0)
chk("F4 基準補快照(backfill)事件 src=api",
    [(e.get("equity_open"), e.get("src")) for e in ptrip["events"]
     if e.get("type") == "bot_day_equity_backfill"], [(1000.0, "api")])

pwin = e2e_botks_pct(6.0, usdt=5.0)
chk("F5 ★ pct 蓋掉殘留 usdt:usdt=5 會斷、pct=60 不斷 → 實際不斷",
    any(e.get("type") == "bot_kill_switch" for e in pwin["events"]), False)
chk("F6 pct 未觸發 → 照常開倉", any(e.get("type") == "open" for e in pwin["events"]), True)

pacc = trg.drive(
    mode="real", guards=dict(trg.RISK_OFF, bot_daily_loss_limit_pct=6.0),
    seed_state={"start_equity": 1000.0, "equity": 1000.0,
                "pos": {"A": trg.held_pos(entry_bar=trg.LAST_BAR - 100 * trg.BAR_MS)}, "stats": {},
                "bot_day": {"key": DAY, "realized": 0.0, "unreal_open": 0.0}},
    bx=trg.FakeBx(equity=1000.0, pos_amt={("MUUSDT", "LONG"): 40.0},
                  marks={"MUUSDT": 100.0}))
_pacc_pnls = [(e.get("pnl") if e.get("pnl_actual") else e.get("pnl_est"))
              for e in pacc["events"] if e.get("type") == "close"]
chk("F7 pct-only 有平倉發生(前提)", len(_pacc_pnls), 1)
chk("F8 ★ pct-only 平倉 pnl 進 bot_day.realized(修正前恆 0)",
    round(pacc["state"]["bot_day"]["realized"], 6),
    round(_pacc_pnls[0] if _pacc_pnls else float("nan"), 6))
chk("F8b 該平倉 pnl 非零(F8 非空證)", (_pacc_pnls or [0])[0] != 0, True)

proll = e2e_botks_pct(6.0, bot_day={"key": "2000-01-01", "realized": -999.0, "unreal_open": 0.0})
chk("F9 pct rollover 寫入 equity_open(api)",
    (proll["state"]["bot_day"].get("equity_open"), proll["state"]["bot_day"].get("equity_open_src")),
    (1000.0, "api"))
chk("F10 pct rollover 事件帶 equity_open + src",
    [(e.get("equity_open"), e.get("src")) for e in proll["events"] if e.get("type") == "bot_day_rollover"],
    [(1000.0, "api")])

pup = e2e_botks_pct(6.0, bot_day={"key": DAY, "realized": 0.0, "unreal_open": 0.0,
                                  "equity_open": 19.85, "equity_open_src": "state"})
chk("F11 stale state 基準 → API 升級",
    (pup["state"]["bot_day"]["equity_open"], pup["state"]["bot_day"]["equity_open_src"]),
    (1000.0, "api"))
chk("F12 升級事件發出",
    [e.get("equity_open") for e in pup["events"] if e.get("type") == "bot_day_equity_upgrade"], [1000.0])

plock = e2e_botks_pct(6.0, bot_day={"key": DAY, "realized": -2.0, "unreal_open": 0.0,
                                    "equity_open": 19.85, "equity_open_src": "state"})
chk("F13 已有平倉 → 基準鎖定不升級",
    (plock["state"]["bot_day"]["equity_open"], any(e.get("type") == "bot_day_equity_upgrade"
                                                   for e in plock["events"])), (19.85, False))

pnb = e2e_botks_pct(6.0, seed_eq=0.0, equity_raises=99,
                    bot_day={"key": DAY, "realized": -999.0, "unreal_open": 0.0})
chk("F14 基準不可用 → emit bot_ks_no_base、不誤觸",
    (any(e.get("type") == "bot_ks_no_base" for e in pnb["events"]),
     any(e.get("type") == "bot_kill_switch" for e in pnb["events"])), (True, False))
chk("F15 基準不可用 → 不擋進場(與 E14 mark 缺漏同語意)",
    any(e.get("type") == "open" for e in pnb["events"]), True)


_orig = G.reserved_entry_block
try:
    G.reserved_entry_block = lambda sym, d, hedge, sides: (False, None)
    neutered = e2e_reserved(reserve_untracked_symbols=True)
    opened = any(e.get("type") == "open" for e in neutered["events"])
finally:
    G.reserved_entry_block = _orig
chk("NEG1 癱瘓進場閘 → 同方向又會被開倉(證明 D2 非恆真)", opened, True)

_orig2 = G.bot_kill_switch_state
try:
    G.bot_kill_switch_state = lambda bd, u, lim: (False, 0.0)
    neutered2 = e2e_botks(5.0)
    still = any(e.get("type") == "bot_kill_switch" for e in neutered2["events"])
finally:
    G.bot_kill_switch_state = _orig2
chk("NEG2 癱瘓 bot 斷路判定 → 不再斷路(證明 E1 由它造成)", still, False)

npass = sum(1 for *_x, ok_ in CASES if ok_)
for label, got, exp, ok_ in CASES:
    print(f"  [{'PASS' if ok_ else 'FAIL'}] {label}" + ("" if ok_ else f"\n         got={got!r}\n         exp={exp!r}"))
print(f"reserved_bot_ks selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
