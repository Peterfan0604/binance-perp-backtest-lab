# -*- coding: utf-8 -*-
import json, os, sys, tempfile
from datetime import datetime, timezone
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pt_guards as G

CASES = []
def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))

chk("timeout→AMBIGUOUS",      G.classify_order_error("The read operation timed out"), "AMBIGUOUS")
chk("URLError→AMBIGUOUS",     G.classify_order_error("URLError(<urlopen error ...>)"), "AMBIGUOUS")
chk("ConnReset→AMBIGUOUS",    G.classify_order_error("ConnectionResetError(104)"), "AMBIGUOUS")
chk("HTTP500→AMBIGUOUS",      G.classify_order_error("HTTP 500 POST /fapi/v1/order -> {}"), "AMBIGUOUS")
chk("HTTP503→AMBIGUOUS",      G.classify_order_error("HTTP 503 POST -> Service Unavailable"), "AMBIGUOUS")
chk("HTTP429→TRANSIENT",      G.classify_order_error("HTTP 429 POST -> rate limit"), "TRANSIENT")
chk("-1003→TRANSIENT",        G.classify_order_error('HTTP 418 -> {"code":-1003}'), "TRANSIENT")
chk("-2010→HARD",             G.classify_order_error('HTTP 400 -> {"code":-2010,"msg":"insufficient"}'), "HARD")
chk("-4061→HARD",             G.classify_order_error('HTTP 400 -> {"code":-4061}'), "HARD")

a1 = G.make_client_id("RSI2_MUUSDT_15m", 1751500800000, "en")
a2 = G.make_client_id("RSI2_MUUSDT_15m", 1751500800000, "en")
a3 = G.make_client_id("RSI2_MUUSDT_15m", 1751500800000, "sl")
b1 = G.make_client_id("EMA_CROSS_TSMUSDT_1h", 1751500800000, "en")
chk("cid deterministic", a1 == a2, True)
chk("cid kind-distinct", a1 != a3, True)
chk("cid lane-distinct", a1 != b1, True)
chk("cid len<=32", len(a1) <= 32, True)
chk("cid charset", all(c.isalnum() or c in "-_" for c in a1), True)

CFG_ON = dict(G.DEFAULTS, pretrade_risk=True, max_total_notional_pct=100.0,
              max_symbol_notional_pct=30.0, max_position_leverage=5.0, daily_loss_limit_pct=5.0)
POS = {"L1": {"symbol": "MUUSDT", "notional": 4000.0}, "L2": {"symbol": "TSMUSDT", "notional": 3000.0}}
chk("off→allow",        G.pre_trade_check(10000, POS, "AVGOUSDT", 99999, G.DEFAULTS, -99), (True, "pretrade_risk_off"))
chk("ok→allow",         G.pre_trade_check(10000, POS, "AVGOUSDT", 1000, CFG_ON, 0.0), (True, "ok"))
chk("total cap",        G.pre_trade_check(10000, POS, "AVGOUSDT", 3500, CFG_ON, 0.0), (False, "max_total_notional_pct"))
chk("symbol cap",       G.pre_trade_check(10000, {"L1": {"symbol": "AVGOUSDT", "notional": 2500.0}}, "AVGOUSDT", 900, CFG_ON, 0.0), (False, "max_symbol_notional_pct"))
chk("pos lev cap",      G.pre_trade_check(10000, {}, "AVGOUSDT", 60000, CFG_ON, 0.0), (False, "max_total_notional_pct"))
chk("pos lev cap2",     G.pre_trade_check(100000, {}, "AVGOUSDT", 28000*36, CFG_ON, 0.0)[0], False)
chk("killswitch",       G.pre_trade_check(10000, {}, "AVGOUSDT", 100, CFG_ON, -5.0), (False, "kill_switch_daily_loss"))
chk("eq<=0 failclosed", G.pre_trade_check(0, {}, "AVGOUSDT", 100, CFG_ON, 0.0), (False, "equity_unreadable_fail_closed"))

ks_cfg = dict(G.DEFAULTS, pretrade_risk=True, daily_loss_limit_pct=5.0)
_t, _p = G.kill_switch_state(10000, 9600, ks_cfg)
chk("ks not tripped",   (_t, round(_p, 6)), (False, -4.0))
chk("ks tripped",       G.kill_switch_state(10000, 9500, ks_cfg)[0], True)
chk("ks off-flag",      G.kill_switch_state(10000, 9000, G.DEFAULTS)[0], False)
chk("ks no-baseline",   G.kill_switch_state(0, 9000, ks_cfg), (False, 0.0))

chk("dd17 pct 生效(6% × 10000 = 600)",
    G.resolve_bot_daily_limit({"bot_daily_loss_limit_pct": 6.0}, 10000.0), (600.0, "pct"))
chk("dd17 pct 蓋掉殘留 usdt(入金 10000 設 6%,舊 usdt=7 不得先斷)",
    G.resolve_bot_daily_limit({"bot_daily_loss_limit_pct": 6.0, "bot_daily_loss_limit_usdt": 7.0}, 10000.0),
    (600.0, "pct"))
chk("dd17 pct 已設但無基準→本輪不判定(勿退回 usdt)",
    G.resolve_bot_daily_limit({"bot_daily_loss_limit_pct": 6.0, "bot_daily_loss_limit_usdt": 7.0}, None),
    (0.0, "pct_no_base"))
chk("dd17 基準=0 同無基準",
    G.resolve_bot_daily_limit({"bot_daily_loss_limit_pct": 6.0}, 0.0), (0.0, "pct_no_base"))
chk("dd17 pct=0→退回 usdt 舊行為",
    G.resolve_bot_daily_limit({"bot_daily_loss_limit_usdt": 7.0}, 10000.0), (7.0, "usdt"))
chk("dd17 兩鍵皆 0→off",
    G.resolve_bot_daily_limit({}, 100.0), (0.0, "off"))
chk("dd17 垃圾值→off(不炸)",
    G.resolve_bot_daily_limit({"bot_daily_loss_limit_pct": "x", "bot_daily_loss_limit_usdt": None}, 100.0),
    (0.0, "off"))
chk("dd17 enabled_flags pct 顯示",
    G.enabled_flags(dict(G.DEFAULTS, bot_daily_loss_limit_pct=6.0)), ["bot_daily_loss_limit_pct=6.0%"])
chk("dd17 enabled_flags pct 蓋 usdt 註記",
    G.enabled_flags(dict(G.DEFAULTS, bot_daily_loss_limit_pct=6.0, bot_daily_loss_limit_usdt=7.0)),
    ["bot_daily_loss_limit_pct=6.0%(取代usdt)"])
chk("dd17 enabled_flags usdt-only 沿用舊字串",
    G.enabled_flags(dict(G.DEFAULTS, bot_daily_loss_limit_usdt=7.0)), ["bot_daily_loss_limit_usdt=7.0"])
chk("dd17 enabled_flags 負 pct 不顯示為啟用",
    G.enabled_flags(dict(G.DEFAULTS, bot_daily_loss_limit_pct=-6.0)), [])

LQ = dict(G.DEFAULTS, liq_guard=True, liq_buffer_mult=2.0, liq_mmr_est=0.005)
chk("liq ok",   G.liq_check(100.0, 98.0, 10000, 50000, LQ)[0], True)
chk("liq block", G.liq_check(100.0, 98.0, 10000, 400000, LQ)[0], False)
chk("liq off",  G.liq_check(100.0, 98.0, 1, 10**9, G.DEFAULTS)[0], True)
chk("liq bad-entry failclosed", G.liq_check(0, 98.0, 10000, 1000, LQ)[0], False)
chk("est 0 on bad", G.est_liq_distance_pct(0, 100), 0.0)

WK = dict(G.DEFAULTS, weekend_no_new=True)
chk("fri19 ok",  G.weekend_block(datetime(2026, 7, 3, 19, 0, tzinfo=timezone.utc), WK), False)
chk("fri20 blk", G.weekend_block(datetime(2026, 7, 3, 20, 0, tzinfo=timezone.utc), WK), True)
chk("sat blk",   G.weekend_block(datetime(2026, 7, 4, 3, 0, tzinfo=timezone.utc), WK), True)
chk("mon ok",    G.weekend_block(datetime(2026, 7, 6, 0, 0, tzinfo=timezone.utc), WK), False)
chk("wk off",    G.weekend_block(datetime(2026, 7, 4, 3, 0, tzinfo=timezone.utc), G.DEFAULTS), False)

HOL = dict(G.DEFAULTS, us_holiday_no_new=True)
chk("hol july4-observed blk", G.us_holiday_block(datetime(2026, 7, 3, 12, 0, tzinfo=timezone.utc), HOL), True)
chk("hol thanksgiving blk",   G.us_holiday_block(datetime(2026, 11, 26, 15, 0, tzinfo=timezone.utc), HOL), True)
chk("hol goodfri-2027 blk",   G.us_holiday_block(datetime(2027, 3, 26, 10, 0, tzinfo=timezone.utc), HOL), True)
chk("hol normal-day ok",      G.us_holiday_block(datetime(2026, 7, 7, 12, 0, tzinfo=timezone.utc), HOL), False)
chk("hol eve-carry blk",      G.us_holiday_block(datetime(2026, 11, 25, 20, 0, tzinfo=timezone.utc), HOL), True)
chk("hol eve pre-20 ok",      G.us_holiday_block(datetime(2026, 11, 25, 19, 0, tzinfo=timezone.utc), HOL), False)
chk("hol off-flag ok",        G.us_holiday_block(datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc), G.DEFAULTS), False)
chk("hol cal fresh 2026",     G.us_holiday_calendar_stale(datetime(2026, 6, 1, tzinfo=timezone.utc), HOL), False)
chk("hol cal stale 2030",     G.us_holiday_calendar_stale(datetime(2030, 6, 1, tzinfo=timezone.utc), HOL), True)
chk("hol cal stale-but-off",  G.us_holiday_calendar_stale(datetime(2030, 6, 1, tzinfo=timezone.utc), G.DEFAULTS), False)

WKID = {"RSI2_BTCUSDT_1d_WKND", "ROC_MOM_ETHUSDT_1d_WKND"}
GH = dict(G.DEFAULTS, weekend_no_new=True, us_holiday_no_new=True)
_sat = datetime(2026, 7, 4, 12, 0, tzinfo=timezone.utc)
_sun = datetime(2026, 7, 5, 12, 0, tzinfo=timezone.utc)
_mon = datetime(2026, 7, 6, 12, 0, tzinfo=timezone.utc)
_hol = datetime(2026, 11, 26, 15, 0, tzinfo=timezone.utc)
_tue = datetime(2026, 7, 7, 12, 0, tzinfo=timezone.utc)
chk("wknd-lane sat -> trade",      G.weekend_holiday_entry_skip("RSI2_BTCUSDT_1d_WKND", WKID, _sat, GH), None)
chk("wknd-lane sun -> trade",      G.weekend_holiday_entry_skip("ROC_MOM_ETHUSDT_1d_WKND", WKID, _sun, GH), None)
chk("wknd-lane mon -> weekday",    G.weekend_holiday_entry_skip("RSI2_BTCUSDT_1d_WKND", WKID, _mon, GH), "weekend_lane_weekday_no_entry")
chk("stock-lane sat -> block",     G.weekend_holiday_entry_skip("BBANDS_SOXLUSDT_1h", WKID, _sat, GH), "weekend_no_new")
chk("stock-lane holiday -> block", G.weekend_holiday_entry_skip("BBANDS_SOXLUSDT_1h", WKID, _hol, GH), "us_holiday_no_new")
chk("stock-lane normal -> trade",  G.weekend_holiday_entry_skip("BBANDS_SOXLUSDT_1h", WKID, _tue, GH), None)
chk("stock-lane sat guards-off",   G.weekend_holiday_entry_skip("BBANDS_SOXLUSDT_1h", set(), _sat, G.DEFAULTS), None)

stt = {"laneA": {"symbol": "MUUSDT", "ps": "LONG", "qty": 10.0},
       "laneA_lastbar": 123, "laneB": {"symbol": "TSMUSDT", "ps": "SHORT", "qty": 5.0}}
exch = [{"symbol": "MUUSDT", "positionSide": "LONG", "positionAmt": "10.0"},
        {"symbol": "AVGOUSDT", "positionSide": "SHORT", "positionAmt": "-3.0"}]
algos = {"METAUSDT": [{"algoId": 77, "positionSide": "LONG"}],
         "MUUSDT": [{"algoId": 88, "positionSide": "LONG"}]}
r = G.reconcile_positions(stt, exch, algos)
chk("recon untracked", [u["symbol"] for u in r["untracked_positions"]], ["AVGOUSDT"])
chk("recon orphan",    [o["algoId"] for o in r["orphan_algos"]], [77])
chk("recon TSM missing on exch != mismatch", r["qty_mismatch"], [])
chk("recon not clean", r["clean"], False)
r2 = G.reconcile_positions(stt, [{"symbol": "MUUSDT", "positionSide": "LONG", "positionAmt": "10.0"}], {})
chk("recon clean", r2["clean"], True)
r3 = G.reconcile_positions(stt, [{"symbol": "MUUSDT", "positionSide": "LONG", "positionAmt": "7.0"}], {})
chk("recon qty mismatch", len(r3["qty_mismatch"]), 1)

chk("clock ok",   G.clock_decision(400), "OK")
chk("clock warn", G.clock_decision(-1500), "WARN")
chk("clock hard", G.clock_decision(6000), "HARD")
chk("rotate off", G.should_rotate(10**9, 0), False)
chk("rotate no",  G.should_rotate(5*1024*1024 - 1, 5), False)
chk("rotate yes", G.should_rotate(5*1024*1024, 5), True)
m = G.mask_close_push("MUUSDT", "LONG", "stop", -12.3, 1230.0, -0.5, True)
chk("mask hides absolutes", ("12.3" not in m) and ("帳戶總權益" not in m) and ("-1.00%" in m), True)
chk("mask off→None", G.mask_close_push("M", "L", "s", 1, 1, 1, False), None)

tmp = tempfile.mkdtemp()
p_ok = os.path.join(tmp, "g1.json"); json.dump({"pretrade_risk": True, "max_total_notional_pct": 50}, open(p_ok, "w"))
p_bad = os.path.join(tmp, "g2.json"); open(p_bad, "w").write("{not json")
p_unk = os.path.join(tmp, "g3.json"); json.dump({"pretrade_risk": True, "no_such_flag": 1, "liq_guard": "yes"}, open(p_unk, "w"))
c1, w1 = G.load_guards(p_ok)
chk("load ok flag", (c1["pretrade_risk"], c1["max_total_notional_pct"]), (True, 50.0))
c2, w2 = G.load_guards(p_bad)
chk("load corrupt→all-OFF", (c2 == G.DEFAULTS, len(w2) == 1), (True, True))
c3, w3 = G.load_guards(p_unk)
chk("load unknown+type-warn", (c3["pretrade_risk"], c3["liq_guard"], len(w3)), (True, False, 2))
c4, w4 = G.load_guards(os.path.join(tmp, "absent.json"))
chk("load absent→all-OFF-nowarn", (c4 == G.DEFAULTS, w4), (True, []))
chk("enabled_flags", G.enabled_flags(dict(G.DEFAULTS, liq_guard=True, log_rotate_mb=8)), ["liq_guard", "log_rotate_mb=8"])

chk("t2021 long not-through→PROCEED",  G.trail_replace_decision(1, 100.0, 101.0, "keep_old"), "PROCEED")
chk("t2021 long through+keep→SKIP",    G.trail_replace_decision(1, 100.0, 99.5, "keep_old"), "SKIP_KEEP_OLD")
chk("t2021 long through+close→CLOSE",  G.trail_replace_decision(1, 100.0, 99.5, "market_close"), "MARKET_CLOSE")
chk("t2021 long at-level=through",     G.trail_replace_decision(1, 100.0, 100.0, "keep_old"), "SKIP_KEEP_OLD")
chk("t2021 short not-through→PROCEED", G.trail_replace_decision(-1, 100.0, 99.0, "market_close"), "PROCEED")
chk("t2021 short through+close→CLOSE", G.trail_replace_decision(-1, 100.0, 100.5, "market_close"), "MARKET_CLOSE")
chk("t2021 px None→PROCEED failsafe",  G.trail_replace_decision(1, 100.0, None, "market_close"), "PROCEED")
chk("t2021 px 0→PROCEED failsafe",     G.trail_replace_decision(1, 100.0, 0.0, "market_close"), "PROCEED")
p_pol = os.path.join(tmp, "g4.json"); json.dump({"trail_2021_policy": "yolo"}, open(p_pol, "w"))
c5, w5 = G.load_guards(p_pol)
chk("load illegal policy→default+warn", (c5["trail_2021_policy"], len(w5)), ("keep_old", 1))
p_pol2 = os.path.join(tmp, "g5.json"); json.dump({"trail_2021_policy": "market_close"}, open(p_pol2, "w"))
c6, _ = G.load_guards(p_pol2)
chk("load legal policy", c6["trail_2021_policy"], "market_close")
p_neg = os.path.join(tmp, "g6.json")
json.dump({"bot_daily_loss_limit_pct": -6.0, "bot_daily_loss_limit_usdt": 7.0}, open(p_neg, "w"))
c7, w7 = G.load_guards(p_neg)
chk("dd17 load 負 pct→預設0+警告(usdt 合法保留)",
    (c7["bot_daily_loss_limit_pct"], c7["bot_daily_loss_limit_usdt"], len(w7)), (0.0, 7.0, 1))

neg = (G.classify_order_error("The read operation timed out") != "TRANSIENT")

npass = sum(1 for *_x, ok in CASES if ok)
print(f"pt_guards 測試(決策表+失敗注入 {len(CASES)} + 負控 1)")
for label, got, exp, ok in CASES:
    if not ok:
        print(f"  [FAIL] {label}: got={got!r} exp={exp!r}")
print(f"  [{'PASS' if neg else 'FAIL'}] neg-control(timeout 期望翻 TRANSIENT 必不等)")
total, allok = len(CASES) + 1, (npass == len(CASES)) and neg
print(f"pt_guards selftest: {npass + (1 if neg else 0)}/{total} 通過")
print("  結論:", "OK [OK]" if allok else "FAILED [X]")
sys.exit(0 if allok else 1)
