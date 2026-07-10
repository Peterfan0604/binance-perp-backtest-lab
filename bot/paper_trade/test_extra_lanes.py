# -*- coding: utf-8 -*-
import json
import os
import sys
import tempfile

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import live_trader as lt
import pt_guards as G
import qr_core
import test_run_golden as trg

CASES = []


def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))


EXTRA = os.path.join(HERE, "extra_lanes.json")
EXPECT_IDS = ["ROC_MOM_MUUSDT_1d", "WICK_RSI_COINUSDT_1d", "EMA_CROSS_ORCLUSDT_1d",
              "ROC_MOM_ORCLUSDT_1d", "FUNDING_TREND_PAYPUSDT_1d"]

chk("A1 DEFAULTS 為 OFF(default-safe)", G.DEFAULTS["extra_lanes"], False)
chk("A2 extra_lanes.json 存在", os.path.exists(EXTRA), True)

specs, warns = G.load_extra_lane_specs(EXTRA, assert_spec_keys=qr_core.assert_spec_keys)
chk("A3 載入 5 條、無警告", (len(specs), warns), (5, []))
chk("A4 lane id 正確", [s["id"] for s in specs], EXPECT_IDS)
chk("A5 全部 1d", sorted({s["timeframe"] for s in specs}), ["1d"])
chk("A6 全部 side=both", sorted({s["side"] for s in specs}), ["both"])
chk("A7 risk_pct 全為 0.0025(Champion 的 1/4)", sorted({s["risk_pct"] for s in specs}), [0.0025])

for s in specs:
    ep = qr_core.exit_params(s)
    if s["exit_mode"] == "fixed":
        chk(f"A8 {s['id']} fixed → be/trail_k = 0", (ep["be_trigger"], ep["trail_k"]), (0.0, 0.0))
    else:
        chk(f"A8 {s['id']} trail → trail_k=3.0 / be=1.0", (ep["be_trigger"], ep["trail_k"]), (1.0, 3.0))

chk("A9 出場模式實盤皆可重現", all(qr_core.exit_live_executable(s) for s in specs), True)
chk("A10 funding 家族被正確辨識(需 attach funding 欄)",
    [s["id"] for s in specs if qr_core.funding_required(s)], ["FUNDING_TREND_PAYPUSDT_1d"])
chk("A11 ema_cross 用 CSV 的 fast=10(非截圖上的 5)",
    [s["params"] for s in specs if s["id"] == "EMA_CROSS_ORCLUSDT_1d"], [{"fast": 10, "slow": 100}])
chk("A12 INVALID 警訊被寫進 spec.source(永不遺失)",
    all("validation_status=INVALID" in s["source"] for s in specs), True)

chk("B1 缺檔 → ([], []) 不告警", G.load_extra_lane_specs(os.path.join(HERE, "__nope__.json")), ([], []))

tmpd = tempfile.mkdtemp()
bad = os.path.join(tmpd, "extra_lanes.json")
open(bad, "w", encoding="utf-8").write("{ not json")
_s, _w = G.load_extra_lane_specs(bad)
chk("B2 壞 JSON → 整批不載入 + 告警", (_s, len(_w)), ([], 1))
chk("B3 告警指名 extra_lanes.json", "extra_lanes.json" in _w[0], True)

json.dump({"portfolio": {"not": "a list"}}, open(bad, "w", encoding="utf-8"))
_s, _w = G.load_extra_lane_specs(bad)
chk("B4 結構非 list → 不載入", (_s, len(_w)), ([], 1))

json.dump({"portfolio": [dict(specs[0], atr_mul=9.9)]}, open(bad, "w", encoding="utf-8"))
_s, _w = G.load_extra_lane_specs(bad, assert_spec_keys=qr_core.assert_spec_keys)
chk("B5 未知鍵(atr_mul 打錯字)→ 整批不載入(不是只跳過那條)", (_s, len(_w)), ([], 1))

json.dump({"portfolio": [{"id": "_readme", "strategy": "x"}, specs[0]]}, open(bad, "w", encoding="utf-8"))
_s, _w = G.load_extra_lane_specs(bad, assert_spec_keys=qr_core.assert_spec_keys)
chk("B6 `_` 開頭的 id 被跳過", [s["id"] for s in _s], [specs[0]["id"]])


BASE = [trg.spec("RSI2_MUUSDT_15m")]


def wire(cfg):
    _orig = G.load_guards
    try:
        G.load_guards = lambda path: (dict(G.DEFAULTS, **cfg), [])
        base = list(BASE)
        out_specs, guards, gw, wk_ids = lt._load_config_and_lanes(base)
        return out_specs, wk_ids, base
    finally:
        G.load_guards = _orig


off_specs, off_wk, base_off = wire({})
chk("C1 旗標 OFF → 不載入(specs 不變)", [s["id"] for s in off_specs], ["RSI2_MUUSDT_15m"])
chk("C2 旗標 OFF → 未變動呼叫端傳入的 list", len(base_off), 1)

on_specs, on_wk, base_on = wire({"extra_lanes": True})
chk("C3 旗標 ON → 追加 5 條", len(on_specs), 6)
chk("C4 追加的正是那 5 條", [s["id"] for s in on_specs[1:]], EXPECT_IDS)
chk("C5 ★ 不是週末 lane(不進 weekend_lane_ids)→ 照常受 weekend/holiday 守門", on_wk, set())
chk("C6 未變動呼叫端傳入的 list(additive,不 in-place)", len(base_on), 1)

dup_base = [trg.spec("ROC_MOM_MUUSDT_1d")]
_orig = G.load_guards
try:
    G.load_guards = lambda path: (dict(G.DEFAULTS, extra_lanes=True), [])
    dup_out, _g, _gw, _wk = lt._load_config_and_lanes(list(dup_base))
finally:
    G.load_guards = _orig
chk("C7 id 撞現役 lane → 跳過該條(不覆蓋)", len(dup_out), 5)
chk("C8 撞名者保留現役版本(risk_pct=0.01,非 0.0025)",
    [s["risk_pct"] for s in dup_out if s["id"] == "ROC_MOM_MUUSDT_1d"], [0.01])


e2e = trg.drive(guards={"extra_lanes": True}, specs=[trg.spec("A")])
lanes = set(e2e["heartbeat"]["lanes"])
chk("D1 e2e ON → MUUSDT 的 1d extra lane 進入評估", "ROC_MOM_MUUSDT_1d" in lanes, True)
chk("D2 e2e ON → 不在交易所清單的 symbol 被剔除(COIN/ORCL/PAYP)",
    {"WICK_RSI_COINUSDT_1d", "EMA_CROSS_ORCLUSDT_1d", "FUNDING_TREND_PAYPUSDT_1d"} & lanes, set())

e2e_off = trg.drive(guards={}, specs=[trg.spec("A")])
chk("D3 e2e OFF → 完全不載入(證明 D1 非恆真)",
    "ROC_MOM_MUUSDT_1d" in set(e2e_off["heartbeat"]["lanes"]), False)


_orig = G.load_extra_lane_specs
try:
    G.load_extra_lane_specs = lambda p, assert_spec_keys=None: ([], [])
    neut, _, _ = wire({"extra_lanes": True})
    still = len(neut)
finally:
    G.load_extra_lane_specs = _orig
chk("NEG 癱瘓載入器 → 不再追加(證明 C3 由它造成)", still, 1)

npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"\n         got={got!r}\n         exp={exp!r}"))
print(f"extra_lanes selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
