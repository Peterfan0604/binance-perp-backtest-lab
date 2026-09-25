# -*- coding: utf-8 -*-
import copy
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


def sp(sid, sym="MUUSDT", risk=0.01):
    return trg.spec(sid, sym=sym, risk=risk)


CHAMP = sp("SUPERTREND_SNDKUSDT_1h", sym="SNDKUSDT", risk=0.01)
DUP_UP = sp("SUPERTREND_SNDKUSDT_1H", sym="SNDKUSDT", risk=0.0025)
DUP_EXACT = sp("SUPERTREND_SNDKUSDT_1h", sym="SNDKUSDT", risk=0.0025)
NEW1 = sp("ROC_MOM_SNDKUSDT_15m", sym="SNDKUSDT", risk=0.0025)
NEW2 = sp("BBANDS_SOXLUSDT_15m", sym="SOXLUSDT", risk=0.0025)
EXP_WARN = ("[research_lanes] skip SUPERTREND_SNDKUSDT_1H: id 與現役 SUPERTREND_SNDKUSDT_1h "
            "大小寫不分相同(同 symbol 同策略雙載會互搶單)")

base = [CHAMP]
merged, added, warns = G.merge_additive_specs(base, [NEW1, NEW2], "research_lanes")
chk("P1 不同 id 正常追加、保序", [s["id"] for s in merged],
    ["SUPERTREND_SNDKUSDT_1h", "ROC_MOM_SNDKUSDT_15m", "BBANDS_SOXLUSDT_15m"])
chk("P1b added_ids 依序", added, ["ROC_MOM_SNDKUSDT_15m", "BBANDS_SOXLUSDT_15m"])
chk("P1c 無告警", warns, [])
chk("P1d 呼叫端 list 不被就地改動", [s["id"] for s in base], ["SUPERTREND_SNDKUSDT_1h"])

merged, added, warns = G.merge_additive_specs([CHAMP], [DUP_UP, NEW1], "research_lanes")
chk("P2 ★ 只差大小寫 → 跳過", [s["id"] for s in merged],
    ["SUPERTREND_SNDKUSDT_1h", "ROC_MOM_SNDKUSDT_15m"])
chk("P2b added 不含被跳過者", added, ["ROC_MOM_SNDKUSDT_15m"])
chk("P2c 告警文案(指名雙方 id)", warns, [EXP_WARN])
chk("P2d Champion 版本原封不動(risk_pct=0.01,非 0.0025)",
    [s["risk_pct"] for s in merged if s["id"].lower() == "supertrend_sndkusdt_1h"], [0.01])
chk("P2e Champion 是同一個物件(不是複製後被改)", merged[0] is CHAMP, True)

merged, added, warns = G.merge_additive_specs([CHAMP], [DUP_EXACT, NEW1], "extra_lanes")
chk("P3 精準撞名 → 跳過(舊行為)", [s["id"] for s in merged],
    ["SUPERTREND_SNDKUSDT_1h", "ROC_MOM_SNDKUSDT_15m"])
chk("P3b 精準撞名 → 靜默(舊行為:不是事故,不出聲)", warns, [])
chk("P3c Champion risk_pct 仍 0.01", merged[0]["risk_pct"], 0.01)

merged, added, warns = G.merge_additive_specs([sp("A")], [NEW1, sp("roc_mom_sndkusdt_15M", sym="SNDKUSDT")], "weekend_lanes")
chk("P4 批內兩條只差大小寫 → 第二條跳過", [s["id"] for s in merged], ["A", "ROC_MOM_SNDKUSDT_15m"])
chk("P4b 批內撞名也告警(tag 前綴正確)", len(warns) == 1 and warns[0].startswith("[weekend_lanes] skip roc_mom_sndkusdt_15M:"), True)

merged, added, warns = G.merge_additive_specs([], [NEW1], "extra_lanes")
chk("P5 現役為空 → 全部追加", ([s["id"] for s in merged], added, warns), (["ROC_MOM_SNDKUSDT_15m"], ["ROC_MOM_SNDKUSDT_15m"], []))
merged, added, warns = G.merge_additive_specs([CHAMP], [], "extra_lanes")
chk("P6 新批為空 → 現役原樣", ([s["id"] for s in merged], added, warns), (["SUPERTREND_SNDKUSDT_1h"], [], []))
merged, added, warns = G.merge_additive_specs([CHAMP], ["junk", None, {"strategy": "x"}], "extra_lanes")
chk("P7 非 dict 跳過;無 id 的 dict 照舊追加(舊行為:id=None 也進;交由下游 spec 驗證)",
    (len(merged), added), (2, [None]))
merged, added, warns = G.merge_additive_specs([CHAMP, NEW1], [DUP_UP, sp("Roc_Mom_SNDKUSDT_15M", sym="SNDKUSDT")], "research_lanes")
chk("P8 多個撞名各告警一筆", len(warns), 2)

def wire(cfg, mode="paper", base=None, loaders=None):
    loaders = loaders or {}
    saved = (G.load_guards, G.load_extra_lane_specs, G.load_research_lane_specs, G.load_weekend_lane_specs)
    try:
        G.load_guards = lambda path: (dict(G.DEFAULTS, **cfg), [])
        G.load_extra_lane_specs = lambda p, assert_spec_keys=None: (copy.deepcopy(loaders.get("extra", [])), [])
        G.load_research_lane_specs = lambda p, assert_spec_keys=None: (copy.deepcopy(loaders.get("research", [])), [])
        G.load_weekend_lane_specs = lambda p, assert_spec_keys=None: (copy.deepcopy(loaders.get("weekend", [])), [])
        base = list(base if base is not None else [CHAMP])
        out, guards, gw, wk = lt._load_config_and_lanes(base, mode=mode)
        return out, gw, wk, base
    finally:
        (G.load_guards, G.load_extra_lane_specs, G.load_research_lane_specs, G.load_weekend_lane_specs) = saved


out, gw, wk, base_in = wire({"research_lanes": True}, loaders={"research": [DUP_UP, NEW1]})
chk("W1 research:大小寫撞名跳過、其餘追加", [s["id"] for s in out],
    ["SUPERTREND_SNDKUSDT_1h", "ROC_MOM_SNDKUSDT_15m"])
chk("W1b guard_warns 帶那一筆(會由 _bootstrap emit guards_warn)", gw, [EXP_WARN])
chk("W1c 呼叫端 list 未變", len(base_in), 1)
chk("W1d 不是週末 lane", wk, set())

out, gw, wk, _ = wire({"extra_lanes": True}, loaders={"extra": [DUP_UP, NEW2]})
chk("W2 extra:同樣走大小寫不分", [s["id"] for s in out], ["SUPERTREND_SNDKUSDT_1h", "BBANDS_SOXLUSDT_15m"])
chk("W2b extra 告警 tag 正確", [w.split("]")[0] for w in gw], ["[extra_lanes"])

out, gw, wk, _ = wire({"weekend_crypto_lanes": True}, loaders={"weekend": [DUP_UP, NEW1]})
chk("W3 weekend:撞名跳過", [s["id"] for s in out], ["SUPERTREND_SNDKUSDT_1h", "ROC_MOM_SNDKUSDT_15m"])
chk("W3b ★ weekend_lane_ids 不含被跳過的 id(否則 Champion lane 會被套週末專用進場窗)",
    wk, {"ROC_MOM_SNDKUSDT_15m"})

out, gw, wk, _ = wire({"research_lanes": True, "weekend_crypto_lanes": True},
                      loaders={"research": [NEW1], "weekend": [sp("roc_mom_sndkusdt_15M", sym="SNDKUSDT")]})
chk("W4 跨來源撞名(research 已載 → weekend 的大小寫變體被擋)", [s["id"] for s in out],
    ["SUPERTREND_SNDKUSDT_1h", "ROC_MOM_SNDKUSDT_15m"])
chk("W4b weekend_lane_ids 為空(那條沒進)", wk, set())
chk("W4c 告警指名現役方為 research 那條", any("與現役 ROC_MOM_SNDKUSDT_15m" in w for w in gw), True)

out, gw, wk, _ = wire({}, loaders={"research": [DUP_UP, NEW1], "extra": [NEW2]})
chk("W5 旗標全 OFF → 完全不載入、不告警(default=舊行為)", ([s["id"] for s in out], gw), (["SUPERTREND_SNDKUSDT_1h"], []))

out, gw, wk, _ = wire({"research_lanes_paper": True}, mode="real", loaders={"research": [DUP_UP, NEW1]})
chk("W6 research_lanes_paper 在 real 模式不載入(既有語意不變)", [s["id"] for s in out], ["SUPERTREND_SNDKUSDT_1h"])

_saved_loader = G.load_research_lane_specs
try:
    G.load_research_lane_specs = lambda p, assert_spec_keys=None: (
        [sp("RSI2_MUUSDT_15M"), sp("RSI2_BTCUSDT_15m", sym="BTCUSDT")], [])
    e2e = trg.drive(guards=dict(trg.RISK_OFF, research_lanes=True), specs=[sp("RSI2_MUUSDT_15m")])
finally:
    G.load_research_lane_specs = _saved_loader
lanes = sorted(e2e["heartbeat"]["lanes"])
chk("E1 e2e:heartbeat 只剩一條 MUUSDT lane + 一條 BTC(大小寫變體沒進)", lanes, ["RSI2_BTCUSDT_15m", "RSI2_MUUSDT_15m"])
chk("E1b e2e:guards_warn 事件帶撞名告警",
    [e.get("warn") for e in e2e["events"] if e.get("type") == "guards_warn"],
    ["[research_lanes] skip RSI2_MUUSDT_15M: id 與現役 RSI2_MUUSDT_15m 大小寫不分相同(同 symbol 同策略雙載會互搶單)"])

def cleanup_run(seed_pos, research_specs, mode="real", pos_amt=None, ticks=1):
    _saved = G.load_research_lane_specs
    try:
        G.load_research_lane_specs = lambda p, assert_spec_keys=None: (copy.deepcopy(research_specs), [])
        seed = {"start_equity": 1000.0, "equity": 1000.0, "stats": {}, "pos": seed_pos}
        bx = trg.FakeBx(equity=1000.0, balance=1000.0, pos_amt=pos_amt or {}, marks={"MUUSDT": 100.0}) if mode == "real" else None
        return trg.drive(mode=mode, guards=dict(trg.RISK_OFF, research_lanes=True), specs=[sp("RSI2_MUUSDT_15m")],
                         seed_state=seed, bx=bx, ticks=ticks)
    finally:
        G.load_research_lane_specs = _saved


def cv_events(res):
    return [(e["action"], e["from"], e["to"]) for e in res["events"] if e.get("type") == "cleanup_case_variant"]


def closes(res):
    return [c for c in res["bx_calls"] if c[0] == "close_market"]


def open_keys(res):
    return sorted(k for k, v in res["state"]["pos"].items() if isinstance(v, dict))


VAR = [sp("RSI2_MUUSDT_15M")]
r = cleanup_run({"RSI2_MUUSDT_15M": trg.held_pos(sid="RSI2_MUUSDT_15M", qty=40.0)}, VAR, pos_amt={("MUUSDT", "LONG"): 40.0})
chk("C1 變體持倉、Champion 無倉 → 改鍵到 Champion", open_keys(r), ["RSI2_MUUSDT_15m"])
chk("C1b emit cleanup_case_variant action=adopted", cv_events(r), [("adopted", "RSI2_MUUSDT_15M", "RSI2_MUUSDT_15m")])
chk("C1c 零 close_market(不動交易所)", closes(r), [])
chk("C1d 改鍵後由 Champion 接手管理(仍持有 40)", r["state"]["pos"]["RSI2_MUUSDT_15m"]["qty"], 40.0)

r = cleanup_run({"RSI2_MUUSDT_15m": trg.held_pos(sid="RSI2_MUUSDT_15m", qty=40.0),
                 "RSI2_MUUSDT_15M": trg.held_pos(sid="RSI2_MUUSDT_15M", qty=40.0)}, VAR, pos_amt={("MUUSDT", "LONG"): 80.0})
chk("C2 ★ 兩者都持倉 → 保留變體、不自動平倉", open_keys(r), ["RSI2_MUUSDT_15M", "RSI2_MUUSDT_15m"])
chk("C2b emit action=kept", cv_events(r), [("kept", "RSI2_MUUSDT_15M", "RSI2_MUUSDT_15m")])
chk("C2c 零 close_market(舊碼會 close_market 80)", closes(r), [])
chk("C2d heartbeat open 列表看得到保留的變體(人工處理的線索)", sorted(r["heartbeat"]["open"]), ["RSI2_MUUSDT_15M", "RSI2_MUUSDT_15m"])

r = cleanup_run({"OLD_LANE_X": trg.held_pos(sid="OLD_LANE_X", qty=40.0)}, VAR, pos_amt={("MUUSDT", "LONG"): 40.0})
chk("C3 真孤兒(非大小寫變體)→ 舊行為:市價平掉", ([c[:4] for c in closes(r)], open_keys(r)), ([["close_market", "MUUSDT", "SELL", "40"]], []))
chk("C3b 真孤兒不走 case_variant 事件", cv_events(r), [])

r = cleanup_run({"RSI2_MUUSDT_15M_lastbar": 123}, VAR, mode="paper")
chk("C4 paper 變體 _lastbar 標記改鍵到 Champion", r["state"]["pos"].get("RSI2_MUUSDT_15m_lastbar"), 123)
chk("C4b 舊鍵消失", "RSI2_MUUSDT_15M_lastbar" in r["state"]["pos"], False)
r = cleanup_run({"RSI2_MUUSDT_15M_lastbar": 123, "RSI2_MUUSDT_15m_lastbar": 456}, VAR, mode="paper")
chk("C4c Champion 已有標記 → 變體標記丟棄、Champion 的不動",
    (r["state"]["pos"].get("RSI2_MUUSDT_15m_lastbar"), "RSI2_MUUSDT_15M_lastbar" in r["state"]["pos"]), (456, False))

r = cleanup_run({"RSI2_MUUSDT_15M": trg.held_pos(sid="RSI2_MUUSDT_15M", qty=40.0)}, VAR, mode="paper")
chk("C5 paper 變體持倉 → 改鍵到 Champion", (open_keys(r), cv_events(r)), (["RSI2_MUUSDT_15m"], [("adopted", "RSI2_MUUSDT_15M", "RSI2_MUUSDT_15m")]))

r = cleanup_run({"RSI2_MUUSDT_15M": trg.held_pos(sid="RSI2_MUUSDT_15M", qty=40.0)}, [], pos_amt={("MUUSDT", "LONG"): 40.0})
chk("C6 research 旗標下沒有變體 spec,變體孤兒仍受保護(改鍵、零平倉)", (open_keys(r), closes(r)), (["RSI2_MUUSDT_15m"], []))

_saved_key = G._lane_id_key
try:
    G._lane_id_key = lambda s: s
    m_bad, a_bad, w_bad = G.merge_additive_specs([CHAMP], [DUP_UP, NEW1], "research_lanes")
finally:
    G._lane_id_key = _saved_key
chk("N1 注入 case-sensitive 比對 → 雙載復現(3 條)", len(m_bad), 3)
chk("N1b 注入後零告警(證明告警由大小寫不分比對產生)", w_bad, [])
m_ok, _a, _w = G.merge_additive_specs([CHAMP], [DUP_UP, NEW1], "research_lanes")
chk("N1c 還原後回到 2 條", len(m_ok), 2)

out, gw, wk, _ = wire({"research_lanes": True}, loaders={})
chk("N2 空載入器 → 只剩 Champion", [s["id"] for s in out], ["SUPERTREND_SNDKUSDT_1h"])

_saved_loader = G.load_research_lane_specs
try:
    G.load_research_lane_specs = lambda p, assert_spec_keys=None: ([sp("RSI2_MUUSDT_15M")], [])
    e2e_off = trg.drive(guards=trg.RISK_OFF, specs=[sp("RSI2_MUUSDT_15m")])
finally:
    G.load_research_lane_specs = _saved_loader
chk("N3 旗標 OFF → 無 guards_warn(證明 E1b 由旗標 ON 的載入造成)",
    [e for e in e2e_off["events"] if e.get("type") == "guards_warn"], [])

_saved_cv = lt._case_variant_of
try:
    lt._case_variant_of = lambda lanes, base: None
    r_bad = cleanup_run({"RSI2_MUUSDT_15m": trg.held_pos(sid="RSI2_MUUSDT_15m", qty=40.0),
                         "RSI2_MUUSDT_15M": trg.held_pos(sid="RSI2_MUUSDT_15M", qty=40.0)}, VAR, pos_amt={("MUUSDT", "LONG"): 80.0})
finally:
    lt._case_variant_of = _saved_cv
chk("N4 注入「不辨識變體」→ 合併部位 80 被整顆市價平掉、Champion 留幽靈倉 → 證明 C2 由變體辨識造成",
    ([c[:4] for c in closes(r_bad)], open_keys(r_bad)), ([["close_market", "MUUSDT", "SELL", "80"]], ["RSI2_MUUSDT_15m"]))

npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"\n         got={got!r}\n         exp={exp!r}"))
print(f"lane_id_collision selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
