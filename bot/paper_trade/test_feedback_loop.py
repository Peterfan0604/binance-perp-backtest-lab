# -*- coding: utf-8 -*-
import json
import os
import sys
import tempfile
from datetime import timedelta

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import feedback_loop as fl

CASES = []


def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))


def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


NOW = fl._parse_iso("2026-09-25T03:00:00+00:00")
THR = {"z_close_only": -1.5, "z_delist": -2.0, "min_n": 15}


def make_paths(root, *, degradation=True, tca=True, monitor=True, champion=True, heartbeat=True, ledger=True,
               cost_table=True, deg_override=None):
    logs = os.path.join(root, "logs")
    ro = os.path.join(root, "research", "research_out")
    os.makedirs(logs, exist_ok=True)
    os.makedirs(ro, exist_ok=True)
    p = {
        "mode": "test", "logs_dir": logs, "research_dir": os.path.join(root, "research"),
        "degradation": os.path.join(logs, "live_degradation_report.json"),
        "tca": os.path.join(logs, "tca_report.json"),
        "monitor": os.path.join(ro, "lane_monitor_latest.json"),
        "champion": os.path.join(ro, "stock_portfolio.json"),
        "heartbeat": os.path.join(logs, "live_test_heartbeat.json"),
        "ledger_dir": os.path.join(ro, "ledger"),
        "tca_cost_table": os.path.join(ro, "tca_cost_table.json"),
        "out_json": os.path.join(logs, "feedback_latest.json"),
        "out_md": os.path.join(logs, "feedback_latest.md"),
        "state": os.path.join(logs, "feedback_state.json"),
        "hb_out": os.path.join(logs, "feedback_heartbeat.json"),
    }
    if degradation:
        deg = deg_override or {
            "thresholds": THR,
            "lanes": [
                {"lane": "LANE_A", "n_live": 22, "n_ratio": 20, "n_est": 1, "sum_pnl": -6.1,
                 "z_vs_oos": -1.8, "z_vs_zero": -1.1, "cusum_sigma": 2.1, "cusum_alert": False,
                 "suggestion": "建議 close_only"},
                {"lane": "LANE_B", "n_live": 30, "n_ratio": 0, "n_est": 0, "sum_pnl": 1.2,
                 "z_vs_oos": None, "z_vs_zero": -0.5, "cusum_sigma": None, "cusum_alert": False,
                 "suggestion": None},
                {"lane": "LANE_D_OLD", "n_live": 26, "n_ratio": 0, "n_est": 4, "sum_pnl": -5.6,
                 "z_vs_oos": None, "z_vs_zero": -2.3, "cusum_sigma": None, "cusum_alert": False,
                 "suggestion": "建議下架"},
                {"lane": "LANE_E", "n_live": 18, "n_ratio": 16, "n_est": 0, "sum_pnl": -9.0,
                 "z_vs_oos": -2.5, "z_vs_zero": -1.9, "cusum_sigma": 6.0, "cusum_alert": True},
            ]}
        _w(p["degradation"], deg)
    if tca:
        _w(p["tca"], {"entry_slippage": {"AAAUSDT": {"n": 12, "p50_bps": 1.6}, "BBBUSDT": {"n": 3, "p50_bps": -0.2}},
                      "exit_slippage_estimate": {"AAAUSDT": {"n": 4, "p50_bps": 3.2}, "BBBUSDT": {"n": 2, "p50_bps": 9.9}},
                      "exit_slippage_fills": {"BBBUSDT": {"n": 7, "p50_bps": 0.5}}})
    if monitor:
        _w(p["monitor"], {"generated_utc": "2026-07-17T05:08:45+00:00",
                          "lanes": [{"id": "LANE_A", "full": {"ev": 0.001}}, {"id": "LANE_B", "status": "data_unavailable"}],
                          "alerts": ["NOISE: LANE_A per-trade EV 95% CI includes 0",
                                     "DEGRADE: LANE_A full-sample EV -0.1% <=0",
                                     "RECENT: LANE_AX 這條不是 LANE_A(前綴誤配防呆)",
                                     "DRAWDOWN: LANE_A_2 這條也不是 LANE_A",
                                     "DATA: LANE_B cache unavailable/corrupt",
                                     "PORTFOLIO HEAT: aggregate risk 22% across 5 lanes"]})
    if cost_table:
        _w(p["tca_cost_table"], {"_meta": {"generated_utc": "2026-07-10T20:00:45+00:00"},
                                 "symbols": {"AAAUSDT": {"slippage": 0.0005}, "BBBUSDT": {"slippage": 0.0009}}})
    if champion:
        _w(p["champion"], {"_generated": {"timestamp": "2026-09-14T10:50:03+00:00"},
                           "portfolio": [{"id": "LANE_A", "symbol": "AAAUSDT", "timeframe": "1h"},
                                         {"id": "LANE_B", "symbol": "BBBUSDT", "timeframe": "15m"},
                                         {"id": "LANE_C", "symbol": "CCCUSDT", "timeframe": "1h"},
                                         {"id": "LANE_E", "symbol": "EEEUSDT", "timeframe": "1h"}]})
    if heartbeat:
        _w(p["heartbeat"], {"ts": fl._iso(NOW - timedelta(minutes=2)),
                            "scoreboard": {"LANE_A": {"closed": 20, "realized": -5.5, "win_rate": 0.4, "ev_per_trade": -0.275},
                                           "LANE_B": {"closed": 9, "realized": 2.0, "win_rate": 0.556, "ev_per_trade": 0.22}},
                            "lanes": {"LANE_A": {}, "LANE_B": {}, "LANE_C": {}, "LANE_X_EXTRA": {}}})
    if ledger:
        os.makedirs(p["ledger_dir"], exist_ok=True)
        for lid in ("LANE_A", "LANE_E", "LANE_D_OLD"):
            open(os.path.join(p["ledger_dir"], f"{lid}.csv"), "w", encoding="utf-8").write("entry_time,net\n1,0.1\n")
    return p


chk("A1 z_oos=-1.6, n_ratio=20 → close_only", fl.suggest_from_row({"z_vs_oos": -1.6, "n_ratio": 20, "n_live": 40}, THR), fl.SUG_CLOSE_ONLY)
chk("A2 z_oos=-2.5, n_ratio=20 → 下架", fl.suggest_from_row({"z_vs_oos": -2.5, "n_ratio": 20}, THR), fl.SUG_DELIST)
chk("A3 z_oos=-2.5 但 n_ratio=10 (<15) → None(樣本不足不給建議)", fl.suggest_from_row({"z_vs_oos": -2.5, "n_ratio": 10, "n_live": 40}, THR), None)
chk("A4 z_oos=-1.0, n=20 → None", fl.suggest_from_row({"z_vs_oos": -1.0, "n_ratio": 20}, THR), None)
chk("A5 z_oos 缺 → 用 z_vs_zero 配 n_live:z0=-1.7,n_live=16 → close_only", fl.suggest_from_row({"z_vs_oos": None, "z_vs_zero": -1.7, "n_live": 16}, THR), fl.SUG_CLOSE_ONLY)
chk("A6 cusum_alert 且無 z 建議 → CUSUM 警示", fl.suggest_from_row({"z_vs_oos": -0.3, "n_ratio": 20, "cusum_alert": True}, THR), fl.SUG_CUSUM)
chk("A7 cusum_alert 但 z 已觸發下架 → 下架優先", fl.suggest_from_row({"z_vs_oos": -2.2, "n_ratio": 20, "cusum_alert": True}, THR), fl.SUG_DELIST)
chk("A8 z 全缺 → None", fl.suggest_from_row({"n_live": 30}, THR), None)
chk("A9 邊界:z 恰=-1.5 含(≤)", fl.suggest_from_row({"z_vs_oos": -1.5, "n_ratio": 15}, THR), fl.SUG_CLOSE_ONLY)
chk("A9b 邊界:z_oos 恰=-2.0 含(≤)→ 下架", fl.suggest_from_row({"z_vs_oos": -2.0, "n_ratio": 15}, THR), fl.SUG_DELIST)
chk("A9c 邊界:備援 z_vs_zero 恰=-2.0 → 下架", fl.suggest_from_row({"z_vs_zero": -2.0, "n_live": 15}, THR), fl.SUG_DELIST)
chk("A9d 邊界:備援路徑 n_live=14(<15)且 z0=-2.5 → None", fl.suggest_from_row({"z_vs_zero": -2.5, "n_live": 14}, THR), None)
chk("A9e 邊界:z=-1.999 → close_only(不是下架)", fl.suggest_from_row({"z_vs_oos": -1.999, "n_ratio": 15}, THR), fl.SUG_CLOSE_ONLY)
chk("A10 thr 缺 → 用模組預設(與 live_degradation 同值)", (fl.MIN_N, fl.Z_CLOSE_ONLY, fl.Z_DELIST), (15, -1.5, -2.0))
chk("A11 舊格式列無 n_ratio → 退回 n_live", fl.suggest_from_row({"z_vs_oos": -1.6, "n_live": 20}, THR), fl.SUG_CLOSE_ONLY)

tmp = tempfile.mkdtemp(prefix="fbloop_")
P = make_paths(tmp)
rep = fl.aggregate(P, now=NOW)
rows = {r["lane"]: r for r in rep["lanes"]}
chk("B1 現役 lane 依 champion 順序", [r["lane"] for r in rep["lanes"]], ["LANE_A", "LANE_B", "LANE_C", "LANE_E"])
chk("B2 A:工具 suggestion 優先、z 取 oos", (rows["LANE_A"]["suggestion"], rows["LANE_A"]["suggestion_src"], rows["LANE_A"]["z_used"], rows["LANE_A"]["z_src"]),
    (fl.SUG_CLOSE_ONLY, "tool", -1.8, "oos"))
chk("B3 B:z_oos 缺 → 備援 z0,無建議", (rows["LANE_B"]["z_used"], rows["LANE_B"]["z_src"], rows["LANE_B"]["suggestion"]), (-0.5, "zero", None))
chk("B4 C:劣化報告無此 lane → n/a(None),不炸", (rows["LANE_C"]["n_live"], rows["LANE_C"]["z_used"], rows["LANE_C"]["suggestion"], rows["LANE_C"]["suggestion_src"]),
    (None, None, None, None))
chk("B5 E:舊格式列無 suggestion 鍵 → 代為推導 下架", (rows["LANE_E"]["suggestion"], rows["LANE_E"]["suggestion_src"]), (fl.SUG_DELIST, "derived"))
chk("B6 缺 ledger 偵測 = [B, C](A/E 有檔)", rep["missing_ledger"], ["LANE_B", "LANE_C"])
chk("B7 ledger 欄:A True / B False / C False", (rows["LANE_A"]["ledger"], rows["LANE_B"]["ledger"], rows["LANE_C"]["ledger"]), (True, False, False))
chk("B8 tca A:進場 p50 1.6(n12) / 出場估計 3.2(n4)", (rows["LANE_A"]["tca"]["entry_bps"], rows["LANE_A"]["tca"]["entry_n"], rows["LANE_A"]["tca"]["exit_bps"], rows["LANE_A"]["tca"]["exit_src"]),
    (1.6, 12, 3.2, "est"))
chk("B9 tca B:--fetch fills 優先於估計", (rows["LANE_B"]["tca"]["exit_bps"], rows["LANE_B"]["tca"]["exit_src"]), (0.5, "fills"))
chk("B10 tca C:symbol 無資料 → None", rows["LANE_C"]["tca"]["entry_bps"], None)
chk("B11 CI-2 A:告警前綴精確比對(LANE_AX / LANE_A_2 不混入)", rows["LANE_A"]["ci2"], "NOISE,DEGRADE")


def _ci2_status_startswith(lane_id, mon):
    entry = next((l for l in mon.get("lanes", []) if isinstance(l, dict) and l.get("id") == lane_id), None)
    if entry is None:
        return "未監控"
    tags = []
    for a in mon.get("alerts", []) or []:
        head, sep, rest = str(a).partition(":")
        toks = rest.strip().split()
        if sep and toks and toks[0].startswith(lane_id) and head.strip() not in tags:
            tags.append(head.strip())
    return ",".join(tags) if tags else "無告警"


_mon_fx = json.load(open(P["monitor"], encoding="utf-8"))
chk("B11-NEG 負對照:比對退化成 startswith → 同一夾具給出不同答案(證明 B11 能咬人)",
    _ci2_status_startswith("LANE_A", _mon_fx), "NOISE,DEGRADE,RECENT,DRAWDOWN")
chk("B12 CI-2 B:快取缺 → no_data", rows["LANE_B"]["ci2"], "no_data")
chk("B13 CI-2 C:不在 monitor → 未監控", rows["LANE_C"]["ci2"], "未監控")
chk("B14 scoreboard:A realized/wr;C 無 → None", (rows["LANE_A"]["realized_sb"], rows["LANE_A"]["wr_sb"], rows["LANE_C"]["realized_sb"]), (-5.5, 0.4, None))
chk("B15 in_bot:E 不在 heartbeat.lanes → False;A True", (rows["LANE_E"]["in_bot"], rows["LANE_A"]["in_bot"]), (False, True))
chk("B16 bot_only_lanes = [LANE_X_EXTRA]", rep["bot_only_lanes"], ["LANE_X_EXTRA"])
chk("B17 非現役但有建議 → others_flagged", [(o["lane"], o["suggestion"]) for o in rep["others_flagged"]], [("LANE_D_OLD", fl.SUG_DELIST)])
chk("B18 suggestions 集合(現役 lane→建議;有列無建議補 SUG_OK;無列(C)為 n/a,不是正常)", rep["suggestions"],
    {"LANE_A": fl.SUG_CLOSE_ONLY, "LANE_B": fl.SUG_OK, "LANE_C": fl.SUG_NA, "LANE_E": fl.SUG_DELIST})
chk("B19 來源全 ok、errors 空", (all(s["ok"] for s in rep["sources"].values()), rep["errors"]), (True, []))
chk("B19b tca_cost_table 列在 sources:取 _meta.generated_utc、symbols 數(讓 G1 回寫可見)",
    (rep["sources"]["tca_cost_table"]["ok"], rep["sources"]["tca_cost_table"]["updated_utc"], rep["sources"]["tca_cost_table"]["n_symbols"]),
    (True, "2026-07-10T20:00:45+00:00", 2))
chk("B20 monitor 用檔內 generated_utc 算 age → stale(>48h)", (rep["sources"]["monitor"]["updated_utc"], rep["sources"]["monitor"]["stale"]),
    ("2026-07-17T05:08:45+00:00", True))
chk("B21 heartbeat 2 分鐘前 → 不 stale", rep["sources"]["heartbeat"]["stale"], False)
chk("B22 thresholds 取自劣化報告", rep["thresholds"], THR)

tmp_c = tempfile.mkdtemp(prefix="fbloop_c_")
PC = make_paths(tmp_c, degradation=False, tca=False, monitor=False, champion=False, heartbeat=False, ledger=False, cost_table=False)
try:
    rep_c = fl.aggregate(PC, now=NOW)
    chk("C1 全缺 → lanes=[]、sources 全 ok=False", (rep_c["lanes"], all(not s["ok"] for s in rep_c["sources"].values())), ([], True))
    chk("C2 errors 逐一點名 6 個來源(tca_cost_table 缺 = 研究端退回預設,不算錯)", sorted(e.split(" ")[1] for e in rep_c["errors"]),
        sorted(["degradation", "tca", "monitor", "champion", "heartbeat", "ledger_dir"]))
    md_c = fl.render_md(rep_c)
    chk("C3 md 仍可 render 且含 n/a", ("n/a" in md_c and "| lane |" in md_c), True)
    chk("C4 missing_ledger 目錄不存在 → [](不誤報)", rep_c["missing_ledger"], [])
except Exception as e:
    chk("C1 全缺不得拋", f"raised {type(e).__name__}: {e}", "no exception")
tmp_c2 = tempfile.mkdtemp(prefix="fbloop_c2_")
PC2 = make_paths(tmp_c2)
open(PC2["degradation"], "w", encoding="utf-8").write("{ not json")
rep_c2 = fl.aggregate(PC2, now=NOW)
chk("C5 壞 JSON → 該來源 ok=False,其餘照聚合", (rep_c2["sources"]["degradation"]["ok"], len(rep_c2["lanes"])), (False, 4))
tmp_c3 = tempfile.mkdtemp(prefix="fbloop_c3_")
PC3 = make_paths(tmp_c3, tca=False, monitor=False, heartbeat=False, ledger=False)
rep_c3 = fl.aggregate(PC3, now=NOW)
r3 = {r["lane"]: r for r in rep_c3["lanes"]}
chk("C6 tca/monitor/hb 缺 → 欄位 None/n/a,建議仍可算", (r3["LANE_A"]["tca"]["entry_bps"], r3["LANE_A"]["ci2"], r3["LANE_A"]["in_bot"], r3["LANE_A"]["ledger"], r3["LANE_A"]["suggestion"]),
    (None, "n/a", None, None, fl.SUG_CLOSE_ONLY))
chk("C6b ledger 目錄缺(champion 在)→ missing_ledger 不誤報 []", rep_c3["missing_ledger"], [])
md3 = fl.render_md(rep_c3)
chk("C6c md 標「n/a(ledger 目錄不可用)」而非列出全部 lane", ("n/a(ledger 目錄不可用)" in md3, "- LANE_A\n" in md3), (True, False))
chk("C7 md 對缺欄位印 n/a", "| n/a | n/a |" in md3 or "n/a" in md3, True)
tmp_c4 = tempfile.mkdtemp(prefix="fbloop_c4_")
PC4 = make_paths(tmp_c4, deg_override={"thresholds": THR, "lanes": [
    {"lane": "LANE_A", "n_live": 22, "n_ratio": 20, "z_vs_oos": -1.8, "z_vs_zero": -1.1, "cusum_alert": False, "suggestion": None}]})
rep_c4 = fl.aggregate(PC4, now=NOW)
chk("C8 工具 suggestion 與推導不一致 → errors 揭露且仍以工具為準",
    (any("建議不一致 LANE_A" in e for e in rep_c4["errors"]), rep_c4["lanes"][0]["suggestion"]), (True, None))

S0 = {"LANE_A": fl.SUG_CLOSE_ONLY, "LANE_B": fl.SUG_OK}
chk("D1 無狀態 → 推(首次)", fl.should_push({}, S0, NOW)[0], True)
st_same = {"last_push_utc": fl._iso(NOW - timedelta(hours=1)), "last_push_suggestions": dict(S0)}
chk("D2 建議未變且 1h → 不推", fl.should_push(st_same, S0, NOW)[0], False)
chk("D3 建議變了(B 轉 close_only)→ 推", fl.should_push(st_same, {"LANE_A": fl.SUG_CLOSE_ONLY, "LANE_B": fl.SUG_CLOSE_ONLY}, NOW)[0], True)
st_old = {"last_push_utc": fl._iso(NOW - timedelta(hours=25)), "last_push_suggestions": dict(S0)}
chk("D4 建議未變但 25h → 推", fl.should_push(st_old, S0, NOW)[0], True)
chk("D5 lane 移除(集合變)→ 推", fl.should_push(st_same, {"LANE_A": fl.SUG_CLOSE_ONLY}, NOW)[0], True)
chk("D6 23.9h 未變 → 不推(邊界)", fl.should_push({"last_push_utc": fl._iso(NOW - timedelta(hours=23.9)), "last_push_suggestions": dict(S0)}, S0, NOW)[0], False)
chk("D7 狀態 ts 壞 → 視同首次 → 推", fl.should_push({"last_push_utc": "garbage", "last_push_suggestions": dict(S0)}, S0, NOW)[0], True)

tmp_e = tempfile.mkdtemp(prefix="fbloop_e_")
pe = os.path.join(tmp_e, "x.json")
fl.atomic_write_json(pe, {"a": 1})
chk("E1 寫成功、無 .tmp 殘留、內容正確", (json.load(open(pe, encoding="utf-8")), os.path.exists(pe + ".tmp")), ({"a": 1}, False))
try:
    fl.atomic_write_json(pe, {"bad": object()})
    chk("E2 序列化失敗必須拋", "no exception", "TypeError")
except TypeError:
    chk("E2 序列化失敗 → 原檔不動、無 .tmp", (json.load(open(pe, encoding="utf-8")), os.path.exists(pe + ".tmp")), ({"a": 1}, False))
fl.atomic_write_text(os.path.join(tmp_e, "t.md"), "中文 ok")
chk("E3 文字原子寫 utf-8", open(os.path.join(tmp_e, "t.md"), encoding="utf-8").read(), "中文 ok")

md = fl.render_md(rep, state={"last_ok": {"degradation": "2026-09-25T02:00:00+00:00"}, "last_err": {"monitor": {"ts": "2026-09-25T02:01:00+00:00", "msg": "timeout 2400s"}}})
chk("F1 表頭欄位齊", "| lane | live n | realized | wr | z_vs_oos | cusum(σ) | 建議 | tca 進場/出場 bps | CI-2 狀態 | ledger 有無 |" in md, True)
line_a = [ln for ln in md.splitlines() if ln.startswith("| LANE_A ")][0]
chk("F2 A 列:n=22、realized -5.50、wr 0.40、z -1.80、cusum +2.1、close_only、tca、CI-2、有",
    all(x in line_a for x in ("| 22 |", "| -5.50 |", "| 0.40 |", "| -1.80 |", "| +2.1 |", "| 建議 close_only |", "+1.6(n12) / +3.2(n4)", "| NOISE,DEGRADE |", "| 有 |")), True)
line_b = [ln for ln in md.splitlines() if ln.startswith("| LANE_B ")][0]
chk("F3 B 列:備援 z 標 (z0)、正常、ledger 缺", all(x in line_b for x in ("(z0)", "| 正常 |", "| 缺 |")), True)
line_c = [ln for ln in md.splitlines() if ln.startswith("| LANE_C ")][0]
chk("F4 C 列:缺來源 n/a", line_c.count("n/a") >= 4, True)
line_e = [ln for ln in md.splitlines() if ln.startswith("| LANE_E")][0]
chk("F5 E 列:bot 未載入標記 + 下架 + cusum !", all(x in line_e for x in ("(bot未載入)", "| 建議下架 |", "+6.0!")), True)
chk("F6 缺 ledger 清單 / 非現役建議 / 工具最後成功+失敗 / bot-only 都在", all(x in md for x in ("- LANE_B", "- LANE_C", "LANE_D_OLD", "degradation: 最後成功 2026-09-25T02:00:00+00:00",
                                                                             "monitor: 最後成功 從未成功;最後失敗", "timeout 2400s", "LANE_X_EXTRA")), True)
chk("F7 stale 來源標 ⚠stale", "monitor | OK ⚠stale" in md, True)
chk("F8 n<15 但 z 已越線 → 顯示「樣本不足(z 已越線)」而非誤導的「正常」(不進 suggestions 集合)",
    fl._sug_cell({"n_live": 12, "n_ratio": 12, "z_used": -2.11, "z_src": "oos", "suggestion": None}, THR), "樣本不足(n<15;z 已越線)")
chk("F9 n<15 且 z 未越線 → 正常(n<15)", fl._sug_cell({"n_live": 8, "z_used": +0.5, "z_src": "zero", "suggestion": None}, THR), "正常(n<15)")
chk("F10 n≥15 無建議 → 正常", fl._sug_cell({"n_live": 30, "z_used": -0.5, "z_src": "zero", "suggestion": None}, THR), "正常")

msg = fl.build_push_message(rep, {"last_ok": {"degradation": "2026-09-25T02:00:00+00:00", "tca": "2026-09-25T02:00:10+00:00"}}, "建議集合有變")
chk("G1 每條現役 lane 一行 + 建議", all(x in msg for x in ("LANE_A", "LANE_B", "LANE_C", "LANE_E", "建議 close_only", "建議下架")), True)
chk("G2 缺 ledger 清單", "缺 ledger:LANE_B, LANE_C" in msg, True)
chk("G3 各工具最後成功時間(monitor 從未)", ("degradation 09-25 02:00Z" in msg and "monitor 從未" in msg), True)
chk("G4 ≤ 2000 字、無 http(webhook 絕不進內容)", (len(msg) <= 2000, "http" not in msg.lower()), (True, True))
chk("G5 標明原因", "(原因:建議集合有變)" in msg, True)
big = dict(rep)
big["lanes"] = [dict(rep["lanes"][0], lane=f"LANE_VERY_LONG_NAME_{i:03d}") for i in range(80)]
chk("G6 超長截斷 ≤ 2000", len(fl.build_push_message(big, {})) <= 2000, True)

tmp_h = tempfile.mkdtemp(prefix="fbloop_h_")
PH = make_paths(tmp_h)
state = {}
rep_h, pushed_h = fl.run_round(PH, state, skip_run=True, no_push=True, now=NOW)
chk("H1 落檔:json/md/state/heartbeat 都在、無 .tmp",
    (all(os.path.exists(PH[k]) for k in ("out_json", "out_md", "state", "hb_out")),
     any(f.endswith(".tmp") for f in os.listdir(PH["logs_dir"]))), (True, False))
hb = json.load(open(PH["hb_out"], encoding="utf-8"))
chk("H2 heartbeat 有 ts/last_ok/last_err、round=1、未推", (fl._parse_iso(hb["ts"]) is not None, hb["last_ok"], hb["last_err"], hb["round"], hb["pushed"]),
    (True, {}, {}, 1, False))
st_h = json.load(open(PH["state"], encoding="utf-8"))
chk("H3 --no-push → 推播狀態不更新", ("last_push_utc" in st_h, pushed_h), (False, False))
chk("H4 --skip-run → 不跑子程序(last_ok 空)、report.skip_run=True", (st_h.get("last_ok"), rep_h["skip_run"]), ({}, True))
out_json = json.load(open(PH["out_json"], encoding="utf-8"))
chk("H5 feedback_latest.json 內容與回傳一致", (out_json["suggestions"], out_json["missing_ledger"]), (rep_h["suggestions"], rep_h["missing_ledger"]))

SENT = []
_orig_wh, _orig_push = fl.webhook_url, fl.push
fl.webhook_url = lambda: "FAKE"
fl.push = lambda wh, content: (SENT.append(content), True)[1]
try:
    rep_i, p1 = fl.run_round(PH, state, skip_run=True, no_push=False, now=NOW)
    chk("I1 首次(no_push 解除)→ 推", (p1, len(SENT)), (True, 1))
    _, p2 = fl.run_round(PH, state, skip_run=True, no_push=False, now=NOW + timedelta(hours=6))
    chk("I2 6h 後建議未變 → 不推", (p2, len(SENT)), (False, 1))
    _, p3 = fl.run_round(PH, state, skip_run=True, no_push=False, now=NOW + timedelta(hours=25))
    chk("I3 25h 後未變 → 推(存活通知)", (p3, len(SENT), "距上次推播" in SENT[-1]), (True, 2, True))
    deg = json.load(open(PH["degradation"], encoding="utf-8"))
    for r in deg["lanes"]:
        if r["lane"] == "LANE_B":
            r["z_vs_zero"], r["suggestion"] = -1.9, fl.SUG_CLOSE_ONLY
    _w(PH["degradation"], deg)
    _, p4 = fl.run_round(PH, state, skip_run=True, no_push=False, now=NOW + timedelta(hours=26))
    chk("I4 建議變了(1h 內)→ 推,且內容反映新建議", (p4, len(SENT), "LANE_B" in SENT[-1] and "(原因:建議集合有變)" in SENT[-1]), (True, 3, True))
    chk("I5 state 記錄最後推播的建議集合", state["last_push_suggestions"]["LANE_B"], fl.SUG_CLOSE_ONLY)
    fl.push = lambda wh, content: False
    _, p5 = fl.run_round(PH, state, skip_run=True, no_push=False, now=NOW + timedelta(hours=51))
    chk("I6 push 失敗 → pushed=False、last_push_utc 不前進", (p5, state["last_push_utc"]), (False, fl._iso(NOW + timedelta(hours=26))))
finally:
    fl.webhook_url, fl.push = _orig_wh, _orig_push

_z, _mn = fl.Z_CLOSE_ONLY, fl.MIN_N
try:
    fl.Z_CLOSE_ONLY = -9.0
    chk("J1 FAIL-INJECT 門檻改錯(-1.5→-9)→ A1 案例不再是 close_only(證明 A1 由門檻決定)",
        fl.suggest_from_row({"z_vs_oos": -1.6, "n_ratio": 20}), fl.SUG_CLOSE_ONLY)
    CASES[-1] = (CASES[-1][0], CASES[-1][1], "≠ " + fl.SUG_CLOSE_ONLY, CASES[-1][1] != fl.SUG_CLOSE_ONLY)
    fl.Z_CLOSE_ONLY = _z
    fl.MIN_N = 100
    got = fl.suggest_from_row({"z_vs_oos": -2.5, "n_ratio": 20})
    chk("J2 FAIL-INJECT MIN_N 改 100 → A2 案例不再下架(證明 n 門檻生效)", got, None)
finally:
    fl.Z_CLOSE_ONLY, fl.MIN_N = _z, _mn
chk("J3 還原後 A1 恢復", fl.suggest_from_row({"z_vs_oos": -1.6, "n_ratio": 20}), fl.SUG_CLOSE_ONLY)
chk("K1 FAIL-INJECT 去重間隔改 0 → D2 案例改為推(證明 D2 由間隔決定)", fl.should_push(st_same, S0, NOW, min_interval_h=0.0)[0], True)

src = open(os.path.join(HERE, "feedback_loop.py"), encoding="utf-8").read()
chk("L1 進入點檔頂部有 stdout reconfigure(cp950 防呆)", 'sys.stdout.reconfigure(encoding="utf-8", errors="replace")' in src[:3000], True)
import re
chk("L2 不 import live_trader(不碰金鑰/下單路徑;docstring 提到不算)",
    bool(re.search(r"^\s*(import|from)\s+live_trader\b", src, re.M)), False)
chk("L3 webhook_url() 只有一個呼叫點(推播路徑;--no-push 不呼叫)",
    src.count("webhook_url()") - src.count("def webhook_url()"), 1)

ok_m, msg_m, _s = fl.run_tool([sys.executable, "-c", "print('hello-feedback')"], HERE, 30)
chk("M1 子程序成功 → (True,'ok')", (ok_m, msg_m), (True, "ok"))
ok_m2, msg_m2, _s = fl.run_tool([sys.executable, "-c", "import sys; sys.stderr.write('boom-here\\n'); sys.exit(3)"], HERE, 30)
chk("M2 非 0 → False,msg 含 exit code 與 stderr 尾巴", (ok_m2, "exit 3" in msg_m2, "boom-here" in msg_m2), (False, True, True))
ok_m3, msg_m3, secs_m3 = fl.run_tool([sys.executable, "-c", "import time; time.sleep(30)"], HERE, 1)
chk("M3 timeout → False,msg 含 timeout,且真的沒等 30s", (ok_m3, "timeout" in msg_m3, secs_m3 < 15), (False, True, True))
ok_m4, msg_m4, _s = fl.run_tool(["__no_such_binary_feedback__"], HERE, 5)
chk("M4 指令不存在 → False 不拋", (ok_m4, msg_m4 != "ok"), (False, True))

CALLS = []
_orig_rt = fl.run_tool


def _fake_rt(cmd, cwd, timeout_s):
    CALLS.append((list(cmd), cwd, timeout_s))
    name = os.path.basename(cmd[2]) if len(cmd) > 2 else cmd[-1]
    if name == "tca_slippage.py" and FAIL_TCA[0]:
        return False, "exit 1: injected", 0.1
    if name == "monitor_lanes.py" and FAIL_MON[0]:
        return False, f"timeout {timeout_s}s: injected", 0.1
    return True, "ok", 0.1


FAIL_TCA = [False]
FAIL_MON = [False]
tmp_n = tempfile.mkdtemp(prefix="fbloop_n_")
PN = make_paths(tmp_n)
open(os.path.join(PN["research_dir"], "monitor_lanes.py"), "w", encoding="utf-8").write("# stub\n")
st_n = {}
fl.run_tool = _fake_rt
try:
    rep_n, _p = fl.run_round(PN, st_n, skip_run=False, no_push=True, now=NOW, monitor_every_h=24.0)
    names = [os.path.basename(c[0][2]) for c in CALLS]
    chk("N1 首輪依序跑 degradation → tca → monitor", names, ["live_degradation.py", "tca_slippage.py", "monitor_lanes.py"])
    chk("N2 degradation 帶 --mode;tca 帶 --mode、預設**無** --export-table、無 --fetch",
        (CALLS[0][0][3:], CALLS[1][0][3:]), (["--mode", "test"], ["--mode", "test"]))
    chk("N3 monitor cwd=research_dir、timeout 放寬到 MONITOR_TIMEOUT_S", (CALLS[2][1], CALLS[2][2]), (PN["research_dir"], fl.MONITOR_TIMEOUT_S))
    chk("N4 三工具 last_ok 都記錄、errors 空", (sorted(st_n["last_ok"].keys()), rep_n["errors"]), (["degradation", "monitor", "tca"], []))
    tca_ok_first = st_n["last_ok"]["tca"]
    CALLS.clear()
    FAIL_TCA[0] = True
    rep_n2, _p = fl.run_round(PN, st_n, skip_run=False, fetch=True, no_push=True, now=NOW + timedelta(hours=6), monitor_every_h=24.0)
    names2 = [os.path.basename(c[0][2]) for c in CALLS]
    chk("N5 6h 後 monitor 未到期 → 不跑;--fetch 才加 --fetch", (names2, CALLS[1][0][-1]), (["live_degradation.py", "tca_slippage.py"], "--fetch"))
    chk("N6 tca 失敗 → errors[] 記錄、last_err 記錄、last_ok 保留上次成功值、迴圈沒炸",
        (any("tca_slippage 失敗" in e for e in rep_n2["errors"]), st_n["last_err"]["tca"]["msg"], st_n["last_ok"]["tca"] == tca_ok_first),
        (True, "exit 1: injected", True))
    CALLS.clear()
    FAIL_TCA[0] = False
    fl.run_round(PN, st_n, skip_run=False, no_push=True, now=NOW + timedelta(hours=25), monitor_every_h=24.0)
    chk("N7 25h 後 monitor 到期 → 再跑", [os.path.basename(c[0][2]) for c in CALLS][-1], "monitor_lanes.py")
    hb_n = json.load(open(PN["hb_out"], encoding="utf-8"))
    chk("N8 heartbeat 帶 last_ok/last_err(含 tca 那次失敗紀錄)", ("tca" in hb_n["last_err"], "monitor" in hb_n["last_ok"]), (True, True))
    CALLS.clear()
    fl.run_round(PN, st_n, skip_run=False, no_push=True, export_table=True, now=NOW + timedelta(hours=31), monitor_every_h=24.0)
    chk("N2b export_table=True → tca 才帶 --export-table", CALLS[1][0][3:], ["--mode", "test", "--export-table"])
    PN2 = dict(PN, research_dir=os.path.join(tmp_n, "__nope__"))
    st_n2 = {}
    rep_n3, _p = fl.run_round(PN2, st_n2, skip_run=False, no_push=True, now=NOW, monitor_every_h=24.0)
    chk("N9 研究倉缺 → monitor 記失敗(提示環境變數)、不拋", (any("monitor_lanes 失敗" in e and fl.research_path.ENV_VAR in e for e in rep_n3["errors"]), "monitor" in st_n2["last_err"]), (True, True))
    CALLS.clear()
    rep_n4, _p = fl.run_round(PN2, st_n2, skip_run=False, no_push=True, now=NOW + timedelta(hours=6), monitor_every_h=24.0)
    chk("N10 失敗後 6h → monitor 不重試(不在 CALLS、本輪 errors 無 monitor、last_attempt 仍是首次)",
        ([c for c in CALLS if os.path.basename(c[0][2]) == "monitor_lanes.py"],
         any("monitor_lanes 失敗" in e for e in rep_n4["errors"]), st_n2.get("last_monitor_attempt_utc")),
        ([], False, fl._iso(NOW)))
    CALLS.clear()
    FAIL_MON[0] = True
    st_n3 = {}
    rep_n5, _p = fl.run_round(PN, st_n3, skip_run=False, no_push=True, now=NOW, monitor_every_h=24.0)
    chk("N11 monitor 子程序失敗(注入 timeout)→ 記 last_err、errors 點名、不拋",
        (st_n3["last_err"]["monitor"]["msg"], any("monitor_lanes 失敗" in e for e in rep_n5["errors"]), "monitor" in st_n3["last_ok"]),
        ("timeout 2400s: injected", True, False))
    CALLS.clear()
    rep_n6, _p = fl.run_round(PN, st_n3, skip_run=False, no_push=True, now=NOW + timedelta(hours=6), monitor_every_h=24.0)
    chk("N12 timeout 後 6h → 不重跑 monitor(只跑 degradation/tca)", [os.path.basename(c[0][2]) for c in CALLS], ["live_degradation.py", "tca_slippage.py"])
    CALLS.clear()
    FAIL_MON[0] = False
    fl.run_round(PN, st_n3, skip_run=False, no_push=True, now=NOW + timedelta(hours=24), monitor_every_h=24.0)
    chk("N13 到期(24h)→ 重跑且成功記 last_ok", ([os.path.basename(c[0][2]) for c in CALLS][-1], "monitor" in st_n3["last_ok"]), ("monitor_lanes.py", True))
finally:
    fl.run_tool = _orig_rt

tmp_p = tempfile.mkdtemp(prefix="fbloop_p_")
PP = make_paths(tmp_p, deg_override={"thresholds": THR, "lanes": [
    {"lane": "LANE_A", "n_live": 22, "n_ratio": 20, "z_vs_oos": -2.5, "z_vs_zero": -2.0, "cusum_alert": False, "suggestion": "建議下架"}]})
SENT_P = []
_orig_wh, _orig_push = fl.webhook_url, fl.push
fl.webhook_url = lambda: "FAKE"
fl.push = lambda wh, content: (SENT_P.append(content), True)[1]
st_p = {}
try:
    rep_p1, pp1 = fl.run_round(PP, st_p, skip_run=True, no_push=False, now=NOW)
    chk("P1 round1:A 下架、其餘 champion lane 無劣化列 → 鍵為 n/a(不是正常);首次推",
        (rep_p1["suggestions"], pp1), ({"LANE_A": fl.SUG_DELIST, "LANE_B": fl.SUG_NA, "LANE_C": fl.SUG_NA, "LANE_E": fl.SUG_NA}, True))
    chk("P2 round1 推播:無劣化列的 lane 用 ⚪ 不是 🟢", ("⚪ LANE_B" in SENT_P[-1], "🟢" in SENT_P[-1]), (True, False))
    os.remove(PP["degradation"])
    rep_p2, pp2 = fl.run_round(PP, st_p, skip_run=True, no_push=False, now=NOW + timedelta(hours=1))
    chk("P3 劣化報告缺 → A 的鍵是 n/a,絕不是「正常」", (rep_p2["suggestions"]["LANE_A"], rep_p2["suggestions"]["LANE_A"] == fl.SUG_OK), (fl.SUG_NA, False))
    chk("P4 缺來源那輪的推播:A 行 ⚪、全文無 🟢、點名來源缺",
        ("⚪ LANE_A" in SENT_P[-1], "🟢" not in SENT_P[-1], "來源 stale/缺:" in SENT_P[-1] and "degradation" in SENT_P[-1]), (True, True, True))
    chk("P5 should_push:上輪下架 vs 本輪 n/a 判「有變」(未知≠正常,但也不是全清)",
        fl.should_push({"last_push_utc": fl._iso(NOW), "last_push_suggestions": {"LANE_A": fl.SUG_DELIST}}, {"LANE_A": fl.SUG_NA}, NOW)[0], True)
    _w(PP["degradation"], {"thresholds": THR, "lanes": [
        {"lane": "LANE_A", "n_live": 22, "n_ratio": 20, "z_vs_oos": -2.5, "z_vs_zero": -2.0, "cusum_alert": False, "suggestion": "建議下架"}]})
    rep_p3, pp3 = fl.run_round(PP, st_p, skip_run=True, no_push=False, now=NOW + timedelta(hours=2))
    chk("P6 來源恢復 → 鍵回「建議下架」、推播 🔴", (rep_p3["suggestions"]["LANE_A"], "🔴 LANE_A" in SENT_P[-1]), (fl.SUG_DELIST, True))
    chk("P7 NEG:n/a 與 SUG_OK 是不同值(鍵層面把未知和正常分開)", fl.SUG_NA == fl.SUG_OK, False)
finally:
    fl.webhook_url, fl.push = _orig_wh, _orig_push

tmp_q = tempfile.mkdtemp(prefix="fbloop_q_")
PQ = make_paths(tmp_q, deg_override={"thresholds": THR, "lanes": [
    {"lane": "LANE_A", "n_live": 22, "n_ratio": 20, "z_vs_oos": -0.3, "z_vs_zero": -0.1, "cusum_alert": False, "suggestion": None},
    {"lane": "LANE_X_EXTRA", "n_live": 20, "n_ratio": 20, "z_vs_oos": -0.5, "z_vs_zero": -0.2, "cusum_alert": False, "suggestion": None}]})
rep_q0 = fl.aggregate(PQ, now=NOW)
chk("Q1 bot-only lane 有劣化列 → 進去重鍵(正常);仍列 bot_only_lanes、不混進現役表",
    (rep_q0["suggestions"].get("LANE_X_EXTRA"), rep_q0["bot_only_lanes"], "LANE_X_EXTRA" in {r["lane"] for r in rep_q0["lanes"]}),
    (fl.SUG_OK, ["LANE_X_EXTRA"], False))
SENT_Q = []
fl.webhook_url = lambda: "FAKE"
fl.push = lambda wh, content: (SENT_Q.append(content), True)[1]
st_q = {}
try:
    fl.run_round(PQ, st_q, skip_run=True, no_push=False, now=NOW)
    deg_q = json.load(open(PQ["degradation"], encoding="utf-8"))
    deg_q["lanes"][1].update({"z_vs_oos": -2.4, "suggestion": "建議下架"})
    _w(PQ["degradation"], deg_q)
    rep_q2, pq2 = fl.run_round(PQ, st_q, skip_run=True, no_push=False, now=NOW + timedelta(hours=1))
    chk("Q2 bot-only lane 轉下架(1h 內)→ 立刻推,不等 24h", (pq2, len(SENT_Q), "(原因:建議集合有變)" in SENT_Q[-1]), (True, 2, True))
    chk("Q3 推播/報告把它標成「bot 已載入(非 champion)」而非歷史 lane",
        ("⚠ bot 已載入(非 champion)有建議:LANE_X_EXTRA→建議下架" in SENT_Q[-1],
         [(o["lane"], o["in_bot"]) for o in rep_q2["others_flagged"]]), (True, [("LANE_X_EXTRA", True)]))
    md_q = fl.render_md(rep_q2)
    chk("Q4 md 標 ★bot已載入", "LANE_X_EXTRA: n=20 z_oos=-2.40 → 建議下架 ★bot已載入" in md_q, True)
    _, pq3 = fl.run_round(PQ, st_q, skip_run=True, no_push=False, now=NOW + timedelta(hours=2))
    chk("Q5 未再變 → 不重推", (pq3, len(SENT_Q)), (False, 2))
finally:
    fl.webhook_url, fl.push = _orig_wh, _orig_push
chk("Q6 bot-only lane **無**劣化列(零筆)→ 不進鍵(B 夾具 LANE_X_EXTRA)", "LANE_X_EXTRA" in rep["suggestions"], False)

tmp_o = tempfile.mkdtemp(prefix="fbloop_o_")
PO = make_paths(tmp_o)
_orig_dp, _orig_rr, _orig_time = fl.default_paths, fl.run_round, fl.time
fl.default_paths = lambda mode: dict(PO, mode=mode)
try:
    def _boom(*_a, **_k):
        raise RuntimeError("boom")
    fl.run_round = _boom
    rc_o1 = fl.main(["--once", "--skip-run", "--no-push"])
    hb_o1 = json.load(open(PO["hb_out"], encoding="utf-8"))
    st_o1 = json.load(open(PO["state"], encoding="utf-8"))
    chk("O1 round 例外 → main 回 0、heartbeat round_exception、state.last_err.round",
        (rc_o1, hb_o1.get("round_exception"), hb_o1.get("pushed"), st_o1.get("last_err", {}).get("round", {}).get("msg")),
        (0, "RuntimeError: boom", False, "RuntimeError: boom"))
    fl.run_round = _orig_rr
    rc_o2 = fl.main(["--once", "--skip-run", "--no-push"])
    hb_o2 = json.load(open(PO["hb_out"], encoding="utf-8"))
    chk("O2 --once 正常路徑 → 回 0、md 落檔、heartbeat 無 round_exception、round=1",
        (rc_o2, os.path.exists(PO["out_md"]), "round_exception" in hb_o2, hb_o2["round"]), (0, True, False, 1))
    KW = []
    fl.run_round = lambda paths, state, **kw: (KW.append(kw), ({"lanes": [], "errors": [], "suggestions": {}, "missing_ledger": []}, False))[1]
    fl.main(["--once", "--skip-run", "--no-push"])
    fl.main(["--once", "--skip-run", "--no-push", "--export-table", "--fetch"])
    chk("O3 旗標傳遞:預設 export_table=False/fetch=False;給了才 True", [(k["export_table"], k["fetch"]) for k in KW], [(False, False), (True, True)])
    SLEPT = []

    class _StubTime:
        time = staticmethod(_orig_time.time)

        @staticmethod
        def sleep(s):
            SLEPT.append(s)
            raise KeyboardInterrupt
    fl.time = _StubTime
    rc_o4 = fl.main(["--skip-run", "--no-push", "--interval-h", "0"])
    chk("O4 wait 下限 60s 且 Ctrl+C 回 0", (SLEPT, rc_o4), ([60.0], 0))
finally:
    fl.default_paths, fl.run_round, fl.time = _orig_dp, _orig_rr, _orig_time

npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"\n         got={got!r}\n         exp={exp!r}"))
print(f"feedback_loop selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
