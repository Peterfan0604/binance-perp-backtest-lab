# -*- coding: utf-8 -*-
import json
import math
import os
import shutil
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
import test_run_golden as trg

CASES = []


def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))


SLIP = lt.SLIP
chk("P0 DEFAULTS paper_tca_slippage=False", G.DEFAULTS["paper_tca_slippage"], False)
chk("P0b 全域 SLIP 仍 2bps(本測試的算式基準)", SLIP, 0.0002)

chk("P1 表值 > base → 用表值", G.parse_slip_table({"symbols": {"MUUSDT": {"slippage": 0.001}}}, SLIP), {"MUUSDT": 0.001})
chk("P2 ★ 表值 < base → 夾回 base(只准更保守)", G.parse_slip_table({"symbols": {"MUUSDT": {"slippage": 0.00001}}}, SLIP), {"MUUSDT": SLIP})
chk("P3 壞值全部跳過(None/字串/負/inf/非 dict 列)",
    G.parse_slip_table({"symbols": {"A": {"slippage": None}, "B": {"slippage": "abc"}, "C": {"slippage": -1},
                                    "D": {"slippage": math.inf}, "E": "junk", "F": {"stress_slippage": 0.01},
                                    "G": {"slippage": "0.0005"}}}, SLIP), {"G": 0.0005})
chk("P4 非 dict / 無 symbols / symbols 非 dict → {}",
    (G.parse_slip_table(None, SLIP), G.parse_slip_table({"_meta": {}}, SLIP), G.parse_slip_table({"symbols": []}, SLIP)), ({}, {}, {}))
chk("P5 base 壞值 → {}(寧可不覆蓋)", G.parse_slip_table({"symbols": {"A": {"slippage": 0.001}}}, "x"), {})
chk("P6 與研究端口徑:同一份表、同 base → 同結果(IRENUSDT 0.000631 保留;低者夾回)",
    G.parse_slip_table({"symbols": {"IRENUSDT": {"slippage": 0.000631}, "X": {"slippage": 0.0001}}}, 0.0002),
    {"IRENUSDT": 0.000631, "X": 0.0002})


STOP_KL = trg.mk_klines(close=97.0, high=97.2, low=96.0)
SEED = {"start_equity": 10000.0, "equity": 10000.0,
        "pos": {"A": trg.held_pos(entry_bar=trg.LAST_BAR - trg.BAR_MS)}, "stats": {}}
GOLD = json.load(open(trg.GOLDEN, encoding="utf-8"))
NOTIONAL = 4000.0


class ResearchDir:
    def __init__(self, table):
        self.table = table

    def __enter__(self):
        self.tmp = tempfile.mkdtemp(prefix="pt_tca_")
        os.makedirs(os.path.join(self.tmp, "research_out"), exist_ok=True)
        p = os.path.join(self.tmp, "research_out", "tca_cost_table.json")
        if self.table == "<bad>":
            open(p, "w", encoding="utf-8").write("{ not json")
        elif self.table is not None:
            json.dump(self.table, open(p, "w", encoding="utf-8"))
        self._saved = lt.RESEARCH_DIR
        lt.RESEARCH_DIR = self.tmp
        return self

    def __exit__(self, *a):
        lt.RESEARCH_DIR = self._saved
        shutil.rmtree(self.tmp, ignore_errors=True)


def run(guards, table, mode="paper", **kw):
    with ResearchDir(table):
        if mode == "paper":
            return trg.drive(guards=guards, klines=STOP_KL, seed_state=json.loads(json.dumps(SEED)), **kw)
        return trg.drive(mode=mode, guards=guards, **kw)


def close_ev(res):
    return [e for e in res["events"] if e.get("type") == "close"]


def ev(res, typ):
    return [e for e in res["events"] if e.get("type") == typ]


TABLE = {"_meta": {"default_slippage": 0.0002}, "symbols": {"MUUSDT": {"slippage": 0.001, "stress_slippage": 0.01}}}
ON = dict(trg.RISK_OFF, paper_tca_slippage=True)

off = run(trg.RISK_OFF, TABLE)
pnl_off = close_ev(off)[0]["pnl_est"]
chk("E0 旗標 OFF(表存在)→ 與 golden p03 逐位元相同", trg.diff(GOLD["p03_stop_hit"], off, "p03"), [])
chk("E0b OFF:close 無 slip_used 鍵", "slip_used" in close_ev(off)[0], False)
chk("E0c OFF:不讀表(無 loaded/err 事件)", (ev(off, "paper_slip_table_loaded"), ev(off, "paper_slip_table_err")), ([], []))

on = run(ON, TABLE)
c = close_ev(on)[0]
chk("E1 ON + 表:emit paper_slip_table_loaded n=1", [e["n"] for e in ev(on, "paper_slip_table_loaded")], [1])
chk("E1b ON:close 帶 slip_used=0.001", c.get("slip_used"), 0.001)
chk("E1c ★ ON:pnl_est = OFF − 2·(0.001−SLIP)·notional", round(c["pnl_est"] - pnl_off, 4), round(-2 * (0.001 - SLIP) * NOTIONAL, 4))
chk("E1d ON:計分板 realized 同步用表值", round(on["state"]["stats"]["A"]["realized"], 4), round(c["pnl_est"], 4))
chk("E1e ON:權益同步", round(on["state"]["equity"], 4), round(10000.0 + c["pnl_est"], 4))
chk("E1f ON:其餘 close 欄位與 OFF 相同(只差 pnl_est/equity/slip_used)",
    {k: v for k, v in c.items() if k not in ("pnl_est", "equity", "slip_used")},
    {k: v for k, v in close_ev(off)[0].items() if k not in ("pnl_est", "equity")})
chk("E1g guards_enabled 摘要列出 paper_tca_slippage", "paper_tca_slippage" in on["heartbeat"]["fingerprint"]["guards_enabled"], True)

low = run(ON, {"symbols": {"MUUSDT": {"slippage": 0.00001}}})
chk("E2 ★ 表值低於 SLIP → 夾回 SLIP(只准更保守)", (close_ev(low)[0]["slip_used"], close_ev(low)[0]["pnl_est"]), (SLIP, pnl_off))

other = run(ON, {"symbols": {"BTCUSDT": {"slippage": 0.005}}})
chk("E3 symbol 未列 → SLIP、pnl 同 OFF", (close_ev(other)[0]["slip_used"], close_ev(other)[0]["pnl_est"]), (SLIP, pnl_off))
chk("E3b 表仍算載入(n=1)", [e["n"] for e in ev(other, "paper_slip_table_loaded")], [1])

bad = run(ON, "<bad>")
chk("E4 壞 JSON → paper_slip_table_err(alert-only)、不炸", len(ev(bad, "paper_slip_table_err")), 1)
chk("E4b 壞檔:err 指名檔案與例外型別", ("tca_cost_table.json" in ev(bad, "paper_slip_table_err")[0]["path"],
                                        "JSONDecodeError" in ev(bad, "paper_slip_table_err")[0]["err"]), (True, True))
chk("E4c 壞檔:平倉照常、退回 SLIP", (close_ev(bad)[0]["slip_used"], close_ev(bad)[0]["pnl_est"]), (SLIP, pnl_off))
chk("E4d 壞檔:無 loaded 事件", ev(bad, "paper_slip_table_loaded"), [])

missing = run(ON, None)
chk("E5 缺檔 → paper_slip_table_err、退回 SLIP", (len(ev(missing, "paper_slip_table_err")), close_ev(missing)[0]["pnl_est"]), (1, pnl_off))

def strip_guard_summary(res):
    out = json.loads(json.dumps(res))
    out["events"] = [e for e in out["events"] if e.get("type") != "guards_enabled"]
    for e in out["events"]:
        if e.get("type") == "fingerprint":
            e["guards_enabled"] = []
    out.get("heartbeat", {}).get("fingerprint", {})["guards_enabled"] = []
    return out


with ResearchDir(TABLE):
    r03 = trg.drive(mode="real", guards=dict(trg.RISK_OFF, paper_tca_slippage=True),
                    seed_state={"start_equity": 1000.0, "equity": 1000.0, "pos": {"A": trg.held_pos()}, "stats": {}},
                    bx=trg.FakeBx(pos_amt={}, realized={"reconciled": True, "realized_pnl": 12.0, "commission": 0.5}))
chk("E6 ★ real 模式旗標 ON → 完全不碰(除開機摘要外與 golden r03 逐位元相同)",
    trg.diff(GOLD["r03_bracket_close_poll"], strip_guard_summary(r03), "r03"), [])
chk("E6a real:無 loaded/err 事件、close 無 slip_used",
    (ev(r03, "paper_slip_table_loaded"), ev(r03, "paper_slip_table_err"), "slip_used" in close_ev(r03)[0]), ([], [], False))
with ResearchDir(TABLE):
    r_est = trg.drive(mode="real", guards=dict(trg.RISK_OFF, paper_tca_slippage=True),
                      seed_state={"start_equity": 1000.0, "equity": 1000.0, "pos": {"A": trg.held_pos()}, "stats": {}},
                      bx=trg.FakeBx(pos_amt={}, realized=None))
    r_est_off = trg.drive(mode="real", guards=trg.RISK_OFF,
                          seed_state={"start_equity": 1000.0, "equity": 1000.0, "pos": {"A": trg.held_pos()}, "stats": {}},
                          bx=trg.FakeBx(pos_amt={}, realized=None))
chk("E6b real 估計值路徑(userTrades 對不到)旗標 ON/OFF 逐位元相同(估計用 SLIP,不混 paper 口徑)",
    trg.diff(strip_guard_summary(r_est_off), strip_guard_summary(r_est), "r_est"), [])
chk("E6c real 估計值 pnl_est=-5.6(=用 SLIP 的舊值;表值 0.001 沒漏進來)",
    (close_ev(r_est)[0]["pnl_est"], "slip_used" in close_ev(r_est)[0]), (-5.6, False))

_saved = G.parse_slip_table
try:
    G.parse_slip_table = lambda obj, base: {}
    n1 = run(ON, TABLE)
finally:
    G.parse_slip_table = _saved
chk("N1 注入空表 → pnl 退回 OFF、slip_used=SLIP → 證明 E1 由表值造成",
    (close_ev(n1)[0]["pnl_est"], close_ev(n1)[0]["slip_used"]), (pnl_off, SLIP))
try:
    G.parse_slip_table = lambda obj, base: {"MUUSDT": 0.00001}
    n2 = run(ON, {"symbols": {"MUUSDT": {"slippage": 0.00001}}})
finally:
    G.parse_slip_table = _saved
chk("N2 注入略過夾鉗 → slip_used=0.00001、pnl 比 OFF 樂觀 → 證明 E2 的夾鉗真的在把關",
    (close_ev(n2)[0]["slip_used"], close_ev(n2)[0]["pnl_est"] > pnl_off), (0.00001, True))
n3 = run(ON, TABLE)
chk("N3 還原後回到表值", close_ev(n3)[0]["slip_used"], 0.001)

npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"\n         got={got!r}\n         exp={exp!r}"))
print(f"paper_tca_slip selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
