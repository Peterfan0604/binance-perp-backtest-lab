# -*- coding: utf-8 -*-
import json, os, sys, tempfile
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tca_slippage as T

FAILS, NPASS = [], [0]


def ok(cond, msg):
    if cond:
        NPASS[0] += 1
    else:
        FAILS.append(msg)


def _mklog(lines):
    fd, p = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for x in lines:
            f.write((x if isinstance(x, str) else json.dumps(x)) + "\n")
    return p


log_a = _mklog([
    {"type": "open", "lane": "L1", "symbol": "AAAUSDT", "dir": 1,
     "intended_entry": 100.0, "entry": 100.1, "qty": 1, "sl": 95.0, "ts": "2026-07-01T00:00:00+00:00"},
    {"type": "open", "lane": "L2", "symbol": "AAAUSDT", "dir": -1,
     "intended_entry": 100.0, "entry": 100.1, "qty": 1, "sl": 105.0, "ts": "2026-07-01T01:00:00+00:00"},
    "{not json",
    {"type": "open", "lane": "L3", "symbol": "BBBUSDT", "dir": 1,
     "intended_entry": 0, "entry": 1.0, "qty": 1, "ts": "x"},
])
slips = T.entry_slips_from_log(log_a)
ok(len(slips) == 2, "A1: 2 筆有效 open(壞行/零 intended 略過)")
ok(abs(slips[0][1] - 0.001) < 1e-12, "A2: 多單 +10bps 不利")
ok(abs(slips[1][1] + 0.001) < 1e-12, "A3: 空單成交價高於 intended = 有利(−10bps)")

rep = T.summarize([("S", 0.0010, None)] * T.MIN_N + [("T", 0.0010, None)] * (T.MIN_N - 1))
ok(rep["S"]["n"] == T.MIN_N and "p50_bps" in rep["S"], "A4: summarize 含 p50/mean/p90 統計")
ok(rep["T"]["n"] == T.MIN_N - 1, "A5: 小樣本仍有統計,建議值邏輯在 build_cost_table")

entry_rep = T.summarize([("S", 0.0010, None)] * T.MIN_N + [("T", 0.0010, None)] * 2)
exit_rep = T.summarize_exits([("S", 0.0020, "bracket")] * T.MIN_N)
tab = T.build_cost_table(entry_rep, exit_rep, "src")
ok("S" in tab["symbols"] and "T" not in tab["symbols"], "C1: 成本表只收兩腿都夠樣本的 symbol(T 進場 n=2<MIN_N)")
_sp50e = max(entry_rep["S"]["p50_bps"], 0.0)
_sp50x = max(exit_rep["S"]["p50_bps"], 0.0)
_expected = max(T.DEFAULT_SLIP * 1e4, (_sp50e + _sp50x) / 2)
ok(abs(tab["symbols"]["S"]["slippage"] * 1e4 - _expected) < 0.01, "C2: per-side = max(預設, (entry p50⁺+exit p50⁺)/2)")
ok(tab["symbols"]["S"]["slippage"] >= T.DEFAULT_SLIP, "C3: 表內建議值不低於全域預設(不得更樂觀)")
ok("_meta" in tab and "method" in tab["_meta"], "C4: 表帶 provenance meta")

entry_neg = T.summarize([("N", -0.0020, None)] * T.MIN_N)
exit_neg = T.summarize_exits([("N", -0.0020, "bracket")] * T.MIN_N)
tab_neg = T.build_cost_table(entry_neg, exit_neg, "src")
ok("N" not in tab_neg["symbols"], "C5: 兩腿 p50 都負(有利) → 不進表(成本=0≤預設,不輸出)")

TAKER = T.TAKER
entry, qty, sl_final, true_exit = 100.0, 10.0, 95.0, 94.5
realized = (true_exit - entry) * qty
comm = TAKER * (entry + true_exit) * qty
pnl = realized - comm
log_b = _mklog([
    {"type": "open", "lane": "L1", "symbol": "CCCUSDT", "dir": 1, "entry": entry, "qty": qty,
     "sl": 90.0, "tp": None, "ts": "2026-07-01T00:00:00+00:00"},
    {"type": "trail", "lane": "L1", "symbol": "CCCUSDT", "new_sl": sl_final},
    {"type": "close", "lane": "L1", "symbol": "CCCUSDT", "reason": "bracket",
     "pnl_actual": True, "pnl": round(pnl, 6), "funding": 0.0, "ts": "2026-07-01T02:00:00+00:00"},
    {"type": "open", "lane": "L2", "symbol": "CCCUSDT", "dir": 1, "entry": entry, "qty": qty,
     "sl": 95.0, "tp": None, "ts": "2026-07-01T03:00:00+00:00"},
    {"type": "close", "lane": "L2", "symbol": "CCCUSDT", "reason": "bracket",
     "pnl_actual": False, "pnl_est": -1.0, "funding": 0.0, "ts": "2026-07-01T04:00:00+00:00"},
    {"type": "open", "lane": "L3", "symbol": "CCCUSDT", "dir": 1, "entry": entry, "qty": qty,
     "sl": 95.0, "tp": None, "ts": "2026-07-01T05:00:00+00:00"},
    {"type": "close", "lane": "L3", "symbol": "CCCUSDT", "reason": "time_stop",
     "pnl_actual": True, "pnl": -3.0, "funding": 0.0, "ts": "2026-07-01T06:00:00+00:00"},
    {"type": "open", "lane": "L4", "symbol": "CCCUSDT", "dir": 1, "entry": entry, "qty": qty,
     "sl": 95.0, "tp": 110.0, "ts": "2026-07-01T07:00:00+00:00"},
    {"type": "close", "lane": "L4", "symbol": "CCCUSDT", "reason": "bracket",
     "pnl_actual": True, "pnl": (110.0 - entry) * qty - TAKER * (entry + 110.0) * qty,
     "funding": 0.0, "ts": "2026-07-01T08:00:00+00:00"},
])
pairs = T.pair_exits_from_log(log_b)
ok(len(pairs) == 3, "B1: 配對 3 筆(pnl_actual=false 排除;time_stop/tp 留待歸類層過濾)")
ok(abs(pairs[0]["sl"] - sl_final) < 1e-12, "B2: trail 事件重建平倉當下停損位(90→95)")
ests = T.exit_estimates(pairs)
ok(len(ests) == 1, "B3: 只有 bracket+貼近停損者歸類 stop(time_stop/tp 腿排除)")
true_slip = (sl_final - true_exit) / sl_final
ok(abs(ests[0][1] - true_slip) < 1e-5, "B4: 反推+手續費補回 ≈ 真實滑價(50bps/95),殘差 <0.1bp")

ests_no_comm = T.exit_estimates(pairs, taker=0.0)
ok(abs(ests_no_comm[0][1] - true_slip) > 1e-4, "FI1: taker=0 時滑價偏差 >1bp = 手續費補回確實生效")

exit_rep = T.summarize_exits(ests)
ok(exit_rep["CCCUSDT"]["n"] == 1 and abs(exit_rep["CCCUSDT"]["p50_bps"] - true_slip * 1e4) < 0.1,
   "B5: 出場腿統計 bps 正確")


ok(T.entry_slips_from_log(os.path.join(HERE, "__no_such__.jsonl")) == [], "N1: 缺檔回空")
ok(T.pair_exits_from_log(os.path.join(HERE, "__no_such__.jsonl")) == [], "N2: 缺檔回空")

for p in (log_a, log_b):
    try:
        os.remove(p)
    except OSError:
        pass

if FAILS:
    print(f"test_tca_slippage: FAIL ({len(FAILS)} 不過 / {NPASS[0]} 通過)")
    for f in FAILS:
        print("  X " + f)
    sys.exit(1)
print(f"test_tca_slippage: {NPASS[0]}/{NPASS[0]} 通過")
print("  結論: OK [OK]")
sys.exit(0)
