# -*- coding: utf-8 -*-
import os, sys, types, time as _time
from datetime import datetime, timezone
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd
import live_trader as lt
import pt_guards as G
import qr_core as C
lt.time = types.SimpleNamespace(time=_time.time, sleep=lambda s: None)

CASES = []
def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))

def _ms(y, mo, d, hh, mm=0, ss=0, us=0):
    return int(datetime(y, mo, d, hh, mm, ss, us, tzinfo=timezone.utc).timestamp() * 1000)

H = 3_600_000
THU14 = _ms(2026, 7, 23, 14) - 1
SAT15 = _ms(2026, 7, 25, 15) - 1
MON01 = _ms(2026, 7, 27, 1) - 1
FRI14 = _ms(2026, 7, 24, 14) - 1
MON03 = _ms(2026, 7, 27, 3) - 1

SETTLED = []
lt._settle_close = lambda ctx, sid, sym, pos, pos_ps, exit_px, reason: SETTLED.append((sid, reason))
EV = []

class FakeBx:
    def __init__(self):
        self.calls = []
    def position(self, sym, ps=None):
        self.calls.append("position"); return 1.0, 100.0
    def cancel_all(self, sym):
        self.calls.append("cancel_all"); return {}
    def cancel_algos(self, sym, ps=None):
        self.calls.append("cancel_algos"); return {}
    def close_market(self, sym, side, qty, ps=None, client_id=None):
        self.calls.append("close_market"); return {"status": "FILLED"}

def mkpos(entry_bar):
    return {"dir": 1, "symbol": "SOXLUSDT", "entry": 100.0, "sl": 1.0, "tp": None, "qty": 1.0,
            "notional": 100.0, "entry_bar": entry_bar, "ps": None, "atr": 1.0, "ext": 100.0,
            "exit_mode": "fixed", "be_trigger": 0.0, "trail_k": 0.0}

DF = pd.DataFrame([dict(open=100.0, high=100.5, low=99.5, close=100.0),
                   dict(open=100.0, high=100.5, low=99.5, close=100.0)])
FILT = (0.001, 0.001, 0.01)

def run_mng(spec, pos, bar_t, mode="real", bx=None):
    ctx = types.SimpleNamespace(st={"pos": {}}, guards=dict(G.DEFAULTS), emit=EV.append,
                                webhook="", bx=bx, mode=mode)
    return lt._manage_position(ctx, spec.get("id", "L"), spec, pos, DF, 100.0, bar_t, H, FILT, {})

SPEC_OFF = {"id": "SUPERTREND_SOXLUSDT_1h", "symbol": "SOXLUSDT", "timeframe": "1h",
            "strategy": "supertrend", "max_hold_bars": 5}
SPEC_ON = dict(SPEC_OFF, dead_zone_calendar="us_weekend")

SETTLED.clear(); EV.clear(); bx = FakeBx()
pos, ab = run_mng(SPEC_OFF, mkpos(THU14), THU14 + 5 * H, "real", bx)
chk("T1 無key平日到期→pos=None", pos is None, True)
chk("T1 reason=time_stop", SETTLED and SETTLED[-1][1] == "time_stop", True)
chk("T1 call序=position,cancel_all,cancel_algos,close_market",
    bx.calls, ["position", "cancel_all", "cancel_algos", "close_market"])

SETTLED.clear(); bx = FakeBx()
pos, _ = run_mng(SPEC_OFF, mkpos(THU14), SAT15, "real", bx)
chk("T2 無key週六仍砍(舊行為釘板)", (pos is None, SETTLED[-1][1]), (True, "time_stop"))

SETTLED.clear(); EV.clear(); bx = FakeBx()
p3 = mkpos(THU14)
pos, _ = run_mng(SPEC_ON, p3, SAT15, "real", bx)
defer1 = [e for e in EV if e.get("type") == "time_stop_deferred"]
chk("T3 帶key週六不砍", (pos is not None, len(SETTLED)), (True, 0))
chk("T3 無平倉API呼叫", [c for c in bx.calls if c != "position"], [])
chk("T3 deferred事件單次", len(defer1), 1)
pos, _ = run_mng(SPEC_ON, p3, SAT15, "real", bx)
chk("T3 同棒重入不重複事件", len([e for e in EV if e.get("type") == "time_stop_deferred"]), 1)

SETTLED.clear(); bx = FakeBx()
pos, _ = run_mng(SPEC_ON, mkpos(THU14), MON01, "real", bx)
chk("T4 週一首活棒補刀", (pos is None, SETTLED[-1][1]), (True, "time_stop"))

SPEC_ON10 = dict(SPEC_ON, max_hold_bars=10)
SPEC_OFF10 = dict(SPEC_OFF, max_hold_bars=10)
SETTLED.clear(); bx = FakeBx()
pos, _ = run_mng(SPEC_ON10, mkpos(FRI14), MON03, "real", bx)
chk("T5 帶key活棒9<10→不砍", (pos is not None, len(SETTLED)), (True, 0))
SETTLED.clear(); bx = FakeBx()
pos, _ = run_mng(SPEC_OFF10, mkpos(FRI14), MON03, "real", bx)
chk("T5 無key wall-clock 61>=10→砍(對照)", pos is None, True)
chk("T5 qr_core.held_live_bars=9", C.held_live_bars(FRI14, MON03, H), 9)

WK = dict(G.DEFAULTS, weekend_no_new=True)
allsame = True
for y, mo, d, hh, mm in [(2026, 7, 24, 19, 59), (2026, 7, 24, 20, 0), (2026, 7, 25, 3, 0),
                         (2026, 7, 26, 23, 59), (2026, 7, 27, 0, 0), (2026, 7, 22, 12, 0)]:
    dt = datetime(y, mo, d, hh, mm, tzinfo=timezone.utc)
    a = C.is_weekend_dead_zone_ms(int(dt.timestamp() * 1000))
    b = G.weekend_block(dt, WK)
    allsame &= (a == b)
chk("T6 qr_core==pt_guards 邊界表", allsame, True)

def _warns(specs, guards=None, wknd=None):
    out = []
    lt.validate_champion_specs(specs, out.append, guards=guards, weekend_lane_ids=wknd)
    return [w["check"] for w in out if w["check"].startswith("dead_zone")]
chk("T7 壞值→warn", _warns([dict(SPEC_ON, dead_zone_calendar="martian")]),
    ["dead_zone_unknown_value"])
chk("T7 進場面不對稱→warn", _warns([SPEC_ON], guards=dict(G.DEFAULTS, weekend_no_new=False)),
    ["dead_zone_entry_asymmetry"])
chk("T7 週末lane誤帶key→warn", _warns([dict(SPEC_ON, id="RSI2_BTCUSDT_1d_WKND")],
                                       guards=WK, wknd={"RSI2_BTCUSDT_1d_WKND"}),
    ["dead_zone_on_weekend_lane"])
chk("T7 乾淨spec+weekend_no_new=ON→零warn", _warns([SPEC_ON], guards=WK), [])
chk("T7 無key spec→零warn", _warns([SPEC_OFF], guards=dict(G.DEFAULTS)), [])

_saved = lt._QR_HAS_DZ
lt._QR_HAS_DZ = False
SETTLED.clear(); bx = FakeBx()
pos, _ = run_mng(SPEC_ON, mkpos(THU14), SAT15, "real", bx)
chk("T8 stale降級→週六照砍(舊式)", pos is None, True)
chk("T8 stale→startup warn", _warns([SPEC_ON], guards=WK), ["dead_zone_qr_core_stale"])
lt._QR_HAS_DZ = _saved

SETTLED.clear(); EV.clear()
pos, _ = run_mng(SPEC_ON, mkpos(THU14), SAT15, "paper", None)
chk("T9 paper週六不砍", (pos is not None, len(SETTLED)), (True, 0))
pos, _ = run_mng(SPEC_ON, mkpos(THU14), MON01, "paper", None)
chk("T9 paper週一補刀", (pos is None, SETTLED[-1][1]), (True, "time_stop"))

neg = (C.held_live_bars(FRI14, MON03, H) != 61)
npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f" got={got!r} exp={exp!r}"))
print(f"  [{'PASS' if neg else 'FAIL'}] neg-control(活棒計數若=wall-clock 61 必翻紅)")
total = len(CASES) + 1
allok = (npass == len(CASES)) and neg
print(f"deadzone_wiring selftest: {npass + (1 if neg else 0)}/{total} 通過")
print("  結論:", "OK [OK]" if allok else "FAILED [X]")
sys.exit(0 if allok else 1)
