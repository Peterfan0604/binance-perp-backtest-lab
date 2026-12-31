# -*- coding: utf-8 -*-
import os, sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pt_wsklines as W

CASES = []
def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))

FR = ["open_time", "open", "high", "low", "close", "volume", "close_time"]


def ws_frame(t, T, o, h, l, c, v, closed, sym="MUUSDT", itv="15m"):
    return {"e": "kline", "s": sym,
            "k": {"t": t, "T": T, "i": itv, "o": str(o), "h": str(h), "l": str(l),
                  "c": str(c), "v": str(v), "x": bool(closed)}}


forming = W.reduce_kline_event(ws_frame(1000, 1899, 10, 12, 9, 11, 100, closed=False))
closed = W.reduce_kline_event(ws_frame(1000, 1899, 10, 12, 9, 11.5, 120, closed=True))
chk("forming closed flag False", forming["closed"], False)
chk("closed closed flag True", closed["closed"], True)

buf = []
buf, ch_forming = W.merge_closed_bar(buf, forming["bar"] if forming["closed"] else None)
chk("forming NOT merged (no change)", (ch_forming, len(buf)), (False, 0))
buf, ch_closed = W.merge_closed_bar(buf, closed["bar"] if closed["closed"] else None)
chk("closed merged (buf grows)", (ch_closed, len(buf)), (True, 1))
buf_bad = []
buf_bad, _ = W.merge_closed_bar(buf_bad, forming["bar"])
chk("FAIL-INJECT: forming-if-merged grows to 1 (proves gate matters)", len(buf_bad), 1)

try:
    import pandas as pd
    rest_raw = [[1000, "10", "12", "9", "11.5", "120", 1899, "x", "x", "x", "x", "x"]]
    rest_df = pd.DataFrame(rest_raw, columns=FR + ["qv", "n", "tb", "tq", "ig"])[FR].copy()
    for c in ["open", "high", "low", "close", "volume"]:
        rest_df[c] = rest_df[c].astype(float)
    rest_df["open_time"] = rest_df["open_time"].astype("int64")
    rest_df["close_time"] = rest_df["close_time"].astype("int64")
    ws_df = W.bars_to_df(buf)
    pc = W.parity_check(ws_df, rest_df)
    chk("parity WS==REST bit-identical", (pc["ok"], pc["compared"], pc["mismatches"]), (True, 1, []))
    bad = rest_df.copy(); bad.loc[0, "close"] = 11.5000001
    pcb = W.parity_check(ws_df, bad)
    chk("FAIL-INJECT: 1-tick close diff → parity NOT ok", (pcb["ok"], len(pcb["mismatches"])), (False, 1))
    bad2 = rest_df.copy(); bad2.loc[0, "close_time"] = 1900
    chk("FAIL-INJECT: close_time diff → parity NOT ok", W.parity_check(ws_df, bad2)["ok"], False)
    HAVE_PD = True
except ImportError:
    chk("parity (pandas absent — skipped)", True, True)
    HAVE_PD = False


class FakeBar:
    def __init__(self, ot, o, h, l, c, v, ct):
        self.open_time, self.open, self.high, self.low = ot, o, h, l
        self.close, self.volume, self.close_time = c, v, ct

class FakeDF:
    def __init__(self, rows): self._rows = rows
    def itertuples(self, index=False): return iter(self._rows)

def make_fake_rest(seed_rows):
    calls = {"n": 0}
    def _f(sym, itv, limit):
        calls["n"] += 1
        return FakeDF([FakeBar(*r) for r in seed_rows])
    return _f, calls


rows = [(i * 100, 1.0, 2.0, 0.5, 1.0 + i, 10.0, i * 100 + 99) for i in range(5)]
rest_fetch, calls = make_fake_rest(rows)
mgr = W.WSKlineManager([("MUUSDT", "15m")], rest_fetch, maxlen=400)

chk("unseeded → get_klines_df None", mgr.get_klines_df("MUUSDT", "15m"), None)

mgr.seed()
mgr._last_msg[("MUUSDT", "15m")] = 1000.0
if HAVE_PD:
    df_after = mgr.get_klines_df("MUUSDT", "15m", now=1000.0)
    chk("seeded+fresh → DataFrame not None", df_after is not None, True)
    chk("seeded+fresh → 5 bars", (len(df_after) if df_after is not None else -1), 5)
    chk("seeded+fresh → last open_time monotonic tail", int(df_after["open_time"].iloc[-1]), 400)
else:
    chk("seeded (no pandas — buffer len via internal)", len(mgr._buf[("MUUSDT", "15m")]), 5)

chk("WS stale (200s>90) → None (REST fallback)", mgr.get_klines_df("MUUSDT", "15m", now=1000.0 + 200.0), None)
chk("WS boundary (exactly 90s) → still fresh (not None)",
    mgr.get_klines_df("MUUSDT", "15m", now=1000.0 + 90.0) is not None, True)
mgrN_fetch, _ = make_fake_rest(rows)
mgrN = W.WSKlineManager([("MUUSDT", "15m")], mgrN_fetch, maxlen=400)
mgrN.seed()
chk("seeded but never-connected (no WS frame) → None", mgrN.get_klines_df("MUUSDT", "15m", now=5000.0), None)
chk("FAIL-INJECT: stale must be None (a gate-less impl would return df here)",
    mgr.get_klines_df("MUUSDT", "15m", now=1000.0 + 999.0) is None, True)
chk("is_fresh None→False", W.is_fresh(None, 100.0, 90.0), False)
chk("is_fresh 90s boundary→True", W.is_fresh(0.0, 90.0, 90.0), True)
chk("is_fresh 91s→False", W.is_fresh(0.0, 91.0, 90.0), False)

gap_buf = [{"open_time": r[0], "open": r[1], "high": r[2], "low": r[3],
            "close": r[4], "volume": r[5], "close_time": r[6]} for r in rows[:3]]
for r in rows:
    gap_buf, _ = W.merge_closed_bar(gap_buf, {"open_time": r[0], "open": r[1], "high": r[2],
                                              "low": r[3], "close": r[4], "volume": r[5], "close_time": r[6]})
ots = [b["open_time"] for b in gap_buf]
chk("reconnect re-seed → no gap (5 bars)", len(gap_buf), 5)
chk("reconnect re-seed → monotonic increasing", ots == sorted(set(ots)) and ots == [0, 100, 200, 300, 400], True)
chk("FAIL-INJECT: dropping a bar breaks the 5-count", len(gap_buf[:-1]) == 5, False)

one_fetch, _ = make_fake_rest([(0, 1.0, 1.0, 1.0, 1.0, 1.0, 99)])
mgr1 = W.WSKlineManager([("MUUSDT", "15m")], one_fetch, maxlen=400)
mgr1.seed()
mgr1._last_msg[("MUUSDT", "15m")] = 1000.0
chk("buf<2 (fresh) → get_klines_df None (fallback REST)", mgr1.get_klines_df("MUUSDT", "15m", now=1000.0), None)

if HAVE_PD:
    mgr2 = W.WSKlineManager([("MUUSDT", "15m")], rest_fetch, maxlen=400)
    mgr2.seed()
    mgr2._last_msg[("MUUSDT", "15m")] = 1000.0
    with mgr2._lock:
        mgr2._forming[("MUUSDT", "15m")] = {"open_time": 500, "open": 1.0, "high": 2.0,
                                            "low": 0.5, "close": 9.9, "volume": 1.0, "close_time": 599}
    df3 = mgr2.get_klines_df("MUUSDT", "15m", now=1000.0)
    chk("forming appended → tail is forming bar", int(df3["open_time"].iloc[-1]), 500)
    chk("forming appended → iloc[-2] is last CLOSED bar", int(df3["open_time"].iloc[-2]), 400)
    chk("FAIL-INJECT: -2 must stay last-closed (400) not forming (500)", int(df3["open_time"].iloc[-2]) == 500, False)


class _WSAlive:
    def ping(self):
        return None
class _WSDead:
    def ping(self):
        raise OSError("socket dead")
chk("idle timeout: ping ok -> continue (no reconnect)", W.on_idle_timeout(_WSAlive()), "continue")
chk("idle timeout: ping fails -> reconnect (real death)", W.on_idle_timeout(_WSDead()), "reconnect")
chk("FAIL-INJECT: alive ping must NOT be reconnect", W.on_idle_timeout(_WSAlive()) == "reconnect", False)


npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    if not ok:
        print(f"  [FAIL] {label}: got={got!r} exp={exp!r}")
print(f"test_pt_wsklines: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
