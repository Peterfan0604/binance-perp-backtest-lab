# -*- coding: utf-8 -*-
import os
import sys
from datetime import datetime, timedelta, timezone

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


class SeqBx(trg.FakeBx):

    def __init__(self, equities, raise_after=None, **kw):
        super().__init__(**kw)
        self.equities = list(equities)
        self.raise_after = raise_after
        self._n = 0

    def account_equity(self):
        self._log("account_equity")
        self._n += 1
        if self.raise_after is not None and self._n > self.raise_after:
            raise RuntimeError("HTTP 500 -> account unavailable")
        return self.equities[min(self._n - 1, len(self.equities) - 1)]


KS = dict(trg.RISK_OFF, pretrade_risk=True, daily_loss_limit_pct=6.0)


def run(equities, live_refresh, ticks=2, raise_after=None):
    return trg.drive(
        mode="real",
        guards=dict(KS, live_equity_refresh=live_refresh),
        seed_state={"start_equity": 1000.0, "equity": 1000.0, "pos": {}, "stats": {}},
        bx=SeqBx(equities, raise_after=raise_after, balance=1000.0),
        ticks=ticks)


def n_equity_calls(res):
    return len([c for c in res["bx_calls"] if c[0] == "account_equity"])


def ks_events(res):
    return [e for e in res["events"] if e.get("type") == "kill_switch"]


FLAT_THEN_CRASH = [1000.0, 1000.0, 900.0]

off = run(FLAT_THEN_CRASH, live_refresh=False)
chk("A1 OFF:account_equity 只在開機呼叫一次", n_equity_calls(off), 1)
chk("A2 OFF:equity 停在開機值(不隨帳戶浮動)", off["state"]["equity"], 1000.0)
chk("A3 OFF:即使帳戶掉 10% 也不斷路(這就是缺陷)", ks_events(off), [])
chk("A4 OFF:heartbeat 顯示未斷路", off["heartbeat"]["kill_switch_tripped"], False)
chk("A5 OFF:heartbeat day_pnl_pct = 0", off["heartbeat"]["day_pnl_pct"], 0.0)


on = run(FLAT_THEN_CRASH, live_refresh=True)
chk("B1 ON:每輪各多一次 account_equity(開機1 + tick2)", n_equity_calls(on), 3)
chk("B2 ON:equity 跟上帳戶即時值", on["state"]["equity"], 900.0)
chk("B3 ON:未實現虧損觸發斷路器", len(ks_events(on)), 1)
chk("B4 ON:斷路事件帶當日損益", ks_events(on)[0]["day_pnl_pct"] if ks_events(on) else None, -10.0)
chk("B5 ON:heartbeat 曝露 tripped", on["heartbeat"]["kill_switch_tripped"], True)
chk("B6 ON:heartbeat 曝露 day_pnl_pct", on["heartbeat"]["day_pnl_pct"], -10.0)
chk("B7 ON:heartbeat 曝露 day_start_equity", on["heartbeat"]["day_start_equity"], 1000.0)

mild = run([1000.0, 1000.0, 970.0], live_refresh=True)
chk("B8 ON:-3% 未達門檻 → 不斷路", ks_events(mild), [])
chk("B9 ON:-3% heartbeat tripped=False", mild["heartbeat"]["kill_switch_tripped"], False)

edge = run([1000.0, 1000.0, 940.0], live_refresh=True)
chk("B10 ON:恰好 -6% → 斷路(<= 語意)", len(ks_events(edge)), 1)


chk("C1 同一走勢:OFF 斷路次數 0、ON 斷路次數 1",
    (len(ks_events(off)), len(ks_events(on))), (0, 1))


bad = run(FLAT_THEN_CRASH, live_refresh=True, raise_after=1)
chk("D1 refresh 失敗 → emit equity_refresh_err",
    any(e.get("type") == "equity_refresh_err" for e in bad["events"]), True)
chk("D2 refresh 失敗 → 沿用開機權益,不崩", bad["state"]["equity"], 1000.0)
chk("D3 refresh 失敗 → 主迴圈仍寫出 heartbeat", bool(bad["heartbeat"].get("ts")), True)
chk("D4 refresh 失敗 → 不誤觸斷路器", ks_events(bad), [])


norisk = trg.drive(
    mode="real", guards=dict(trg.RISK_OFF, live_equity_refresh=True),
    seed_state={"start_equity": 1000.0, "equity": 1000.0, "pos": {}, "stats": {}},
    bx=SeqBx(FLAT_THEN_CRASH, balance=1000.0), ticks=2)
chk("E1 pretrade_risk=OFF 仍每輪 refresh(開機1 + 2輪)", n_equity_calls(norisk), 3)
chk("E1b pretrade_risk=OFF → heartbeat 權益仍跟上帳戶即時值", norisk["heartbeat"]["equity"], 900.0)
chk("E1c pretrade_risk=OFF → 斷路器仍不判定(只是顯示變即時,不會誤觸)", ks_events(norisk), [])
chk("E2 pretrade_risk=OFF → heartbeat day_pnl_pct=None(斷路器未生效)",
    norisk["heartbeat"]["day_pnl_pct"], None)

norefresh = trg.drive(
    mode="real", guards=dict(trg.RISK_OFF, live_equity_refresh=False),
    seed_state={"start_equity": 1000.0, "equity": 1000.0, "pos": {}, "stats": {}},
    bx=SeqBx(FLAT_THEN_CRASH, balance=1000.0), ticks=2)
chk("E1d 旗標 OFF → 只有開機那一次(不因解耦而多花權重)", n_equity_calls(norefresh), 1)
chk("E1e 旗標 OFF → heartbeat 權益停在開機值", norefresh["heartbeat"]["equity"], 1000.0)

paper = trg.drive(guards=dict(KS, live_equity_refresh=True), ticks=2)
chk("E3 paper → 無 bx,不 refresh、不崩", paper["heartbeat"]["kill_switch_tripped"], False)
chk("E4 paper → day_pnl_pct=None(斷路器僅 real 生效)", paper["heartbeat"]["day_pnl_pct"], None)

chk("E5 DEFAULTS 為 OFF(default-safe)", G.DEFAULTS["live_equity_refresh"], False)


chk("F1 heartbeat 曝露 equity_src=api(真的從交易所讀到)", on["heartbeat"].get("equity_src"), "api")
chk("F1b heartbeat 曝露 equity_ts(非 None)", bool(on["heartbeat"].get("equity_ts")), True)
chk("F1c 固定時鐘下 equity_age_s=0.0(剛抓的)", on["heartbeat"].get("equity_age_s"), 0.0)
chk("F1d state 同步記下取得時刻(跨重啟仍知道是何時抓的)", bool(on["state"].get("equity_ts")), True)

chk("F2 refresh 失敗 → 權益沿用舊值", bad["heartbeat"]["equity"], 1000.0)
chk("F2b refresh 失敗 → src 仍是上次成功那次的 api(沒有謊稱新鮮的第二種來源)",
    bad["heartbeat"].get("equity_src"), "api")

chk("F3 paper → src 標為 paper_sim(模擬累加,非交易所讀值)",
    paper["heartbeat"].get("equity_src"), "paper_sim")

_probe = {}
lt._stamp_equity(_probe, 123.45, "api")
chk("F4 _stamp_equity 寫入 值/時刻/來源 三件",
    (_probe["equity"], bool(_probe["equity_ts"]), _probe["equity_src"]), (123.45, True, "api"))
_2h_ago = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
chk("F5 _iso_age_s 算得出年齡(2 小時前 → 7200s±5)",
    abs((lt._iso_age_s(_2h_ago) or 0) - 7200.0) < 5.0, True)
chk("F6 _iso_age_s(None) → None(從未抓到就說不知道,不編一個 0)", lt._iso_age_s(None), None)
chk("F6b _iso_age_s(壞字串) → None", lt._iso_age_s("not-a-timestamp"), None)


_orig = lt._refresh_equity
try:
    lt._refresh_equity = lambda ctx: None
    neutered = run(FLAT_THEN_CRASH, live_refresh=True)
    still_trips = bool(ks_events(neutered))
finally:
    lt._refresh_equity = _orig
chk("NEG 癱瘓 _refresh_equity → 不再斷路(證明 B3 由它造成,非恆真)", still_trips, False)

npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"\n         got={got!r}\n         exp={exp!r}"))
print(f"live_equity selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
