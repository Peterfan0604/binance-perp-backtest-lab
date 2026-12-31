# -*- coding: utf-8 -*-
import os
import sys
import types
from datetime import datetime, timedelta, timezone

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

_d = types.ModuleType("discord")
_d.Intents = type("Intents", (), {"default": staticmethod(lambda: types.SimpleNamespace(message_content=False))})
_ac = types.ModuleType("discord.app_commands")
_d.app_commands = _ac
_ext = types.ModuleType("discord.ext")
_cmds = types.ModuleType("discord.ext.commands")
_cmds.Bot = object
_ext.commands = _cmds
_d.ext = _ext
sys.modules["discord"], sys.modules["discord.app_commands"] = _d, _ac
sys.modules["discord.ext"], sys.modules["discord.ext.commands"] = _ext, _cmds

import discord_bot as db

CASES = []


def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))


NOW = datetime(2026, 7, 26, 12, 0, 0, tzinfo=timezone.utc)


def ago(**kw):
    return (NOW - timedelta(**kw)).isoformat()


def hb(**kw):
    base = {"ts": ago(seconds=5), "mode": "real", "equity": 103.79,
            "equity_ts": ago(seconds=5), "equity_src": "api", "equity_age_s": 0.4,
            "day_start_equity": 100.0, "bot_day_pnl_usdt": 0.0, "bot_day_limit_usdt": 6.2272,
            "kill_switch_tripped": False, "bot_kill_switch_tripped": False,
            "open": [], "scoreboard": {}}
    base.update(kw)
    return base


def eq_line(**kw):
    return db.format_equity(hb(**kw), now=NOW)


fresh = eq_line()
chk("A1 新鮮:數字照印", "103.79 USDT" in fresh, True)
chk("A2 新鮮:標為即時", "即時" in fresh, True)
chk("A3 新鮮:附上多久前讀到", "5 秒前" in fresh, True)
chk("A4 新鮮:不掛警示旗", "⚠️" in fresh, False)


stale = eq_line(equity_ts=ago(hours=2, minutes=5))
chk("B1 陳舊:仍印出最近一次抓到的值", "103.79 USDT" in stale, True)
chk("B2 陳舊:明說非即時", "非即時" in stale, True)
chk("B3 陳舊:掛警示旗", "⚠️" in stale, True)
chk("B4 陳舊:講清楚是多久以前的", "2 小時 5 分前" in stale, True)

very_stale = eq_line(equity_ts=ago(days=3, hours=4))
chk("B5 三天前的值:天數講出來", "3 天 4 小時前" in very_stale, True)


chk("C1 同一個 103.79,新鮮 vs 陳舊的呈現不同", fresh == stale, False)


est = eq_line(equity_src="estimate", equity_ts=ago(seconds=5))
chk("D1 推估值:標為推估、不謊稱即時", ("推估" in est and "即時 ·" not in est), True)
chk("D2 推估值:掛警示旗", "⚠️" in est, True)

pap = eq_line(equity_src="paper_sim", mode="paper")
chk("D3 paper:標明是模擬帳、非交易所讀值", "paper 模擬帳" in pap, True)
chk("D4 paper:不宣稱『即時讀到』(它根本沒讀交易所)", "讀到" in pap, False)

old = eq_line(equity_ts=None, equity_src=None, equity_age_s=None)
chk("D5 無時戳無來源:明說不明,不假裝即時", "來源不明" in old, True)
chk("D6 無時戳無來源:數字照樣印出來(不是把資訊藏起來)", "103.79 USDT" in old, True)


alive = db.format_status(hb(), now=NOW)
chk("E1 heartbeat 新鮮:不掛停更警示", "未更新" in alive, False)
chk("E2 heartbeat 新鮮:標題附上心跳年齡", "5 秒前" in alive.splitlines()[0], True)

dead = db.format_status(hb(ts=ago(hours=6), equity_ts=ago(hours=6)), now=NOW)
chk("E3 heartbeat 停更 6 小時:明講 live_trader 可能已停止", "可能已停止" in dead, True)
chk("E4 heartbeat 停更:警示排在第二行(標題之後、數字之前)",
    "未更新" in dead.splitlines()[1], True)
chk("E5 heartbeat 停更:權益同時被標為非即時", "非即時" in dead, True)


chk("F1 fmt_ago(None) → 時間不明(不編一個 0 秒)", db.fmt_ago(None), "時間不明")
chk("F2 fmt_ago(0) → 0 秒前", db.fmt_ago(0), "0 秒前")
chk("F3 fmt_ago(負數) 夾到 0(時鐘小幅倒退不該印負數)", db.fmt_ago(-3), "0 秒前")
chk("F4 fmt_ago(90) → 1 分 30 秒前", db.fmt_ago(90), "1 分 30 秒前")
chk("F5 _secs(壞字串) → None", db._secs("not-a-timestamp"), None)
chk("F6 _secs(None) → None", db._secs(None), None)
chk("F7 _secs 無時區時戳視為 UTC(不因缺 tz 就崩)",
    round(db._secs("2026-07-26T11:59:00", now=NOW)), 60)

full = db.format_status(hb(open=["LANE_A"], scoreboard={"LANE_A": {"closed": 2, "wins": 1, "realized": 1.5}}),
                        now=NOW)
for _k in ("live_trader", "今日 Bot P&L", "持倉 lanes", "Kill-switch", "LANE_A"):
    chk(f"F8 既有欄位仍在:{_k}", _k in full, True)
chk("F9 heartbeat 不存在 → 原訊息不變", db.format_status(None), "❓ Heartbeat 檔不存在（live_trader 可能尚未啟動）")
chk("F10 讀檔失敗 → 原訊息不變", db.format_status({"_err": "boom"}), "⚠️ 讀取 heartbeat 失敗：boom")


_orig = db.EQUITY_FRESH_S
try:
    db.EQUITY_FRESH_S = 1e9
    neutered = db.format_equity(hb(equity_ts=ago(hours=2, minutes=5)), now=NOW)
finally:
    db.EQUITY_FRESH_S = _orig
chk("NEG 門檻放到無限大 → 2 小時前的值被講成即時(證明 B2 由門檻造成,非恆真)",
    "非即時" in neutered, False)

npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"\n         got={got!r}\n         exp={exp!r}"))
print(f"discord_status selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
