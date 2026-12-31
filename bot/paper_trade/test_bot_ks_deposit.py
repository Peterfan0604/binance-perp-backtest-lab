# -*- coding: utf-8 -*-
import os
import sys
from datetime import datetime, timezone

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


def T(income, asset="USDT", itype="TRANSFER"):
    return {"incomeType": itype, "asset": asset, "income": income, "time": trg.FIXED_MS}


chk("P1 net:入 500", G.net_usdt_transfers([T("500")]), (500.0, []))
chk("P2 net:入 500 出 100 → 淨 400", G.net_usdt_transfers([T("500"), T("-100")]), (400.0, []))
chk("P3 net:非 USDT 不計入但回報", G.net_usdt_transfers([T("500"), T("0.1", asset="BTC")]),
    (500.0, ["BTC"]))
chk("P4 net:income 欄位壞掉 → skipped 不當 0", G.net_usdt_transfers([{"incomeType": "TRANSFER",
    "asset": "USDT", "income": "abc"}]), (0.0, ["USDT"]))
chk("P5 net:非 TRANSFER 列/非 dict 列直接跳過",
    G.net_usdt_transfers([T("9", itype="REALIZED_PNL"), "junk", None]), (0.0, []))
chk("P6 net:空/None → (0, [])", G.net_usdt_transfers(None), (0.0, []))

chk("P7 base:素基準", G.effective_bot_base({"equity_open": 100.0}), 100.0)
chk("P8 base:入金放寬", G.effective_bot_base({"equity_open": 100.0, "transfer_net": 500.0}), 600.0)
chk("P9 base:出金收緊", G.effective_bot_base({"equity_open": 100.0, "transfer_net": -40.0}), 60.0)
chk("P10 base:equity_open 缺 → None(pct_no_base)", G.effective_bot_base({"transfer_net": 500.0}), None)
chk("P11 base:transfer_net 壞掉 → 視為 0(較緊)",
    G.effective_bot_base({"equity_open": 100.0, "transfer_net": "junk"}), 100.0)
chk("P12 base:大額出金 → ≤0 交由 resolve 判 pct_no_base",
    G.resolve_bot_daily_limit({"bot_daily_loss_limit_pct": 6.0},
                              G.effective_bot_base({"equity_open": 100.0, "transfer_net": -150.0})),
    (0.0, "pct_no_base"))

_DAY0 = int(datetime(2026, 7, 9, tzinfo=timezone.utc).timestamp() * 1000)
chk("P13 day_start_ms:2026-07-09 → 00:00Z ms", G.day_start_ms("2026-07-09"), _DAY0)
chk("P14 day_start_ms:壞值 → None", G.day_start_ms("not-a-day"), None)
chk("P15 net:income=inf/nan → skipped 不得混入(審查 L1)",
    G.net_usdt_transfers([T("inf"), T("nan"), T("5")]), (5.0, ["USDT", "USDT"]))

_b = lt.Binance("k", "s")
_b._req = lambda *a, **kw: {"code": -1130, "msg": "bad param"}
try:
    _b.transfers_since(0)
    _m1 = "no-raise"
except RuntimeError:
    _m1 = "raised"
chk("M1 transfers_since:dict 錯誤體 → raise(走 fail-visible+冷卻,不清 cached)", _m1, "raised")
_b._req = lambda *a, **kw: [{"incomeType": "TRANSFER"}]
chk("M1b transfers_since:list 回應原樣通過", _b.transfers_since(0), [{"incomeType": "TRANSFER"}])


DK = trg.THU.strftime("%Y-%m-%d")
PCT = dict(trg.RISK_OFF, bot_daily_loss_limit_pct=1.0)
SNAP_TS = trg.FIXED_MS - 3_600_000


def seed(realized=-10.0, with_ts=True, **bd_extra):
    bd = {"key": DK, "realized": realized, "unreal_open": 0.0,
          "equity_open": 1000.0, "equity_open_src": "api"}
    if with_ts:
        bd["equity_open_ts"] = SNAP_TS
    bd.update(bd_extra)
    return {"start_equity": 1000.0, "equity": 1000.0,
            "pos": {"A": trg.held_pos()}, "stats": {}, "bot_day": bd}


def bx(**kw):
    kw.setdefault("equity", 1000.0)
    kw.setdefault("balance", 10000.0)
    kw.setdefault("pos_amt", {("MUUSDT", "LONG"): 40.0})
    kw.setdefault("marks", {"MUUSDT": 100.0, "BTCUSDT": 60000.0})
    return trg.FakeBx(**kw)


def run(seed_state, bx_obj, guards=PCT, ticks=1):
    return trg.drive(mode="real", guards=guards, ticks=ticks,
                     specs=[trg.spec("A"), trg.spec("B", sym="BTCUSDT")],
                     signals={"B": [(1, 1.0, trg.LAST_BAR)]},
                     seed_state=seed_state, bx=bx_obj)


def ev(res, typ):
    return [e for e in res["events"] if e.get("type") == typ]


def xfer_calls(res):
    return [c for c in res["bx_calls"] if c[0] == "transfers_since"]


r = run(seed(), bx())
chk("E1a 無轉帳:照樣跳閘", len(ev(r, "bot_kill_switch")), 1)
chk("E1b 無轉帳:B lane 進場被擋", len(ev(r, "blocked")), 1)
chk("E1c income 只查一次(巡檢;跳閘當口在冷卻內)", len(xfer_calls(r)), 1)
chk("E1d 轉帳窗起點 = equity_open 快照時刻", xfer_calls(r)[0][1], SNAP_TS)
chk("E1e 事件鑑識欄位 transfer_net=0.0(查過、無轉帳)",
    ev(r, "bot_kill_switch")[0].get("transfer_net"), 0.0)
chk("E1f state 記 transfer_net", r["state"]["bot_day"].get("transfer_net"), 0.0)

r = run(seed(), bx(transfers=[T("500")]))
chk("E2a 入金 500 → 基準 1500、門檻 15 → -10 不跳閘", ev(r, "bot_kill_switch"), [])
chk("E2b 不擋新倉", ev(r, "blocked"), [])
chk("E2c emit bot_day_transfer_adj(net/base_eff)",
    [(e.get("net_usdt"), e.get("base_eff")) for e in ev(r, "bot_day_transfer_adj")],
    [(500.0, 1500.0)])
chk("E2d heartbeat 有效門檻 = 15", r["heartbeat"]["bot_day_limit_usdt"], 15.0)
chk("E2e heartbeat 未斷路", r["heartbeat"]["bot_kill_switch_tripped"], False)
chk("E2f income 只查一次(未跳閘 → 無 urgent 重查)", len(xfer_calls(r)), 1)

r = run(seed(realized=-6.0), bx(transfers=[T("-500")]))
chk("E3a 出金 500 → 基準 500、門檻 5 → -6 跳閘", len(ev(r, "bot_kill_switch")), 1)
chk("E3b 事件記 limit=5(收緊後)", ev(r, "bot_kill_switch")[0]["limit_usdt"], 5.0)
chk("E3c 事件記 transfer_net=-500", ev(r, "bot_kill_switch")[0]["transfer_net"], -500.0)
r = run(seed(realized=-6.0), bx())
chk("E3d 對照:無出金時 -6 不跳閘(門檻 10)", ev(r, "bot_kill_switch"), [])

r = run(seed(), bx(transfers_err="HTTP 500 GET /fapi/v1/income"))
chk("E4a emit bot_ks_income_err", len(ev(r, "bot_ks_income_err")), 1)
chk("E4b 照樣跳閘(不因查不到轉帳而放行)", len(ev(r, "bot_kill_switch")), 1)
chk("E4c 事件 transfer_net=None(從未查到)",
    ev(r, "bot_kill_switch")[0].get("transfer_net"), None)
chk("E4d 失敗也吃冷卻(不重錘 API)", len(xfer_calls(r)), 1)

r = run(seed(), bx(transfers=[T("0.1", asset="BTC")]))
chk("E5a emit bot_ks_transfer_nonusdt", [e.get("assets") for e in ev(r, "bot_ks_transfer_nonusdt")],
    [["BTC"]])
chk("E5b 淨額仍 0 → 照樣跳閘", len(ev(r, "bot_kill_switch")), 1)

r = run(seed(), bx(), ticks=2)
chk("E6a 兩輪 income 只查一次(固定時鐘 → 全程在冷卻窗內)", len(xfer_calls(r)), 1)
chk("E6b kill_switch 推播當日去重不受影響", len(ev(r, "bot_kill_switch")), 1)

r = run(seed(with_ts=False, transfer_net=999.0, transfer_ck_ts=1.0,
             key="2026-07-08", equity_open=777.0), bx())
chk("E7a rollover 後 transfer_net 重新查(999 殘留清掉)", r["state"]["bot_day"].get("transfer_net"), 0.0)
chk("E7b rollover 重新快照 equity_open", r["state"]["bot_day"].get("equity_open"), 1000.0)
chk("E7c 新轉帳窗起點 = 新快照時刻(非昨日)", xfer_calls(r)[0][1], trg.FIXED_MS)
chk("E7d realized 歸零 → 不跳閘", ev(r, "bot_kill_switch"), [])

r = run(seed(with_ts=False), bx(), guards=dict(trg.RISK_OFF, bot_daily_loss_limit_usdt=7.0))
chk("E8a usdt 模式不查 income", xfer_calls(r), [])
chk("E8b usdt 模式 state 無 DD-27 鍵",
    [k for k in r["state"]["bot_day"] if k.startswith("transfer")], [])
chk("E8c usdt 模式跳閘事件無 transfer_net 鍵(位元不變)",
    "transfer_net" in ev(r, "bot_kill_switch")[0], False)

r = run(seed(with_ts=False), bx())
chk("E9 缺快照時刻 → 窗起點 = UTC 日始", xfer_calls(r)[0][1], G.day_start_ms(DK))

_TS12 = trg.FIXED_MS - 7_200_000
_ISO12 = datetime.fromtimestamp(_TS12 / 1000, tz=timezone.utc).isoformat()
r = trg.drive(mode="real", guards=PCT, specs=[trg.spec("A"), trg.spec("B", sym="BTCUSDT")],
              signals={"B": [(1, 1.0, trg.LAST_BAR)]},
              seed_state={"start_equity": 1000.0, "equity": 1000.0, "equity_ts": _ISO12,
                          "equity_src": "api", "pos": {"A": trg.held_pos()}, "stats": {},
                          "bot_day": {"key": DK, "realized": -10.0, "unreal_open": 0.0}},
              bx=bx(equity_raises=99))
chk("E12a API 全斷 → backfill 退 state 快照", r["state"]["bot_day"].get("equity_open_src"), "state")
chk("E12b state 快照的轉帳窗起點 = equity_ts(非日始)", xfer_calls(r)[0][1], _TS12)
chk("E12c equity_open_ts 記為 equity_ts 換算值", r["state"]["bot_day"].get("equity_open_ts"), _TS12)

r = run(seed(transfer_ck_ts=trg.FIXED_S - 600.0), bx(transfers=[T("500")]))
chk("E13a 巡檢冷卻中、urgent 到期 → 跳閘當口抓到入金 → 解除", ev(r, "bot_kill_switch"), [])
chk("E13b 只查一次(urgent;巡檢被冷卻擋下)", len(xfer_calls(r)), 1)
chk("E13c 重判後門檻 = 15", r["heartbeat"]["bot_day_limit_usdt"], 15.0)
chk("E13d 不擋新倉", ev(r, "blocked"), [])

r = run(seed(transfer_ck_ts=trg.FIXED_S - 600.0), bx(transfers=[T("-2000")]))
chk("E14a 出金 2000 → 基準 -1000 → emit bot_ks_no_base",
    any(e.get("type") == "bot_ks_no_base" for e in r["events"]), True)
chk("E14b 不判定 ≠ 斷路(無 bot_kill_switch)", ev(r, "bot_kill_switch"), [])
chk("E14c heartbeat 門檻 = None(未判定)", r["heartbeat"]["bot_day_limit_usdt"], None)

_pushes = []
_events15 = []
_dk15 = G.day_key()


class _Bx15:
    def __init__(self):
        self.transfers = []

    def mark_prices(self):
        return {}

    def transfers_since(self, start_ms):
        return list(self.transfers)


_bx15 = _Bx15()
_st15 = {"pos": {}, "equity": 1500.0,
         "bot_day": {"key": _dk15, "realized": -10.0, "unreal_open": 0.0,
                     "equity_open": 1000.0, "equity_open_src": "api", "equity_open_ts": 1,
                     "transfer_net": 0.0, "transfer_ck_ts": __import__("time").time() - 3600}}
_ctx15 = __import__("types").SimpleNamespace(
    mode="real", bx=_bx15, st=_st15, guards={"bot_daily_loss_limit_pct": 1.0},
    emit=_events15.append, webhook="wh", bot_ks_pushed_day=_dk15)
_orig_push = lt.discord_push
lt.discord_push = lambda w, c: _pushes.append(c)
try:
    _bx15.transfers = [T("500")]
    lt._bump_tick_seq()
    lt._check_bot_kill_switch(_ctx15)
    _st15["bot_day"]["realized"] = -30.0
    lt._bump_tick_seq()
    lt._check_bot_kill_switch(_ctx15)
finally:
    lt.discord_push = _orig_push
chk("E15a 轉帳解封 → emit bot_kill_switch_release",
    [e.get("reason") for e in _events15 if e.get("type") == "bot_kill_switch_release"],
    ["transfer_adj"])
chk("E15b 解封推播發出", any("解除" in p for p in _pushes), True)
chk("E15c 解封當下未跳閘、門檻已放寬", (_events15[-2].get("type") if len(_events15) >= 2 else None,
    round(_st15["bot_day"]["transfer_net"], 4)), ("bot_kill_switch_release", 500.0))
chk("E15d 再跳閘再推播(當日第二響,pushed_day 已重新武裝)",
    len([e for e in _events15 if e.get("type") == "bot_kill_switch"]), 1)
chk("E15e 再跳閘後 pushed_day 重新設回今日", _ctx15.bot_ks_pushed_day, _dk15)
chk("E15f 再跳閘的推播也發出", len([p for p in _pushes if "停開新倉" in p]), 1)

r = run(seed(transfer_ck_ts=trg.FIXED_S + 99999.0), bx(transfers=[T("500")]))
chk("L3a ck_ts 在未來 → 照樣巡檢", len(xfer_calls(r)), 1)
chk("L3b 入金被抓到 → 不跳閘", ev(r, "bot_kill_switch"), [])

_bd11 = {"key": DK, "realized": -10.0, "unreal_open": 0.0, "transfer_net": 500.0}
r = run({"start_equity": 1000.0, "equity": 1000.0, "pos": {"A": trg.held_pos()},
         "stats": {}, "bot_day": _bd11}, bx())
chk("E11a backfill 快照落地 → 殘留 transfer_net 作廢(基準=素 1000,非 1500)",
    len(ev(r, "bot_kill_switch")), 1)
chk("E11b 門檻按素基準 10(未被殘留 500 膨脹)", ev(r, "bot_kill_switch")[0]["limit_usdt"], 10.0)
chk("E11c 作廢後重查:窗起點 = 新快照時刻", xfer_calls(r)[0][1], trg.FIXED_MS)
r = run({"start_equity": 1000.0, "equity": 1000.0, "pos": {"A": trg.held_pos()},
         "stats": {}, "bot_day": dict(_bd11)}, bx(transfers_err="HTTP 500"))
chk("E11d 快照落地+重查失敗 → 殘留仍作廢,按素基準 10 跳閘",
    [e.get("limit_usdt") for e in ev(r, "bot_kill_switch")], [10.0])
chk("E11e 且 income_err 有曝露", len(ev(r, "bot_ks_income_err")), 1)

_orig = lt.pt_guards.net_usdt_transfers
lt.pt_guards.net_usdt_transfers = lambda rows: (0.0, [])
try:
    r = run(seed(), bx(transfers=[T("500")]))
finally:
    lt.pt_guards.net_usdt_transfers = _orig
chk("E10 負控:轉帳解析被癱瘓 → 入金 500 也照樣跳閘", len(ev(r, "bot_kill_switch")), 1)


npass = sum(1 for c in CASES if c[3])
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"\n         got={got!r} exp={exp!r}"))
print(f"test_bot_ks_deposit: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
