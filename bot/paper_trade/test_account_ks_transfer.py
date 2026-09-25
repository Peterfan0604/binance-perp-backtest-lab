# -*- coding: utf-8 -*-
import json
import math
import os
import sys
import time
import types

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


DK = trg.THU.strftime("%Y-%m-%d")
YDAY = "2026-07-08"
THU_MS = int(trg.THU.timestamp() * 1000)
SNAP_TS = trg.FIXED_MS - 3_600_000
KS_CFG = dict(G.DEFAULTS, pretrade_risk=True, daily_loss_limit_pct=5.0)

chk("P0 DEFAULTS kill_switch_transfer_aware=False(default-OFF)", G.DEFAULTS["kill_switch_transfer_aware"], False)
chk("P0b enabled_flags 列出旗標", "kill_switch_transfer_aware" in G.enabled_flags(dict(G.DEFAULTS, kill_switch_transfer_aware=True)), True)
chk("P1 net=None → 原樣", G.account_ks_base(1000.0, None), (1000.0, 0.0))
chk("P1b net=0 → 原樣、net=0", G.account_ks_base(1000.0, 0.0), (1000.0, 0.0))
chk("P2 出金 200 → 基準 800", G.account_ks_base(1000.0, -200.0), (800.0, -200.0))
chk("P3 入金 500 → 基準 1500", G.account_ks_base(1000.0, 500.0), (1500.0, 500.0))
chk("P5 net 壞值 → 不套用", G.account_ks_base(1000.0, "junk"), (1000.0, 0.0))
chk("P5b net=inf → 不套用", G.account_ks_base(1000.0, math.inf), (1000.0, 0.0))
chk("P5c net 字串數字可用(state 反序列化容錯)", G.account_ks_base(1000.0, "-200"), (800.0, -200.0))
chk("P6 day_start None → 原樣 None(交 kill_switch_state 不判定)", G.account_ks_base(None, -200.0), (None, 0.0))
chk("P6b day_start 0 → 原樣 0", G.account_ks_base(0, -200.0), (0, 0.0))
chk("P6c day_start 壞值 → 原樣", G.account_ks_base("x", -200.0), ("x", 0.0))
chk("P7 大額出金 → 基準 ≤0 → kill_switch_state 不判定",
    G.kill_switch_state(G.account_ks_base(1000.0, -1500.0)[0], 100.0, KS_CFG), (False, 0.0))
_b, _n = G.account_ks_base(1000.0, -200.0)
chk("P8 調整後:出金 200 → pnl 0% 不跳閘", G.kill_switch_state(_b, 800.0, KS_CFG), (False, 0.0))
chk("P8b 對照(舊):素基準 → -20% 誤跳閘", G.kill_switch_state(1000.0, 800.0, KS_CFG)[0], True)
_b, _n = G.account_ks_base(1000.0, 500.0)
_t, _p = G.kill_switch_state(_b, 1400.0, KS_CFG)
chk("P9 入金 500 後虧 100 → -6.67% 跳閘(入金蓋不住真虧損)", (_t, round(_p, 2)), (True, -6.67))
chk("P9b 對照(舊):素基準 → +40% 永不跳閘(入金日盲區)", G.kill_switch_state(1000.0, 1400.0, KS_CFG)[0], False)
_t, _p = G.kill_switch_state(_b, 1440.0, KS_CFG)
chk("P9c 入金 500 後虧 60 → -4% 不跳閘(額度隨基準放寬;素基準 1000 會是 -6%)", (_t, round(_p, 2)), (False, -4.0))


GUARDS = dict(trg.RISK_OFF, pretrade_risk=True, daily_loss_limit_pct=5.0, kill_switch_transfer_aware=True)


def T(income, t=None, asset="USDT"):
    return {"incomeType": "TRANSFER", "asset": asset, "income": str(income),
            "time": (t if t is not None else SNAP_TS + 600_000)}


class BxWin(trg.FakeBx):
    def transfers_since(self, start_ms):
        self._log("transfers_since", int(start_ms))
        if self.transfers_err:
            raise RuntimeError(self.transfers_err)
        return [t for t in (self.transfers or []) if int(t["time"]) >= int(start_ms)]


def seed(equity, day_start=1000.0, net=None, st_day_key=DK, anchor=SNAP_TS, ck_ts=None, pos=None, bot_day=None):
    st = {"start_equity": 1000.0, "equity": equity, "pos": pos or {}, "stats": {}}
    if st_day_key is not None:
        st["day_key"], st["day_start_equity"] = st_day_key, day_start
    if anchor is not None:
        st["day_start_equity_ts"] = anchor
    if net is not None:
        st["day_transfer_net"] = net
    if ck_ts is not None:
        st["day_transfer_ck_ts"] = ck_ts
    if bot_day is not None:
        st["bot_day"] = bot_day
    return st


def run(seed_state, bx, guards=GUARDS, ticks=1, signals=None):
    return trg.drive(mode="real", guards=guards, ticks=ticks, seed_state=seed_state, bx=bx,
                     specs=[trg.spec("A")], signals=signals or {})


def ev(res, typ):
    return [e for e in res["events"] if e.get("type") == typ]


def xfer_calls(res):
    return [c[1] for c in res["bx_calls"] if c[0] == "transfers_since"]


def closes(res):
    return [c for c in res["bx_calls"] if c[0] == "close_market"]


r = run(seed(800.0), BxWin(equity=800.0, balance=800.0, transfers=[T(-200)]))
chk("E1 出金 200 → 不跳閘", ev(r, "kill_switch"), [])
chk("E1b heartbeat day_pnl_pct=0(基準 800)", r["heartbeat"]["day_pnl_pct"], 0.0)
chk("E1c heartbeat kill_switch_tripped=False", r["heartbeat"]["kill_switch_tripped"], False)
chk("E1d emit kill_switch_base_adj(day/transfer_net/base/day_start)",
    [(e["day"], e["transfer_net"], e["base"], e["day_start_equity"]) for e in ev(r, "kill_switch_base_adj")],
    [(DK, -200.0, 800.0, 1000.0)])
chk("E1e 去重旗標只在 ctx(state 無 ks_* 鍵)", sorted(k for k in r["state"] if k.startswith("ks_")), [])
chk("E1f day_start_equity 快照本身不被改寫(調整只在計算時套)", r["state"]["day_start_equity"], 1000.0)
chk("E1g ★ 轉帳窗從帳戶層自己的錨點起查(startTime=day_start_equity_ts)", xfer_calls(r), [SNAP_TS])
chk("E1h state 記下自己的淨額與查詢時刻", (r["state"]["day_transfer_net"], r["state"]["day_transfer_ck_ts"]), (-200.0, trg.FIXED_S))
chk("E1i heartbeat 曝露 day_transfer_net(旗標 ON 才有此鍵)", r["heartbeat"].get("day_transfer_net"), -200.0)
chk("E1j 未跳閘 → 只查一次(巡檢),不多花 urgent", len(xfer_calls(r)), 1)

r = run(seed(800.0, pos={"A": trg.held_pos()}),
        BxWin(equity=800.0, balance=800.0, pos_amt={("MUUSDT", "LONG"): 40.0}, marks={"MUUSDT": 100.0}, transfers=[T(-200)]),
        guards=dict(GUARDS, kill_switch_flatten=True))
chk("E2 ★ 出金日 + flatten=ON → 不清倉(ks_flattened 為空)", ev(r, "ks_flattened"), [])
chk("E2b 無 close_market 呼叫", closes(r), [])
chk("E2c 部位仍在", "A" in r["state"]["pos"], True)

r = run(seed(1400.0), BxWin(equity=1400.0, balance=1400.0, transfers=[T(500)]), signals={"A": [(1, 1.0, trg.LAST_BAR)]})
chk("E3 入金 500 後虧 100 → 跳閘(入金蓋不住真虧損)", [round(e["day_pnl_pct"], 2) for e in ev(r, "kill_switch")], [-6.67])
chk("E3b kill_switch 事件帶鑑識欄位 base/transfer_net", [(e.get("base"), e.get("transfer_net")) for e in ev(r, "kill_switch")], [(1500.0, 500.0)])
chk("E3c 新倉被擋(kill_switch_daily_loss)", [e.get("reason") for e in ev(r, "blocked")], ["kill_switch_daily_loss"])
chk("E3d 巡檢本輪剛查過 → 跳閘當口不重複查同一窗(仍只 1 次)", len(xfer_calls(r)), 1)

r = run(seed(1440.0), BxWin(equity=1440.0, balance=1440.0, transfers=[T(500)]))
chk("E4 入金 500 後虧 60 → -4% 不跳閘", (ev(r, "kill_switch"), round(r["heartbeat"]["day_pnl_pct"], 2)), ([], -4.0))

G_H1 = dict(trg.RISK_OFF, pretrade_risk=True, daily_loss_limit_pct=10.0, bot_daily_loss_limit_pct=6.0,
            kill_switch_flatten=True, live_equity_refresh=True, kill_switch_transfer_aware=True)
BD_H1 = {"key": DK, "realized": 0.0, "unreal_open": 0.0, "equity_open": 1000.0, "equity_open_src": "api",
         "equity_open_ts": trg.FIXED_MS - 7_200_000, "transfer_net": 500.0, "transfer_ck_ts": trg.FIXED_S}
T_DEP_EARLY = T(500, t=trg.FIXED_MS - 3_600_000)
seed_h1 = seed(1500.0, st_day_key=None, anchor=None, pos={"A": trg.held_pos()}, bot_day=dict(BD_H1))


def bx_h1():
    return BxWin(equity=1500.0, balance=1500.0, pos_amt={("MUUSDT", "LONG"): 40.0}, marks={"MUUSDT": 100.0}, transfers=[T_DEP_EARLY])


r = run(json.loads(json.dumps(seed_h1)), bx_h1(), guards=G_H1)
chk("E5 ★ H1:入金日才開 pretrade_risk → 不跳閘", ev(r, "kill_switch"), [])
chk("E5b H1:不清倉、無 close_market", (ev(r, "ks_flattened"), closes(r)), ([], []))
chk("E5c H1:開機快照=當下 equity(1500)、錨點=equity_ts(THU_MS)、reason=boot",
    [(e["day_start_equity"], e["anchor_ms"], e["reason"]) for e in ev(r, "kill_switch_day_anchor")], [(1500.0, THU_MS, "boot")])
chk("E5d H1:轉帳窗從錨點起 → 錨點前的入金不在窗內 → net=0、無 base_adj",
    (r["state"].get("day_transfer_net"), ev(r, "kill_switch_base_adj")), (0.0, []))
chk("E5e H1:day_pnl_pct=0(基準=1500 素值,沒被加成 2000)", r["heartbeat"]["day_pnl_pct"], 0.0)
chk("E5f H1:bot_day.transfer_net 原封不動(帳戶層不碰、也不借)", r["state"]["bot_day"]["transfer_net"], 500.0)
chk("E5g H1:帳戶層查詢起點=THU_MS(≠ bot 層 equity_open_ts)", xfer_calls(r), [THU_MS])

BD_B = {"key": DK, "realized": 0.0, "unreal_open": 0.0, "equity_open": 1000.0, "equity_open_src": "state",
        "equity_open_ts": trg.FIXED_MS - 7_200_000, "transfer_net": -200.0, "transfer_ck_ts": trg.FIXED_S}
T_WD_30M = T(-200, t=trg.FIXED_MS - 1_800_000)
r = run(dict(seed(800.0, pos={"A": trg.held_pos()}, bot_day=dict(BD_B)), equity_ts="2026-07-09T00:00:00+00:00", equity_src="api"),
        BxWin(equity=800.0, balance=800.0, pos_amt={("MUUSDT", "LONG"): 40.0}, marks={"MUUSDT": 100.0}, transfers=[T_WD_30M]),
        guards=G_H1, ticks=2)
chk("E6 ★ M2:bot 層 upgrade 重錨 + 出金日兩輪 → 帳戶層不跳閘", ev(r, "kill_switch"), [])
chk("E6b M2:bot 層確實 upgrade 了(自己的 net 被作廢=0)",
    ([e["type"] for e in r["events"] if e["type"] == "bot_day_equity_upgrade"], r["state"]["bot_day"].get("transfer_net")),
    (["bot_day_equity_upgrade"], 0.0))
chk("E6c M2:帳戶層自己的 net=-200 不受 bot 層重錨影響", r["state"]["day_transfer_net"], -200.0)
chk("E6d M2:不清倉", (ev(r, "ks_flattened"), closes(r)), ([], []))
chk("E6e M2:兩層查詢窗起點各自獨立(帳戶層 SNAP_TS;bot 層重錨後從現在)", sorted(set(xfer_calls(r))), sorted({SNAP_TS, trg.FIXED_MS}))

gold = json.load(open(trg.GOLDEN, encoding="utf-8"))
chk("E7 旗標 OFF → 與 golden r06 逐位元相同", trg.diff(gold["r06_kill_switch_block"], trg.SCENARIOS["r06_kill_switch_block"](), "r06"), [])
chk("E7b 旗標 OFF + flatten → 與 golden r07 逐位元相同(清倉語意不變)",
    trg.diff(gold["r07_kill_switch_flatten"], trg.SCENARIOS["r07_kill_switch_flatten"](), "r07"), [])
r_off = run(seed(800.0, anchor=None), BxWin(equity=800.0, balance=800.0, transfers=[T(-200)]), guards=dict(GUARDS, kill_switch_transfer_aware=False))
chk("E7c 旗標 OFF:出金日素基準 -20% 跳閘(舊行為;證明 E1 由旗標造成)", [e["day_pnl_pct"] for e in ev(r_off, "kill_switch")], [-20.0])
chk("E7d 旗標 OFF:零 income 查詢、零新 state 鍵、heartbeat 無 day_transfer_net",
    (xfer_calls(r_off), sorted(k for k in r_off["state"] if k.startswith("day_transfer") or k == "day_start_equity_ts"),
     "day_transfer_net" in r_off["heartbeat"]), ([], [], False))
chk("E7e 旗標 OFF:無 kill_switch_day_anchor / base_adj 事件", (ev(r_off, "kill_switch_day_anchor"), ev(r_off, "kill_switch_base_adj")), ([], []))
r_np = run(seed(800.0), BxWin(equity=800.0, balance=800.0, transfers=[T(-200)]), guards=dict(GUARDS, pretrade_risk=False))
chk("E7f pretrade_risk=OFF → 旗標 ON 也完全不碰(零查詢、無 anchor 事件、day_pnl_pct=None)",
    (xfer_calls(r_np), ev(r_np, "kill_switch_day_anchor"), r_np["heartbeat"]["day_pnl_pct"]), ([], [], None))

r = run(seed(800.0, ck_ts=trg.FIXED_S), BxWin(equity=800.0, balance=800.0, pos_amt={("MUUSDT", "LONG"): 40.0},
                                             marks={"MUUSDT": 100.0}, transfers=[T(-200)]),
        guards=dict(GUARDS, kill_switch_flatten=True), ticks=2)
chk("E8 巡檢冷卻中、跳閘當口必查 → 抓到出金 → 本輪不跳閘、不推播", ev(r, "kill_switch"), [])
chk("E8b 不清倉", (ev(r, "ks_flattened"), closes(r)), ([], []))
chk("E8c 只查一次(episode 首輪;第二輪已解除、巡檢仍冷卻)", len(xfer_calls(r)), 1)
chk("E8d 之後以調整後基準判定(0%)", r["heartbeat"]["day_pnl_pct"], 0.0)

class BxRel(BxWin):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.n = 0

    def account_equity(self):
        v = super().account_equity()
        if self._eq_n == 3:
            lt.time.sleep(lt.BOT_KS_TRANSFER_URGENT_S + 1)
        return v

    def transfers_since(self, start_ms):
        self.n += 1
        if self.n == 1:
            self._log("transfers_since", int(start_ms))
            raise RuntimeError("HTTP 503 GET /fapi/v1/income -> upstream")
        return super().transfers_since(start_ms)


r = run(seed(800.0), BxRel(equity=800.0, balance=800.0, transfers=[T(-200)]), ticks=2,
        guards=dict(GUARDS, live_equity_refresh=True))
chk("E9 事件序列:income 失敗 → 跳閘 → 下一輪查到出金 → 解除",
    [e["type"] for e in r["events"] if e["type"] in ("kill_switch_income_err", "kill_switch", "kill_switch_release", "kill_switch_base_adj")],
    ["kill_switch_income_err", "kill_switch", "kill_switch_base_adj", "kill_switch_release"])
chk("E9b release 帶 reason/base/transfer_net/day_pnl_pct",
    [(e["reason"], e["base"], e["transfer_net"], e["day_pnl_pct"]) for e in ev(r, "kill_switch_release")], [("transfer_adj", 800.0, -200.0, 0.0)])
chk("E9c 第一輪 income 失敗 → fail-visible 且沿用素基準跳閘(未知出金=較緊方向)", [e["day_pnl_pct"] for e in ev(r, "kill_switch")], [-20.0])
chk("E9d 兩輪各查一次(失敗照吃冷卻;第二輪 urgent 到期)", len(xfer_calls(r)), 2)
chk("E9e 最終未跳閘", r["heartbeat"]["kill_switch_tripped"], False)

r = run(seed(1400.0), BxWin(equity=1400.0, balance=1400.0, transfers=[T(500), T("0.1", asset="BTC")]))
chk("E10 非 USDT 不計入(net=500)但 emit nonusdt", (r["state"]["day_transfer_net"], [e["assets"] for e in ev(r, "kill_switch_transfer_nonusdt")]), (500.0, [["BTC"]]))

r = run(seed(1500.0, anchor=None), BxWin(equity=1500.0, balance=1500.0, transfers=[T_DEP_EARLY]))
chk("E11 rebase_on_enable:基準重設為當下 1500、anchor=THU_MS", [(e["reason"], e["day_start_equity"], e["anchor_ms"]) for e in ev(r, "kill_switch_day_anchor")],
    [("rebase_on_enable", 1500.0, THU_MS)])
chk("E11b 重設後 0%、不誤跳閘、無 base_adj", (r["heartbeat"]["day_pnl_pct"], ev(r, "kill_switch"), ev(r, "kill_switch_base_adj")), (0.0, [], []))
chk("E11c 只發生一次(第二輪已有錨點)", len(ev(run(seed(1500.0, anchor=None), BxWin(equity=1500.0, balance=1500.0), ticks=2), "kill_switch_day_anchor")), 1)
r = run(dict(seed(800.0, anchor=None, pos={"A": trg.held_pos()}, bot_day=dict(BD_B)), equity_ts="2026-07-09T00:00:00+00:00", equity_src="api"),
        BxWin(equity=800.0, balance=800.0, pos_amt={("MUUSDT", "LONG"): 40.0}, marks={"MUUSDT": 100.0}, transfers=[T_WD_30M]),
        guards=G_H1, ticks=2)
chk("E11d ★ 情境 B(舊 state 無錨點)→ 重設基準 800 → 兩輪不跳閘、不清倉",
    (ev(r, "kill_switch"), ev(r, "ks_flattened"), closes(r), r["state"]["day_start_equity"]), ([], [], [], 800.0))
chk("E11e 有錨點的 state 不會被重設(E1 的 day_start_equity 仍 1000)", run(seed(800.0), BxWin(equity=800.0, balance=800.0, transfers=[T(-200)]))["state"]["day_start_equity"], 1000.0)

r = run(seed(1400.0), BxWin(equity=1400.0, balance=1400.0, transfers=[T(500)]), ticks=2)
chk("E12 兩輪:kill_switch 當日一次", len(ev(r, "kill_switch")), 1)
chk("E12b 兩輪:base_adj 同 (day, net) 一次", len(ev(r, "kill_switch_base_adj")), 1)
chk("E12c 兩輪:仍跳閘時 urgent 吃 5min 冷卻(固定時鐘)→ 查詢仍只 1 次", len(xfer_calls(r)), 1)

r = run(seed(100.0), BxWin(equity=100.0, balance=100.0, transfers=[T(-1500)]))
chk("E13 出金 1500 → 基準 -500 → 不判定、不跳閘", (ev(r, "kill_switch"), r["heartbeat"]["day_pnl_pct"]), ([], 0.0))


def mk_ctx(st, bx, guards=None, pushed=None):
    return types.SimpleNamespace(mode="real", bx=bx, st=st, emit=[].append, webhook="wh",
                                 guards=dict(G.DEFAULTS, **(guards or dict(pretrade_risk=True, daily_loss_limit_pct=5.0,
                                                                          kill_switch_transfer_aware=True))),
                                 ks_pushed_day=pushed, ks_base_adj_key=None, ks_trip_checked=False, day_pnl=None, ks_tripped=False,
                                 filt={}, acct_tag="")


_dk_real = G.day_key()
_events_u, _pushes_u = [], []
_bx_u = BxWin(equity=800.0, balance=800.0, transfers=[])
_st_u = {"pos": {}, "equity": 800.0, "day_key": _dk_real, "day_start_equity": 1000.0, "day_start_equity_ts": 1,
         "day_transfer_ck_ts": time.time() - 10.0}
_ctx_u = mk_ctx(_st_u, _bx_u, pushed=_dk_real)
_ctx_u.emit = _events_u.append
_ctx_u.ks_trip_checked = True
_orig_push = lt.discord_push
lt.discord_push = lambda w, c: _pushes_u.append(c)
try:
    lt._check_kill_switch(_ctx_u)
    _n_call_1, _pushes_1 = len(_bx_u.calls), list(_pushes_u)
    _bx_u.transfers = [{"incomeType": "TRANSFER", "asset": "USDT", "income": "-200", "time": 5}]
    _st_u["day_transfer_ck_ts"] = time.time() - 3600.0
    lt._check_kill_switch(_ctx_u)
    _pushed_after_release = _ctx_u.ks_pushed_day
    _st_u["equity"] = 700.0
    lt._check_kill_switch(_ctx_u)
finally:
    lt.discord_push = _orig_push
chk("U1 冷卻中、已推播 → 不查、不重推", (_n_call_1, _pushes_1), (0, []))
chk("U2 轉帳解除 → 推播「解除」文案含 kill-switch 解除 / 轉帳", ("kill-switch 解除" in _pushes_u[0], "轉帳" in _pushes_u[0]), (True, True))
chk("U2b 解除後 ks_pushed_day 重新武裝(None)", _pushed_after_release, None)
chk("U2c 再跳閘 → 再推播(第二則為跳閘)", ("kill-switch" in _pushes_u[1], "停開新倉" in _pushes_u[1], len(_pushes_u)), (True, True, 2))
chk("U2d 事件:release → kill_switch",
    [e["type"] for e in _events_u if e["type"] in ("kill_switch_release", "kill_switch")], ["kill_switch_release", "kill_switch"])
chk("U2e 再跳閘事件帶基準 800/淨額 -200", [(e["base"], e["transfer_net"]) for e in _events_u if e["type"] == "kill_switch"], [(800.0, -200.0)])

_events_r = []
_st_r = {"pos": {}, "equity": 900.0, "equity_ts": "2026-07-09T00:00:00+00:00", "equity_src": "api",
         "day_key": "2000-01-01", "day_start_equity": 5000.0, "day_start_equity_ts": 1, "day_transfer_net": -999.0, "day_transfer_ck_ts": 0}
_bx_r = BxWin(equity=900.0, balance=900.0, transfers=[])
_ctx_r = mk_ctx(_st_r, _bx_r)
_ctx_r.emit = _events_r.append
lt.discord_push = lambda w, c: None
try:
    lt._check_kill_switch(_ctx_r)
finally:
    lt.discord_push = _orig_push
chk("U3 rollover:基準重設為當下 equity、錨點=equity_ts 換算、舊淨額作廢",
    (_st_r["day_key"], _st_r["day_start_equity"], _st_r["day_start_equity_ts"], "day_transfer_net" in _st_r and _st_r["day_transfer_net"] != -999.0),
    (_dk_real, 900.0, lt._iso_to_srv_ms(_bx_r, "2026-07-09T00:00:00+00:00"), True))
chk("U3b rollover 事件 reason=rollover", [e["reason"] for e in _events_r if e["type"] == "kill_switch_day_anchor"], ["rollover"])
chk("U3c rollover 後窗從新錨點起查", [c[1] for c in _bx_r.calls if c[0] == "transfers_since"], [lt._iso_to_srv_ms(_bx_r, "2026-07-09T00:00:00+00:00")])
chk("U3d 無 equity_ts(遠古 state)→ 不記錨點、窗退日始", (lambda s: (lt._stamp_acct_base_ts(s, None, [].append, DK, "x"), s.get("day_start_equity_ts")))({"equity": 1.0})[1], None)


_saved = G.account_ks_base
try:
    G.account_ks_base = lambda d, n: (d, 0.0)
    r_bad = run(seed(800.0), BxWin(equity=800.0, balance=800.0, transfers=[T(-200)]))
finally:
    G.account_ks_base = _saved
chk("N1 注入不調整 → 出金日誤跳閘復現(-20%)→ 證明 E1 由 account_ks_base 造成", [e["day_pnl_pct"] for e in ev(r_bad, "kill_switch")], [-20.0])
chk("N1b 還原後不跳閘", ev(run(seed(800.0), BxWin(equity=800.0, balance=800.0, transfers=[T(-200)])), "kill_switch"), [])

_saved_ref = lt._refresh_acct_day_transfers
try:
    lt._refresh_acct_day_transfers = lambda ctx, dk, win_s: False
    r_bad = run(seed(800.0, ck_ts=trg.FIXED_S, pos={"A": trg.held_pos()}),
                BxWin(equity=800.0, balance=800.0, pos_amt={("MUUSDT", "LONG"): 40.0}, marks={"MUUSDT": 100.0}, transfers=[T(-200)]),
                guards=dict(GUARDS, kill_switch_flatten=True))
finally:
    lt._refresh_acct_day_transfers = _saved_ref
chk("N2 注入「不查轉帳」→ 誤跳閘 + 清倉復現 → 證明 E8 由跳閘當口重查造成",
    ([e["day_pnl_pct"] for e in ev(r_bad, "kill_switch")], [e["lane"] for e in ev(r_bad, "ks_flattened")], len(closes(r_bad))), ([-20.0], ["A"], 1))


def _borrow_bot_day(ctx, dk, win_s):
    bd = ctx.st.get("bot_day") or {}
    ctx.st["day_transfer_net"] = bd.get("transfer_net") if bd.get("key") == dk else None
    return True


try:
    lt._refresh_acct_day_transfers = _borrow_bot_day
    r_bad = run(json.loads(json.dumps(seed_h1)), bx_h1(), guards=G_H1)
finally:
    lt._refresh_acct_day_transfers = _saved_ref
chk("N3 注入借用 bot_day → H1 復現:base 2000、-25% 跳閘、清倉 → 證明 E5 由自帶錨點造成",
    ([(e["day_pnl_pct"], e.get("base"), e.get("transfer_net")) for e in ev(r_bad, "kill_switch")], [e["lane"] for e in ev(r_bad, "ks_flattened")]),
    ([(-25.0, 2000.0, 500.0)], ["A"]))


def _anchor_day_start(st, bx, emit, dk, reason):
    st.pop("day_transfer_net", None); st.pop("day_transfer_ck_ts", None)
    st["day_start_equity_ts"] = G.day_start_ms(dk)


_saved_stamp = lt._stamp_acct_base_ts
try:
    lt._stamp_acct_base_ts = _anchor_day_start
    r_bad = run(json.loads(json.dumps(seed_h1)), bx_h1(), guards=G_H1)
finally:
    lt._stamp_acct_base_ts = _saved_stamp
chk("N4 注入錨點=日始 → 開機前入金重複計入 → -25% 跳閘復現 → 證明錨點=equity_ts 是關鍵",
    [e["day_pnl_pct"] for e in ev(r_bad, "kill_switch")], [-25.0])
chk("N4b 還原後 H1 不跳閘", ev(run(json.loads(json.dumps(seed_h1)), bx_h1(), guards=G_H1), "kill_switch"), [])

npass = sum(1 for *_x, ok in CASES if ok)
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"\n         got={got!r}\n         exp={exp!r}"))
print(f"account_ks_transfer selftest: {npass}/{len(CASES)} 通過")
print("  結論:", "OK [OK]" if npass == len(CASES) else "FAILED [X]")
sys.exit(0 if npass == len(CASES) else 1)
