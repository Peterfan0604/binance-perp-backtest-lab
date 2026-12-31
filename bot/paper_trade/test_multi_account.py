# -*- coding: utf-8 -*-
import configparser
import json
import os
import sys
import tempfile
import types
import time as _time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import research_path
research_path.ensure_on_syspath()
import pandas as pd
import live_trader as lt

CASES = []


def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))


def synth_klines(symbol, interval, limit=400, start_ms=1_700_000_000_000, step_ms=900_000, base=100.0):
    n = max(limit, 260)
    rows, px = [], base
    for i in range(n):
        ot = start_ms + i * step_ms
        o = px
        c = px * (1.0 + (0.001 if i % 2 == 0 else -0.001))
        rows.append([ot, o, max(o, c) * 1.002, min(o, c) * 0.998, c, 1000.0, ot + step_ms - 1])
        px = c
    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "close_time"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    return df


FILT = {"MUUSDT": (1.0, 1.0, 0.001, 5.0)}
BASE_SPEC = {"id": "RSI2_MUUSDT_15m", "symbol": "MUUSDT", "timeframe": "15m", "strategy": "rsi2",
             "family": "mean_reversion", "side": "both", "params": {"rsi_buy": 5, "trend_len": 200},
             "atr_mult": 2.5, "rr": 1.5, "exit_mode": "fixed", "be_trigger": 0.0, "trail_k": 0.0,
             "max_hold_bars": 48, "risk_pct": 0.01, "regime_gate": {}}
GUARDS_OFF = {}


def _accounts_from_ini(ini_text):
    tmp = tempfile.mkdtemp()
    ini = os.path.join(tmp, "config.ini")
    open(ini, "w", encoding="utf-8").write(ini_text)
    orig_ini = lt.CONFIG_INI
    orig_env = {k: os.environ.pop(k, None) for k in ("BINANCE_API_KEY", "BINANCE_API_SECRET", "DISCORD_WEBHOOK")}
    lt.CONFIG_INI = ini
    try:
        return lt.load_accounts()
    finally:
        lt.CONFIG_INI = orig_ini
        for k, v in orig_env.items():
            if v is not None:
                os.environ[k] = v


_INI_BASE = "[binance]\napi_key = MK\napi_secret = MS\n[discord]\nwebhook = WH_MAIN\n"

accts, wh = _accounts_from_ini(_INI_BASE)
chk("A1 無 account 區段 → 1 帳戶", [a["tag"] for a in accts], ["main"])
chk("A1b 主帳戶欄位", (accts[0]["key"], accts[0]["secret"], accts[0]["webhook"], accts[0]["risk_scale"]),
    ("MK", "MS", "WH_MAIN", 1.0))

accts, _ = _accounts_from_ini(_INI_BASE + "[account:sub2]\napi_key = K2\napi_secret = S2\nrisk_scale = 0.5\nwebhook = WH2\n")
chk("A2 account:sub2 → 2 帳戶", [a["tag"] for a in accts], ["main", "sub2"])
chk("A2b sub2 欄位", (accts[1]["key"], accts[1]["secret"], accts[1]["webhook"], accts[1]["risk_scale"]),
    ("K2", "S2", "WH2", 0.5))

accts, _ = _accounts_from_ini(_INI_BASE + "[account:sub2]\napi_key = K2\napi_secret = S2\nenabled = false\n")
chk("A3 enabled=false → 跳過", [a["tag"] for a in accts], ["main"])

accts, _ = _accounts_from_ini(_INI_BASE + "[account:sub2]\napi_key = K2\n")
chk("A4 缺 api_secret → 跳過", [a["tag"] for a in accts], ["main"])

accts, _ = _accounts_from_ini(_INI_BASE + "[account:sub2]\napi_key = K2\napi_secret = S2\nrisk_scale = abc\n")
chk("A5 risk_scale 非數字 → 跳過", [a["tag"] for a in accts], ["main"])
accts, _ = _accounts_from_ini(_INI_BASE + "[account:sub2]\napi_key = K2\napi_secret = S2\nrisk_scale = 0\n")
chk("A5b risk_scale=0 → 跳過", [a["tag"] for a in accts], ["main"])

accts, _ = _accounts_from_ini(_INI_BASE + "[account:my sub]\napi_key = K2\napi_secret = S2\n")
chk("A6 tag 帶空格 → 跳過", [a["tag"] for a in accts], ["main"])
accts, _ = _accounts_from_ini(_INI_BASE + "[account:main]\napi_key = K2\napi_secret = S2\n")
chk("A6b tag=main(撞主帳戶)→ 跳過", [a["tag"] for a in accts], ["main"])

accts, _ = _accounts_from_ini(_INI_BASE + "[account:sub2]\napi_key = K2\napi_secret = S2\n")
chk("A7 webhook 空 → 沿用主", accts[1]["webhook"], "WH_MAIN")

accts, _ = _accounts_from_ini(_INI_BASE + "[account:sub2]\napi_key = MK\napi_secret = S2\n")
chk("A8 api_key 與主帳戶重複 → 跳過(兩 ctx 打同一帳戶=錯帳)", [a["tag"] for a in accts], ["main"])
accts, _ = _accounts_from_ini(_INI_BASE + "[account:sub2]\napi_key = K2\napi_secret = S2\n"
                              "[account:sub3]\napi_key = K2\napi_secret = S3\n")
chk("A8b 兩個 sub 同 api_key → 第二個跳過", [a["tag"] for a in accts], ["main", "sub2"])
accts, _ = _accounts_from_ini(_INI_BASE + "[account:sub2]\napi_key = K2\napi_secret = S2\n"
                              "[account:Sub2]\napi_key = K3\napi_secret = S3\n")
chk("A9 tag 大小寫重複(Windows 檔名同檔)→ 第二個跳過", [a["tag"] for a in accts], ["main", "sub2"])
accts, _ = _accounts_from_ini(_INI_BASE + "[account:Main]\napi_key = K2\napi_secret = S2\n")
chk("A9b tag=Main(大小寫撞主)→ 跳過", [a["tag"] for a in accts], ["main"])


class _Stop(Exception):
    pass


def drive(accounts=None, pre=None, patch=None, expect_raise=None, mode="paper"):
    tmp = tempfile.mkdtemp()
    orig = dict(symbol_filters=lt.symbol_filters, fetch_klines=lt.fetch_klines,
                load_guards=lt.pt_guards.load_guards, time=lt.time, discord_push=lt.discord_push,
                LOG_DIR=lt.LOG_DIR)
    lt.LOG_DIR = tmp
    lt.symbol_filters = lambda: dict(FILT)
    lt.fetch_klines = synth_klines
    _real_load = orig["load_guards"]
    lt.pt_guards.load_guards = lambda path: ({**_real_load("__no_such_file__")[0], **GUARDS_OFF}, [])
    lt.discord_push = lambda webhook, content: None

    def _sleep(_s):
        raise _Stop()
    lt.time = types.SimpleNamespace(time=_time.time, monotonic=_time.monotonic, sleep=_sleep)
    extra_restore = patch() if patch else {}
    if pre:
        pre(tmp)
    raised = None
    try:
        lt.run([dict(BASE_SPEC)], mode, "", "", "", interval_s=1,
               portfolio_path=None, accounts=accounts)
    except _Stop:
        pass
    except Exception as e:
        raised = e
    finally:
        lt.symbol_filters = orig["symbol_filters"]
        lt.fetch_klines = orig["fetch_klines"]
        lt.pt_guards.load_guards = orig["load_guards"]
        lt.time = orig["time"]
        lt.discord_push = orig["discord_push"]
        lt.LOG_DIR = orig["LOG_DIR"]
        for name, fn in extra_restore.items():
            setattr(lt, name, fn)
    if expect_raise:
        return tmp, raised
    if raised is not None:
        raise raised
    return tmp, None


ACCTS2 = [{"tag": "main", "key": "", "secret": "", "webhook": "", "risk_scale": 1.0},
          {"tag": "sub2", "key": "", "secret": "", "webhook": "", "risk_scale": 0.5}]


tmp, _ = drive(accounts=[dict(a) for a in ACCTS2])
chk("B1 第一帳戶 state=舊檔名", os.path.exists(os.path.join(tmp, "live_paper_state.json")), True)
chk("B2 sub2 state 帶 tag", os.path.exists(os.path.join(tmp, "live_paper_sub2_state.json")), True)
chk("B3 log 分檔", (os.path.exists(os.path.join(tmp, "live_paper_log.jsonl")),
                    os.path.exists(os.path.join(tmp, "live_paper_sub2_log.jsonl"))), (True, True))
hb_main = json.load(open(os.path.join(tmp, "live_paper_heartbeat.json"), encoding="utf-8"))
hb_sub = json.load(open(os.path.join(tmp, "live_paper_sub2_heartbeat.json"), encoding="utf-8"))
chk("C1 heartbeat acct 欄位", (hb_main.get("acct"), hb_sub.get("acct")), ("main", "sub2"))
chk("C1b fingerprint acct", (hb_main["fingerprint"].get("acct"), hb_sub["fingerprint"].get("acct")),
    ("main", "sub2"))


def _seed_cmd(tmp):
    json.dump({"cmd": "pause", "user": "tester"}, open(os.path.join(tmp, "bot_cmd.json"), "w", encoding="utf-8"))


tmp, _ = drive(accounts=[dict(a) for a in ACCTS2], pre=_seed_cmd)


def _dc_cmds(path):
    if not os.path.exists(path):
        return []
    return [json.loads(x) for x in open(path, encoding="utf-8") if '"dc_cmd"' in x]


chk("C2 cmd 廣播:main 收到 pause", [e["cmd"] for e in _dc_cmds(os.path.join(tmp, "live_paper_log.jsonl"))], ["pause"])
chk("C2b cmd 廣播:sub2 收到 pause", [e["cmd"] for e in _dc_cmds(os.path.join(tmp, "live_paper_sub2_log.jsonl"))], ["pause"])
chk("C2c cmd 檔已刪(不重複執行)", os.path.exists(os.path.join(tmp, "bot_cmd.json")), False)


def _patch_tick_fail_main():
    orig_tick = lt._tick

    def bomb(ctx):
        if not getattr(ctx, "acct_tag", ""):
            raise RuntimeError("boom-main")
        return orig_tick(ctx)
    lt._tick = bomb
    return {"_tick": orig_tick}


tmp, _ = drive(accounts=[dict(a) for a in ACCTS2], patch=_patch_tick_fail_main)
chk("C3 main 炸 → 無 main heartbeat", os.path.exists(os.path.join(tmp, "live_paper_heartbeat.json")), False)
chk("C3b sub2 照常寫 heartbeat", os.path.exists(os.path.join(tmp, "live_paper_sub2_heartbeat.json")), True)


def _patch_tick_fail_all():
    orig_tick = lt._tick

    def bomb(ctx):
        raise RuntimeError("boom-single")
    lt._tick = bomb
    return {"_tick": orig_tick}


tmp, raised = drive(accounts=None, patch=_patch_tick_fail_all, expect_raise=True)
chk("C4 單帳戶例外浮出", isinstance(raised, RuntimeError) and str(raised) == "boom-single", True)


SIZE_CALLS = []


def _patch_sizing():
    orig_sig, orig_size = lt.signal_for, lt.size_qty

    def force_long(spec, df):
        return 1, 2.0, int(df["open_time"].iloc[-2])

    def spy_size(eq, entry, sl, risk_pct, step, min_qty, min_notional, leverage):
        SIZE_CALLS.append(round(risk_pct, 6))
        return 0.0, "spy_skip"
    lt.signal_for = force_long
    lt.size_qty = spy_size
    return {"signal_for": orig_sig, "size_qty": orig_size}


SIZE_CALLS.clear()
tmp, _ = drive(accounts=[dict(a) for a in ACCTS2], patch=_patch_sizing)
chk("D1 risk_scale 進 sizing(main×1.0, sub2×0.5)", SIZE_CALLS, [0.01, 0.005])

SIZE_CALLS.clear()
ACCTS_BIG = [{"tag": "main", "key": "", "secret": "", "webhook": "", "risk_scale": 1.0},
             {"tag": "big", "key": "", "secret": "", "webhook": "", "risk_scale": 100.0}]
tmp, _ = drive(accounts=[dict(a) for a in ACCTS_BIG], patch=_patch_sizing)
chk("D2 risk_scale 夾 MAX_RISK_PCT 上限", SIZE_CALLS, [0.01, lt.MAX_RISK_PCT])


def _patch_bootstrap_fail_sub():
    orig_bs = lt._bootstrap

    def bs(specs, mode, webhook, key, secret, portfolio_path, acct_tag="", risk_scale=1.0, shared=None):
        if acct_tag == "sub2":
            raise RuntimeError("bad-sub-key-401")
        return orig_bs(specs, mode, webhook, key, secret, portfolio_path,
                       acct_tag=acct_tag, risk_scale=risk_scale, shared=shared)
    lt._bootstrap = bs
    return {"_bootstrap": orig_bs}


tmp, raised = drive(accounts=[dict(a) for a in ACCTS2], patch=_patch_bootstrap_fail_sub, expect_raise=True)
chk("F1 sub bootstrap 炸 → 不拖死 main(無例外浮出)", raised, None)
chk("F1b main 照常跑完一輪(heartbeat 在)", os.path.exists(os.path.join(tmp, "live_paper_heartbeat.json")), True)
chk("F1c sub2 未啟動(無 sub state)", os.path.exists(os.path.join(tmp, "live_paper_sub2_state.json")), False)


def _patch_bootstrap_fail_main():
    orig_bs = lt._bootstrap

    def bs(specs, mode, webhook, key, secret, portfolio_path, acct_tag="", risk_scale=1.0, shared=None):
        raise RuntimeError("bad-main-key")
    lt._bootstrap = bs
    return {"_bootstrap": orig_bs}


tmp, raised = drive(accounts=[dict(a) for a in ACCTS2], patch=_patch_bootstrap_fail_main, expect_raise=True)
chk("F2 main bootstrap 炸 → 照舊 crash(shared 依賴它,無「續跑」可言)",
    isinstance(raised, RuntimeError) and str(raised) == "bad-main-key", True)


def _patch_tick_writes_cmd():
    orig_tick = lt._tick
    state = {"written": False}

    def tick_write(ctx):
        if not getattr(ctx, "acct_tag", "") and not state["written"]:
            state["written"] = True
            json.dump({"cmd": "pause", "user": "mid-tick"},
                      open(os.path.join(lt.LOG_DIR, "bot_cmd.json"), "w", encoding="utf-8"))
        return orig_tick(ctx)
    lt._tick = tick_write
    return {"_tick": orig_tick}


tmp, _ = drive(accounts=[dict(a) for a in ACCTS2], patch=_patch_tick_writes_cmd)
chk("G1 mid-tick cmd:本輪無人執行(fallback 封死)",
    (_dc_cmds(os.path.join(tmp, "live_paper_log.jsonl")),
     _dc_cmds(os.path.join(tmp, "live_paper_sub2_log.jsonl"))), ([], []))
chk("G1b cmd 檔留給下一輪廣播(未被吃掉)", os.path.exists(os.path.join(tmp, "bot_cmd.json")), True)


from test_run_golden import FakeBx


def _patch_real_route():
    orig_bin, orig_sig = lt.Binance, lt.signal_for
    made = {}

    def factory(key, secret):
        bx = FakeBx(equity=10000.0, balance=10000.0)
        made[key] = bx
        return bx

    def force_long(spec, df):
        return 1, 2.0, int(df["open_time"].iloc[-2])
    lt.Binance = factory
    lt.signal_for = force_long
    _patch_real_route.made = made
    return {"Binance": orig_bin, "signal_for": orig_sig}


ACCTS_REAL = [{"tag": "main", "key": "KEY_MAIN", "secret": "S", "webhook": "", "risk_scale": 1.0},
              {"tag": "sub2", "key": "KEY_SUB", "secret": "S", "webhook": "", "risk_scale": 0.5}]
tmp, _ = drive(accounts=[dict(a) for a in ACCTS_REAL], mode="real", patch=_patch_real_route)
_bx_main = _patch_real_route.made.get("KEY_MAIN")
_bx_sub = _patch_real_route.made.get("KEY_SUB")
chk("H1 每帳戶各自的 bx 實例", (_bx_main is not None, _bx_sub is not None, _bx_main is not _bx_sub),
    (True, True, True))
_mk_orders = [c for c in (_bx_main.calls if _bx_main else []) if c[0] == "place_market"]
_sb_orders = [c for c in (_bx_sub.calls if _bx_sub else []) if c[0] == "place_market"]
chk("H2 兩帳戶各下各的進場單(各 1 筆)", (len(_mk_orders), len(_sb_orders)), (1, 1))
_q_main = float(_mk_orders[0][3]) if _mk_orders else 0.0
_q_sub = float(_sb_orders[0][3]) if _sb_orders else 0.0
chk("H3 qty 反映 risk_scale(sub≈main×0.5,step 捨入容差內)",
    _q_main > 0 and _q_sub > 0 and abs(_q_sub - _q_main * 0.5) <= 1.0, True)


class _FakeBx:
    def __init__(self):
        self.n = 0
        self.fail = False

    def mark_prices(self):
        self.n += 1
        if self.fail:
            raise RuntimeError("marks-fail")
        return {"MUUSDT": 1.0}


fb = _FakeBx()
lt._bump_tick_seq()
lt._cached_mark_prices(fb)
lt._cached_mark_prices(fb)
chk("E1 同輪兩次呼叫只打 1 次", fb.n, 1)
lt._bump_tick_seq()
lt._cached_mark_prices(fb)
chk("E2 bump 後重抓", fb.n, 2)
lt._bump_tick_seq()
fb.fail = True
try:
    lt._cached_mark_prices(fb)
except RuntimeError:
    pass
fb.fail = False
lt._cached_mark_prices(fb)
chk("E3 失敗不快取(下次呼叫真的再打)", fb.n, 4)


_neg_accts, _ = _accounts_from_ini(_INI_BASE + "[account:sub2]\napi_key = K2\napi_secret = S2\nenabled = false\n")
neg_bites = ([a["tag"] for a in _neg_accts] == ["main", "sub2"]) is False
chk("NEG 翻 A3 期望 → 檢測必咬", neg_bites, True)


fails = [c for c in CASES if not c[3]]
for label, got, exp, ok in CASES:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"  got={got!r} exp={exp!r}"))
print(f"multi_account selftest: {len(CASES) - len(fails)}/{len(CASES)} 通過")
print("  結論: OK [OK]" if not fails else "  結論: FAIL [X]")
sys.exit(1 if fails else 0)
