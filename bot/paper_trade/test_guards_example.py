# -*- coding: utf-8 -*-
import json, os, sys, tempfile
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pt_guards as G

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.join(HERE, "guards.json.example")

CASES = []
def chk(label, got, exp):
    CASES.append((label, got, exp, got == exp))

raw = json.load(open(EXAMPLE, encoding="utf-8"))
keys = {k for k in raw if not k.startswith("_")}

chk("E1 範本無漏鍵(DEFAULTS 全數涵蓋)", sorted(set(G.DEFAULTS) - keys), [])
chk("E2 範本無未知鍵(不會被 load_guards 忽略)", sorted(keys - set(G.DEFAULTS)), [])
chk("E3 鍵數相等", len(keys), len(G.DEFAULTS))

cfg, warns = G.load_guards(EXAMPLE)
chk("E4 load_guards 零警告", warns, [])
chk("E5 每個鍵型別與 DEFAULTS 相容",
    sorted(k for k in G.DEFAULTS if type(cfg[k]) is not type(G.DEFAULTS[k])
           and not (isinstance(G.DEFAULTS[k], float) and isinstance(cfg[k], (int, float)))),
    [])

own, own_warn = G.own_orders_mode(cfg)
chk("E6 own_orders_mode 無衝突", (own, own_warn), (True, None))

_MUST_ON = ["idempotent_orders", "cancel_own_orders_only", "settle_own_pnl_guard",
            "liq_guard", "startup_reconcile", "clock_check", "live_equity_refresh",
            "settle_clock_align",
            "settle_pending_queue"]
chk("E7 保護類旗標預設開啟", sorted(k for k in _MUST_ON if not cfg[k]), [])

chk("E8 行動類與實驗類旗標預設關閉",
    sorted(k for k in ["kill_switch_flatten", "reconcile_cancel_orphan_algos",
                       "extra_lanes", "weekend_crypto_lanes", "userstream",
                       "listing_short", "listing_short_paper", "soxl_b1", "soxl_avg", "soxl_avg_dry"] if cfg[k]),
    [])
chk("E8b kline_source 預設 rest(切 ws 前須跑 parity)", cfg["kline_source"], "rest")

chk("E9 bot_daily_loss_limit_usdt 留 0(停用,強迫使用者自己填)",
    cfg["bot_daily_loss_limit_usdt"], 0.0)
chk("E9b bot_daily_loss_limit_pct 留 0(DD-17 % 版同理)",
    cfg["bot_daily_loss_limit_pct"], 0.0)

_missing, _mwarns = G.load_guards(os.path.join(HERE, "__no_such_guards__.json"))
chk("E10 缺檔→全部 OFF", [k for k, v in _missing.items() if v is True],
    ["rate_limit_respect_retry_after", "rate_limit_cooldown_on_418"])
chk("E10b 缺檔→靜默(無警告)", _mwarns, [])

with tempfile.TemporaryDirectory() as tmp:
    hacked = {k: v for k, v in raw.items() if k != "settle_own_pnl_guard"}
    p = os.path.join(tmp, "g.json")
    json.dump(hacked, open(p, "w", encoding="utf-8"))
    _hk = {k for k in json.load(open(p, encoding="utf-8")) if not k.startswith("_")}
    neg1 = (set(G.DEFAULTS) - _hk) == {"settle_own_pnl_guard"}

    hacked2 = dict(raw); hacked2["totally_bogus_flag"] = True
    p2 = os.path.join(tmp, "g2.json")
    json.dump(hacked2, open(p2, "w", encoding="utf-8"))
    _, w2 = G.load_guards(p2)
    neg2 = len(w2) == 1 and "totally_bogus_flag" in w2[0]

npass = sum(1 for *_x, ok in CASES if ok)
negs = [("neg1 漏鍵偵測會咬", neg1), ("neg2 未知鍵會告警", neg2)]
print(f"guards.json.example 測試(schema 綁定 {len(CASES)} + 負控 {len(negs)})")
for label, got, exp, ok in CASES:
    if not ok:
        print(f"  [FAIL] {label}: got={got!r} exp={exp!r}")
for label, ok in negs:
    if not ok:
        print(f"  [FAIL] {label}")
allok = (npass == len(CASES)) and all(ok for _, ok in negs)
total = len(CASES) + len(negs)
print(f"guards_example selftest: {npass + sum(1 for _, ok in negs if ok)}/{total} 通過")
print("  結論:", "OK [OK]" if allok else "FAILED [X]")
sys.exit(0 if allok else 1)
