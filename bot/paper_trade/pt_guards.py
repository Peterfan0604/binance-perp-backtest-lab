# -*- coding: utf-8 -*-
import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone

DEFAULTS = {
    "idempotent_orders": False,
    "cancel_own_orders_only": False,
    "pretrade_risk": False,
    "max_total_notional_pct": 200.0,
    "max_symbol_notional_pct": 60.0,
    "max_position_leverage": 10.0,
    "daily_loss_limit_pct": 5.0,
    "kill_switch_flatten": False,
    "kill_switch_transfer_aware": False,
    "live_equity_refresh": False,
    "bot_daily_loss_limit_usdt": 0.0,
    "bot_daily_loss_limit_pct": 0.0,
    "reserved_symbols": [],
    "reserve_untracked_symbols": False,
    "settle_own_pnl_guard": False,
    "settle_clock_align": False,
    "settle_window_grace_ms": 3000.0,
    "settle_requery_attempts": 3,
    "settle_requery_backoff_s": 0.8,
    "settle_pending_queue": False,
    "settle_pending_max_attempts": 20,
    "settle_pending_max_age_h": 24.0,
    "liq_guard": False,
    "liq_buffer_mult": 2.0,
    "liq_mmr_est": 0.005,
    "weekend_no_new": False,
    "us_holiday_no_new": False,
    "extra_lanes": False,
    "weekend_crypto_lanes": False,
    "research_lanes": False,
    "research_lanes_paper": False,
    "listing_short": False,
    "listing_short_paper": False,
    "listing_short_size_pct": 5.0,
    "listing_short_max_open": 6,
    "listing_short_leverage": 3,
    "listing_short_exclude": [],
    "listing_short_kill_pause": False,
    "soxl_b1": False,
    "soxl_b1_size_pct": 10.0,
    "soxl_b1_leverage": 3,
    "soxl_avg": False,
    "soxl_avg_risk": 1.0,
    "soxl_avg_leverage": 3,
    "soxl_avg_dry": False,
    "soxl_avg_resume": "",
    "paper_push": False,
    "paper_webhook": "",
    "paper_tca_slippage": False,
    "err_throttle_s": 0,
    "startup_reconcile": False,
    "reconcile_cancel_orphan_algos": False,
    "clock_check": False,
    "clock_autofix": False,
    "log_rotate_mb": 0,
    "mask_equity_push": False,
    "userstream": False,
    "trail_2021_policy": "keep_old",
    "rate_limit_backoff_s": 8.0,
    "rate_limit_respect_retry_after": True,
    "rate_limit_max_read_retries": 3,
    "rate_limit_used_weight_pct": 0.8,
    "rate_limit_cooldown_on_418": True,
    "kline_source": "rest",
}

VALID_KEYS = set(DEFAULTS)
TRAIL_2021_POLICIES = ("keep_old", "market_close")
KLINE_SOURCES = ("rest", "ws")


def load_guards(path):
    cfg = dict(DEFAULTS)
    warns = []
    if not os.path.exists(path):
        return cfg, warns
    try:
        obj = json.load(open(path, encoding="utf-8"))
        if not isinstance(obj, dict):
            return dict(DEFAULTS), ["guards.json 非 dict → 全部 OFF"]
        for k, v in obj.items():
            if k.startswith("_"):
                continue
            if k not in VALID_KEYS:
                warns.append(f"未知旗標 {k} 已忽略")
                continue
            if type(v) is not type(DEFAULTS[k]) and not (
                    isinstance(DEFAULTS[k], float) and isinstance(v, (int, float))):
                warns.append(f"{k} 型別錯誤({type(v).__name__})→ 用預設")
                continue
            if k == "trail_2021_policy" and v not in TRAIL_2021_POLICIES:
                warns.append(f"trail_2021_policy={v!r} 非法(合法:{TRAIL_2021_POLICIES})→ 用預設 keep_old")
                continue
            if k == "kline_source" and v not in KLINE_SOURCES:
                warns.append(f"kline_source={v!r} 非法(合法:{KLINE_SOURCES})→ 用預設 rest")
                continue
            if k in ("bot_daily_loss_limit_pct", "bot_daily_loss_limit_usdt") and float(v) < 0:
                warns.append(f"{k}={v} 為負 → 用預設 0(停用);如要停用請明確設 0")
                continue
            cfg[k] = float(v) if isinstance(DEFAULTS[k], float) else v
    except Exception as e:
        return dict(DEFAULTS), [f"guards.json 解析失敗({type(e).__name__})→ 全部 OFF"]
    return cfg, warns


def _pos_num(v):
    try:
        return float(v or 0.0) > 0
    except (TypeError, ValueError):
        return False


def enabled_flags(cfg):
    _RL_SAFE_DEFAULT = {"rate_limit_respect_retry_after", "rate_limit_cooldown_on_418"}
    out = []
    for k, v in cfg.items():
        if k in _RL_SAFE_DEFAULT:
            continue
        if isinstance(v, bool) and v:
            out.append(k)
        elif k == "log_rotate_mb" and v:
            out.append(f"log_rotate_mb={v}")
        elif k == "err_throttle_s" and _pos_num(v):
            out.append(f"err_throttle_s={v}")
        elif k == "bot_daily_loss_limit_pct" and _pos_num(v):
            shadowed = "(取代usdt)" if _pos_num(cfg.get("bot_daily_loss_limit_usdt")) else ""
            out.append(f"bot_daily_loss_limit_pct={v}%{shadowed}")
        elif k == "bot_daily_loss_limit_usdt" and _pos_num(v) and \
                not _pos_num(cfg.get("bot_daily_loss_limit_pct")):
            out.append(f"bot_daily_loss_limit_usdt={v}")
        elif k == "reserved_symbols" and v:
            out.append(f"reserved_symbols={','.join(sorted(v))}")
    return sorted(out)


_AMBIGUOUS_PAT = ("timed out", "timeout", "Timeout", "URLError", "Connection",
                  "ConnectionReset", "RemoteDisconnected", "IncompleteRead", "BadStatusLine")
_TRANSIENT_PAT = ("-1003", "Too many requests", "HTTP 429", "HTTP 418",
                  "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")


def classify_order_error(err_str):
    t = str(err_str)
    if any(x in t for x in ("HTTP 429", "HTTP 418", "-1003", "Too many requests")):
        return "TRANSIENT"
    if any(x in t for x in ("HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")):
        return "AMBIGUOUS"
    if any(x in t for x in _AMBIGUOUS_PAT):
        return "AMBIGUOUS"
    return "HARD"


_CID_SAFE = re.compile(r"[^A-Za-z0-9_-]")


CLIENT_ID_PREFIX = "pt-"


def make_client_id(sid, bar_t, kind, salt=""):
    h = hashlib.md5(f"{sid}|{salt}".encode("utf-8")).hexdigest()[:10]
    base = f"{CLIENT_ID_PREFIX}{h}-{int(bar_t) % 10**10}-{_CID_SAFE.sub('', str(kind))[:2]}"
    return base[:32]


def is_own_client_id(cid, prefix=CLIENT_ID_PREFIX):
    return isinstance(cid, str) and cid.startswith(prefix)


def own_open_orders(orders, prefix=CLIENT_ID_PREFIX):
    out = []
    for o in orders or []:
        if not isinstance(o, dict):
            continue
        cid = o.get("clientOrderId")
        if is_own_client_id(cid, prefix):
            out.append(cid)
    return out


def own_algo_orders(algos, position_side=None, prefix=CLIENT_ID_PREFIX):
    out = []
    for a in algos or []:
        if not isinstance(a, dict) or not a.get("algoId"):
            continue
        if position_side and (a.get("positionSide") or "").upper() not in (position_side, "BOTH"):
            continue
        if is_own_client_id(a.get("clientAlgoId"), prefix):
            out.append(a["algoId"])
    return out


_BENIGN_CANCEL = re.compile(r'"code"\s*:\s*-201[13]\b')
_DUP_ORDER = re.compile(r'"code"\s*:\s*-4015\b|duplicate', re.IGNORECASE)


def is_benign_cancel_err(err):
    return bool(_BENIGN_CANCEL.search(str(err)))


def is_duplicate_order_err(err):
    return bool(_DUP_ORDER.search(str(err)))


def adoptable_algo_ids(algos, position_side=None, prefix=CLIENT_ID_PREFIX):
    out = []
    for a in algos or []:
        if not isinstance(a, dict) or not a.get("algoId"):
            continue
        if position_side and (a.get("positionSide") or "").upper() not in (position_side, "BOTH"):
            continue
        if a.get("clientAlgoId"):
            continue
        out.append(a["algoId"])
    return out


def _algo_trigger(a):
    for k in ("triggerPrice", "stopPrice"):
        try:
            v = float(a.get(k))
            if v > 0:
                return v
        except (TypeError, ValueError):
            continue
    return None


def adopt_legacy_stop(algos, position_side, sl, qty, tick=0.0):
    cands = [a for a in (algos or [])
             if isinstance(a, dict) and a.get("algoId") and not a.get("clientAlgoId")
             and (not position_side or (a.get("positionSide") or "").upper() in (position_side, "BOTH"))]
    if not cands:
        return [], "no_unlabeled_algo"
    if len(cands) > 1:
        return [], "ambiguous_multiple_unlabeled"
    a = cands[0]
    trig = _algo_trigger(a)
    if trig is None:
        return [], "no_trigger_price"
    try:
        sl = float(sl)
    except (TypeError, ValueError):
        return [], "bad_state_sl"
    tol = max(2.0 * float(tick or 0.0), abs(sl) * 1e-6)
    if abs(trig - sl) > tol:
        return [], "trigger_price_mismatch"
    try:
        q = float(a.get("quantity"))
    except (TypeError, ValueError):
        q = None
    if q and qty:
        if abs(q - float(qty)) / max(abs(float(qty)), 1e-12) > 0.01:
            return [], "qty_mismatch"
    return [a["algoId"]], "adopted"


def resolve_reserved_sides(cfg, rec=None):
    out = {}
    for s in (cfg.get("reserved_symbols") or []):
        out.setdefault(str(s).upper(), set()).update({"LONG", "SHORT", "BOTH"})
    if cfg.get("reserve_untracked_symbols") and isinstance(rec, dict):
        rows = list(rec.get("untracked_positions") or []) + list(rec.get("qty_mismatch") or [])
        for row in rows:
            if not isinstance(row, dict) or not row.get("symbol"):
                continue
            ps = str(row.get("positionSide") or "BOTH").upper()
            out.setdefault(str(row["symbol"]).upper(), set()).add(ps)
    return out


def reserved_entry_block(symbol, direction, hedge, reserved_sides):
    sides = (reserved_sides or {}).get(symbol)
    if not sides:
        return False, None
    if not hedge:
        return True, "reserved_oneway_any_side"
    if "BOTH" in sides:
        return True, "reserved_side_both"
    want = "LONG" if direction == 1 else "SHORT"
    if want in sides:
        return True, f"reserved_side_{want.lower()}"
    return False, None


def resolve_reserved_symbols(cfg, rec=None):
    return set(resolve_reserved_sides(cfg, rec))


def bot_unrealized(pos_map, marks):
    total = 0.0
    missing = []
    for _sid, p in (pos_map or {}).items():
        if not isinstance(p, dict):
            continue
        sym = p.get("symbol")
        try:
            m = float((marks or {})[sym])
            total += (m - float(p["entry"])) * float(p["qty"]) * (1.0 if int(p["dir"]) == 1 else -1.0)
        except (KeyError, TypeError, ValueError):
            missing.append(sym)
    return total, missing


def resolve_bot_daily_limit(cfg, equity_open):
    def _f(v):
        try:
            return float(v or 0.0)
        except (TypeError, ValueError):
            return 0.0
    pct = _f(cfg.get("bot_daily_loss_limit_pct"))
    usdt = _f(cfg.get("bot_daily_loss_limit_usdt"))
    if pct > 0:
        eq = _f(equity_open)
        if eq > 0:
            return pct / 100.0 * eq, "pct"
        return 0.0, "pct_no_base"
    if usdt > 0:
        return usdt, "usdt"
    return 0.0, "off"


def day_start_ms(day_key_str):
    try:
        return int(datetime.strptime(day_key_str, "%Y-%m-%d")
                   .replace(tzinfo=timezone.utc).timestamp() * 1000)
    except (TypeError, ValueError):
        return None


def net_usdt_transfers(rows):
    net = 0.0
    skipped = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        if (r.get("incomeType") or "").upper() != "TRANSFER":
            continue
        asset = (r.get("asset") or "").upper()
        try:
            v = float(r.get("income"))
        except (TypeError, ValueError):
            skipped.append(asset or "?")
            continue
        if not math.isfinite(v):
            skipped.append(asset or "?")
            continue
        if asset != "USDT":
            skipped.append(asset or "?")
            continue
        net += v
    return net, skipped


def effective_bot_base(bot_day):
    if not isinstance(bot_day, dict):
        return None
    try:
        eq = float(bot_day.get("equity_open") or 0.0)
    except (TypeError, ValueError):
        return None
    if eq <= 0:
        return None
    try:
        net = float(bot_day.get("transfer_net") or 0.0)
    except (TypeError, ValueError):
        net = 0.0
    return eq + net


def bot_kill_switch_state(bot_day, unreal_now, limit_usdt):
    try:
        lim = float(limit_usdt or 0.0)
    except (TypeError, ValueError):
        lim = 0.0
    if lim <= 0 or not isinstance(bot_day, dict):
        return False, 0.0
    try:
        pnl = (float(bot_day.get("realized", 0.0)) + float(unreal_now)
               - float(bot_day.get("unreal_open", 0.0)))
    except (TypeError, ValueError):
        return False, 0.0
    return (pnl <= -lim), pnl


def side_fill_qty(rows, position_side, side):
    ps = (position_side or "").upper()
    want = (side or "").upper()
    tot = 0.0
    for t in rows or []:
        if not isinstance(t, dict):
            continue
        tps = (t.get("positionSide") or "").upper()
        if ps and tps and tps not in (ps, "BOTH"):
            continue
        if (t.get("side") or "").upper() != want:
            continue
        try:
            tot += abs(float(t.get("qty") or 0.0))
        except (TypeError, ValueError):
            continue
    return tot


def settle_attribution(rows, pos_qty, position_side, entry_side, exit_side,
                       symbol=None, reserved_sides=None, window_degraded=False, rel_tol=0.02):
    if not isinstance(rows, list):
        return False, "no_rows", {}
    sides = (reserved_sides or {}).get(symbol) if symbol else None
    if sides:
        want = (position_side or "BOTH").upper()
        if want in sides or "BOTH" in sides or not position_side:
            return False, "reserved_side", {"reserved_sides": sorted(sides)}
    if window_degraded:
        return True, "ok_degraded_window", {"degraded": True}
    try:
        q = abs(float(pos_qty or 0.0))
    except (TypeError, ValueError):
        return False, "bad_pos_qty", {}
    if q <= 0:
        return False, "bad_pos_qty", {}
    open_q = side_fill_qty(rows, position_side, entry_side)
    close_q = side_fill_qty(rows, position_side, exit_side)
    tol = max(float(rel_tol) * q, 1e-9)
    if abs(open_q - q) > tol or abs(close_q - q) > tol:
        kind = "excess" if (open_q > q + tol or close_q > q + tol) else "shortfall"
        return False, "qty_mismatch", {"pos_qty": q, "window_open_qty": round(open_q, 8),
                                       "window_close_qty": round(close_q, 8), "kind": kind}
    return True, "ok", {"pos_qty": q}


def pending_action(item, now_ms, cfg):
    if not isinstance(item, dict):
        return "abandon", "bad_item"
    try:
        attempts = int(item.get("attempts", 0) or 0)
    except (TypeError, ValueError):
        attempts = 0
    try:
        max_att = int(cfg.get("settle_pending_max_attempts") or 0)
    except (TypeError, ValueError):
        max_att = 0
    if max_att > 0 and attempts >= max_att:
        return "abandon", "max_attempts"
    try:
        age_h = (float(now_ms) - float(item.get("close_srv_ms", 0) or 0)) / 3_600_000.0
    except (TypeError, ValueError):
        return "abandon", "bad_close_ts"
    try:
        max_age = float(cfg.get("settle_pending_max_age_h") or 0.0)
    except (TypeError, ValueError):
        max_age = 0.0
    if max_age > 0 and age_h > max_age:
        return "abandon", "max_age"
    return "retry", "ok"


def pending_terminal(reason, detail=None):
    kind = (detail or {}).get("kind")
    if kind == "excess":
        return False
    if reason in ("reserved_side", "bad_pos_qty"):
        return False
    return True


def settle_alert_level(reason, detail=None):
    kind = (detail or {}).get("kind")
    if kind == "shortfall":
        return "info", "窗內少了自己的成交(入帳或時鐘延遲)"
    return "warn", {
        "excess": "窗內有不屬於本 lane 的成交",
        "reserved_side": "該 symbol/方向已知有 bot 以外的行為者",
        "no_rows": "讀不到 userTrades,無從驗證歸屬",
        "bad_pos_qty": "部位數量不可用,無從驗證歸屬",
    }.get(kind or reason, str(reason))


def reconcile_dirty_symbols(rec):
    dirty = set()
    if not isinstance(rec, dict):
        return dirty
    for u in rec.get("untracked_positions") or []:
        if isinstance(u, dict) and u.get("symbol"):
            dirty.add(u["symbol"])
    for m in rec.get("qty_mismatch") or []:
        if isinstance(m, dict) and m.get("symbol"):
            dirty.add(m["symbol"])
    return dirty


def own_orders_mode(cfg):
    if not cfg.get("cancel_own_orders_only"):
        return False, None
    if not cfg.get("idempotent_orders"):
        return False, ("cancel_own_orders_only=ON 但 idempotent_orders=OFF → bot 自己的單無 "
                       f"'{CLIENT_ID_PREFIX}' clientOrderId、無法辨識 → 已降級為 cancel_all"
                       "(會撤掉該 symbol 的所有掛單,含手動單)。請同時開啟 idempotent_orders。")
    return True, None


def pre_trade_check(equity, open_notionals, new_symbol, new_notional, cfg, day_pnl_pct=None):
    if not cfg.get("pretrade_risk"):
        return True, "pretrade_risk_off"
    if equity is None or equity <= 0:
        return False, "equity_unreadable_fail_closed"
    if day_pnl_pct is not None and day_pnl_pct <= -float(cfg["daily_loss_limit_pct"]):
        return False, "kill_switch_daily_loss"
    tot = sum(abs(float(v.get("notional", 0) or 0)) for v in open_notionals.values()
              if isinstance(v, dict)) + abs(new_notional)
    if tot / equity * 100.0 > float(cfg["max_total_notional_pct"]):
        return False, "max_total_notional_pct"
    sym_tot = sum(abs(float(v.get("notional", 0) or 0)) for v in open_notionals.values()
                  if isinstance(v, dict) and v.get("symbol") == new_symbol) + abs(new_notional)
    if sym_tot / equity * 100.0 > float(cfg["max_symbol_notional_pct"]):
        return False, "max_symbol_notional_pct"
    if abs(new_notional) / equity > float(cfg["max_position_leverage"]):
        return False, "max_position_leverage"
    return True, "ok"


def kill_switch_state(day_start_equity, equity, cfg):
    if not day_start_equity or day_start_equity <= 0 or equity is None:
        return False, 0.0
    pnl = (equity / day_start_equity - 1.0) * 100.0
    return (cfg.get("pretrade_risk", False) and pnl <= -float(cfg["daily_loss_limit_pct"])), pnl


def day_key(ts=None):
    dt = datetime.fromtimestamp(ts, tz=timezone.utc) if ts else datetime.now(timezone.utc)
    return dt.strftime("%Y-%m-%d")


def est_liq_distance_pct(equity, total_notional, mmr=0.005):
    if not equity or equity <= 0 or not total_notional or total_notional <= 0:
        return 0.0
    return max(0.0, equity / total_notional - mmr)


def liq_check(entry, sl, equity, total_notional_incl_new, cfg):
    if not cfg.get("liq_guard"):
        return True, {"reason": "liq_guard_off"}
    if not entry or entry <= 0:
        return False, {"reason": "bad_entry_fail_closed"}
    stop_dist = abs(entry - sl) / entry
    est = est_liq_distance_pct(equity, total_notional_incl_new, float(cfg["liq_mmr_est"]))
    ok = stop_dist * float(cfg["liq_buffer_mult"]) <= est
    return ok, {"reason": "ok" if ok else "stop_beyond_liq_buffer",
                "stop_dist_pct": round(stop_dist * 100, 3), "est_liq_dist_pct": round(est * 100, 3)}


def weekend_block(now_utc, cfg):
    if not cfg.get("weekend_no_new"):
        return False
    wd, hr = now_utc.weekday(), now_utc.hour
    return (wd == 4 and hr >= 20) or wd in (5, 6)


US_MARKET_HOLIDAYS = frozenset({
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
})
US_HOLIDAY_YEARS = frozenset({2026, 2027})


def us_holiday_block(now_utc, cfg):
    if not cfg.get("us_holiday_no_new"):
        return False
    if now_utc.date().isoformat() in US_MARKET_HOLIDAYS:
        return True
    if now_utc.hour >= 20 and (now_utc + timedelta(days=1)).date().isoformat() in US_MARKET_HOLIDAYS:
        return True
    return False


def us_holiday_calendar_stale(now_utc, cfg):
    return bool(cfg.get("us_holiday_no_new")) and (now_utc.year not in US_HOLIDAY_YEARS)


def weekend_only_entry_ok(now_utc):
    return now_utc.weekday() in (5, 6)


def weekend_holiday_entry_skip(sid, weekend_lane_ids, now_utc, cfg):
    if sid in weekend_lane_ids:
        if not weekend_only_entry_ok(now_utc):
            return "weekend_lane_weekday_no_entry"
        return None
    if weekend_block(now_utc, cfg):
        return "weekend_no_new"
    if us_holiday_block(now_utc, cfg):
        return "us_holiday_no_new"
    return None


def _load_lane_specs(path, assert_spec_keys, fname, noun):
    warns = []
    if not os.path.exists(path):
        return [], warns
    try:
        obj = json.load(open(path, encoding="utf-8"))
    except Exception as e:
        return [], [f"{fname} 解析失敗({type(e).__name__})→ 不載入{noun}"]
    specs = obj.get("portfolio", obj) if isinstance(obj, dict) else obj
    if not isinstance(specs, list):
        return [], [f"{fname} 結構非 list/含 portfolio → 不載入{noun}"]
    clean = [s for s in specs if isinstance(s, dict) and not (
        isinstance(s.get("id"), str) and s.get("id", "").startswith("_"))]
    if assert_spec_keys is not None:
        for s in clean:
            try:
                assert_spec_keys(s)
            except Exception as e:
                return [], [f"{fname} spec 鍵驗證失敗 → 不載入{noun}:{str(e)[:200]}"]
    return clean, warns


def load_weekend_lane_specs(path, assert_spec_keys=None):
    return _load_lane_specs(path, assert_spec_keys, "weekend_lanes.json", "週末 lane")


def load_extra_lane_specs(path, assert_spec_keys=None):
    return _load_lane_specs(path, assert_spec_keys, "extra_lanes.json", "額外 lane")


def load_research_lane_specs(path, assert_spec_keys=None):
    return _load_lane_specs(path, assert_spec_keys, "research_lanes.json", "研究 lane")


def _lane_id_key(sid):
    return sid.lower() if isinstance(sid, str) else sid


def merge_additive_specs(specs, new_specs, tag):
    merged = list(specs or [])
    existing = {}
    for s in merged:
        if isinstance(s, dict):
            existing.setdefault(_lane_id_key(s.get("id")), s.get("id"))
    added, warns = [], []
    for s in new_specs or []:
        if not isinstance(s, dict):
            continue
        nid = s.get("id")
        key = _lane_id_key(nid)
        if key in existing:
            other = existing[key]
            if other != nid:
                warns.append(f"[{tag}] skip {nid}: id 與現役 {other} 大小寫不分相同"
                             "(同 symbol 同策略雙載會互搶單)")
            continue
        merged.append(s)
        existing[key] = nid
        added.append(nid)
    return merged, added, warns


class ErrThrottle:

    def __init__(self, window_s, max_keys=512):
        try:
            self.window_s = float(window_s or 0.0)
        except (TypeError, ValueError):
            self.window_s = 0.0
        self.max_keys = int(max_keys)
        self._last = {}
        self._n = {}

    def check(self, key, now_s):
        if self.window_s <= 0:
            return True, 0
        try:
            now = float(now_s)
        except (TypeError, ValueError):
            return True, 0
        last = self._last.get(key)
        if last is not None and 0 <= now - last < self.window_s:
            self._n[key] = self._n.get(key, 0) + 1
            return False, self._n[key]
        suppressed = self._n.pop(key, 0)
        if key not in self._last and len(self._last) >= self.max_keys:
            self._prune(now)
        self._last[key] = now
        return True, suppressed

    def _prune(self, now):
        stale = [k for k, t in self._last.items() if not (0 <= now - t < self.window_s)]
        for k in stale:
            self._last.pop(k, None)
            self._n.pop(k, None)


_AUTH_ERR = re.compile(r"-2015\b|\bHTTP 401\b|\b401\b")


def is_auth_err(err):
    return bool(_AUTH_ERR.search(str(err or "")))


_ERR_CODE_RE = re.compile(r'"code"\s*:\s*(-?\d+)')
_ERR_HTTP_RE = re.compile(r"^(\w+: )?HTTP (\d+) \w+ \S+ -> ")
_ERR_DIGITS_RE = re.compile(r"\d+")


def err_signature(err, n=40):
    s = str(err or "")
    m = _ERR_CODE_RE.search(s)
    if m:
        return "code:" + m.group(1)
    pm = _ERR_HTTP_RE.match(s)
    if pm:
        head, rest = f"{pm.group(1) or ''}HTTP {pm.group(2)} ", s[pm.end():]
    else:
        head, rest = "", s
    return (head + _ERR_DIGITS_RE.sub("#", rest))[:n]


def account_ks_base(day_start_equity, transfer_net):
    try:
        base = float(day_start_equity)
    except (TypeError, ValueError):
        return day_start_equity, 0.0
    if not math.isfinite(base) or base <= 0:
        return day_start_equity, 0.0
    if transfer_net is None:
        return day_start_equity, 0.0
    try:
        net = float(transfer_net)
    except (TypeError, ValueError):
        return day_start_equity, 0.0
    if not math.isfinite(net) or net == 0.0:
        return day_start_equity, 0.0
    return base + net, net


def parse_slip_table(obj, base_slip):
    out = {}
    if not isinstance(obj, dict):
        return out
    try:
        base = float(base_slip)
    except (TypeError, ValueError):
        return out
    syms = obj.get("symbols")
    if not isinstance(syms, dict):
        return out
    for sym, row in syms.items():
        if not isinstance(row, dict):
            continue
        v = row.get("slippage")
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(f) or f < 0:
            continue
        out[str(sym)] = max(base, f)
    return out


def trail_replace_decision(direction, new_sl, cur_px, policy):
    if cur_px is None or cur_px <= 0:
        return "PROCEED"
    through = (cur_px <= new_sl) if direction == 1 else (cur_px >= new_sl)
    if not through:
        return "PROCEED"
    return "MARKET_CLOSE" if policy == "market_close" else "SKIP_KEEP_OLD"


def reconcile_positions(state_pos, exchange_positions, open_algos_by_symbol):
    tracked = {}
    for k, v in (state_pos or {}).items():
        if isinstance(v, dict) and v.get("symbol"):
            key = (v["symbol"], (v.get("ps") or "BOTH"))
            tracked[key] = tracked.get(key, 0.0) + abs(float(v.get("qty", 0) or 0))
    ex = {}
    for p in exchange_positions or []:
        amt = float(p.get("positionAmt", 0) or 0)
        if abs(amt) <= 0:
            continue
        key = (p.get("symbol"), (p.get("positionSide") or "BOTH"))
        ex[key] = ex.get(key, 0.0) + abs(amt)
    untracked = [{"symbol": s, "positionSide": ps, "qty": q}
                 for (s, ps), q in sorted(ex.items()) if (s, ps) not in tracked]
    mismatch = [{"symbol": s, "positionSide": ps, "state_qty": tracked[(s, ps)], "exchange_qty": q}
                for (s, ps), q in sorted(ex.items())
                if (s, ps) in tracked and abs(tracked[(s, ps)] - q) / max(q, 1e-12) > 0.05]
    orphan = []
    for sym, algos in (open_algos_by_symbol or {}).items():
        has_pos = any(s == sym for (s, _ps) in ex)
        if not has_pos:
            for a in algos or []:
                if isinstance(a, dict) and a.get("algoId"):
                    orphan.append({"symbol": sym, "algoId": a.get("algoId"),
                                   "positionSide": a.get("positionSide")})
    return {"untracked_positions": untracked, "orphan_algos": orphan, "qty_mismatch": mismatch,
            "clean": not (untracked or orphan or mismatch)}


def clock_decision(offset_ms, warn_ms=1000, hard_ms=5000):
    a = abs(offset_ms)
    if a >= hard_ms:
        return "HARD"
    if a >= warn_ms:
        return "WARN"
    return "OK"


def should_rotate(size_bytes, rotate_mb):
    return bool(rotate_mb) and rotate_mb > 0 and size_bytes >= rotate_mb * 1024 * 1024


def rotated_name(path, ts=None):
    stamp = datetime.fromtimestamp(ts or time.time(), tz=timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{path}.{stamp}"


def mask_close_push(sym, side_txt, reason, pnl, notional, roi_pct, masked):
    if not masked:
        return None
    pct = (pnl / notional * 100.0) if notional else 0.0
    return f"📕 [CLOSE] {sym} {side_txt} {reason} | 損益 {pct:+.2f}%(名目) | ROI {roi_pct:+.2f}%"
