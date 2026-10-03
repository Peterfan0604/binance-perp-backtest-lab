# -*- coding: utf-8 -*-
import math
import statistics

SPEC_VERSION = "G4-v1"
SID_PREFIX = "LS_"
LANE_TAG = "LISTING_SHORT"

HOUR_MS = 3_600_000
ENTRY_AFTER_MS = 25 * HOUR_MS
FIRSTDAY_BARS = 24
FIRSTDAY_MIN_QV = 1_000_000.0
STOP_PCT = 0.25
BACKSTOP_PCT = 0.50
HOLD_MS = 168 * HOUR_MS
ENTRY_GRACE_MS = 60 * 60 * 1000
LATE_FILL_MS = 2 * 60 * 1000
T0_LOOKUP_AFTER_MS = 5 * 60 * 1000
T0_LOOKUP_EVERY_MS = 10 * 60 * 1000
T0_LOOKBACK_MS = 6 * HOUR_MS
SCAN_EVERY_MS = 10 * 60 * 1000
LISTING_LOOKBACK_MS = 48 * HOUR_MS
NO_VOLUME_GIVEUP_MS = 72 * HOUR_MS
EVENT_KEEP_MS = 14 * 24 * HOUR_MS
FUNDINFO_TTL_MS = 60 * 1000
KILL_LOG = math.log(0.80)
CHECKPOINTS = (50, 100, 200)
HIST = {"mean_all": 0.0287, "mean_recent": 0.0206, "stop_all": 0.28, "stop_recent": 0.33,
        "fund_all": -0.0031, "fund_recent": -0.0070}
BACKSTOP_NEAR = 0.98
FLAT_CONFIRM_MS = 50 * 1000
ENTER_SETTLE_MS = 2 * 60 * 1000
MAX_ENTRY_ATTEMPTS = 2
FINALIZE_DELAY_MS = 60 * 1000
FINALIZE_RETRY_MS = 55 * 1000
FINALIZE_ESTIMATE_AFTER_MS = 24 * HOUR_MS
LATE_UPGRADE_MS = 7 * 24 * HOUR_MS
INCOME_CHUNK_MS = 6 * 24 * HOUR_MS
INCOME_PAD_MS = 5 * 60 * 1000
INCOME_PAD_END_MS = 15 * 60 * 1000
INCOME_ERR_RETRY_MS = 10 * 60 * 1000
NEEDS_BACKSTOP_PUSH_MS = 5 * 60 * 1000
DELIST_STALE_MS = 3 * HOUR_MS
POS_READ_TRIES, POS_READ_SLEEP_S = 3, 0.7
CLEANUP_MAX_TRIES = 30
CLOSE_FAIL_PUSH_EVERY_MS = HOUR_MS

PAPER_FEE = 0.0005
PAPER_SLIP_FIX, PAPER_SLIP_RANGE = 0.0002, 0.02
REAL_FEE_EST = 0.0005

DEFAULT_SIZE_PCT = 5.0
DEFAULT_MAX_OPEN = 6
DEFAULT_LEVERAGE = 3

STABLE_BASES = {"USDC", "BUSD", "TUSD", "FDUSD", "USDP", "DAI", "USDE", "USD1", "PYUSD", "XUSD", "BFUSD", "RLUSD",
                "U", "EUR", "EURI", "AEUR"}
GOLD_TOKEN_BASES = {"PAXG", "XAUT"}
OLD_INDEX = {"DEFIUSDT", "BTCDOMUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT", "DOTECOUSDT"}

REASON_WORDS = {"time": "持有 7 天到期", "stop": "停損(整點開盤 ≥ +25%)", "backstop": "保險停損(+50%)",
                "fund1h": "結算改成 1 小時", "kill_switch": "帳戶斷路器清倉", "delisted": "幣種下市 / 停止交易",
                "external_close": "交易所端被平掉(手動或其他原因)"}

_CACHE = {"xinfo": None, "xinfo_ms": 0, "finfo": None, "finfo_ms": 0}


def flag_on(guards, mode):
    g = guards or {}
    return bool(g.get("listing_short")) if mode == "real" else bool(g.get("listing_short_paper"))


def has_work(ls):
    if not isinstance(ls, dict):
        return False
    if ls.get("pos") or ls.get("algo_cleanup"):
        return True
    if any(isinstance(e, dict) and e.get("status") == "entering" for e in (ls.get("events") or {}).values()):
        return True
    return any(isinstance(c, dict) and (not c.get("final") or c.get("late_check")) for c in ls.get("closed") or [])


def needs_tick(st):
    return has_work((st or {}).get("ls"))


def position_view(st):
    out = {}
    ls = (st or {}).get("ls") or {}
    for sym, p in (ls.get("pos") or {}).items():
        if isinstance(p, dict):
            out[SID_PREFIX + sym] = {"symbol": sym, "ps": p.get("ps"), "qty": p.get("qty"), "dir": -1,
                                     "entry": p.get("entry"), "notional": p.get("notional")}
    return out


def reconcile_view(st):
    out = position_view(st)
    ls = (st or {}).get("ls") or {}
    for sym, ev in (ls.get("events") or {}).items():
        m = ev.get("entering") if isinstance(ev, dict) and ev.get("status") == "entering" else None
        if isinstance(m, dict) and SID_PREFIX + sym not in out:
            out[SID_PREFIX + sym] = {"symbol": sym, "ps": m.get("ps"), "qty": m.get("qty"), "dir": -1,
                                     "entry": m.get("ref"), "notional": float(m.get("qty") or 0) * float(m.get("ref") or 0)}
    return out


def is_crypto_perp(meta):
    if not isinstance(meta, dict):
        return False
    sym = str(meta.get("symbol") or "")
    if "_" in sym or not sym.endswith("USDT") or len(sym) <= 4:
        return False
    if meta.get("quoteAsset") != "USDT" or meta.get("contractType") != "PERPETUAL":
        return False
    if meta.get("underlyingType") != "COIN":
        return False
    if sym in OLD_INDEX:
        return False
    base = sym[:-4]
    return base not in STABLE_BASES and base not in GOLD_TOKEN_BASES


def parse_filters(meta):
    step = min_qty = tick = min_notional = 0.0
    for f in (meta or {}).get("filters", []) or []:
        ft = f.get("filterType")
        try:
            if ft == "LOT_SIZE":
                step = float(f["stepSize"]); min_qty = float(f["minQty"])
            elif ft == "PRICE_FILTER":
                tick = float(f["tickSize"])
            elif ft in ("MIN_NOTIONAL", "NOTIONAL"):
                min_notional = float(f.get("notional", f.get("minNotional", 0)) or 0)
        except (KeyError, TypeError, ValueError):
            continue
    return step, min_qty, tick, min_notional


def parse_klines(rows):
    out = {}
    for r in rows or []:
        try:
            t = int(r[0])
            out[t] = dict(t=t, o=float(r[1]), h=float(r[2]), l=float(r[3]), c=float(r[4]),
                          v=float(r[5]), qv=float(r[7]))
        except (TypeError, ValueError, IndexError):
            continue
    return [out[t] for t in sorted(out)]


def first_bar_with_volume(bars):
    for b in bars:
        if b["v"] > 0:
            return b["t"]
    return None


def firstday_qv(bars, t0):
    by_t = {b["t"]: b for b in bars}
    want = [t0 + k * HOUR_MS for k in range(FIRSTDAY_BARS)]
    if any(t not in by_t for t in want):
        return None
    return float(sum(by_t[t]["qv"] for t in want))


def bar_range(b):
    try:
        return max(0.0, (b["h"] - b["l"]) / b["o"]) if b and b["o"] > 0 else 0.0
    except (KeyError, TypeError, ZeroDivisionError):
        return 0.0


def floor_hour(ms):
    return int(ms) // HOUR_MS * HOUR_MS


def size_qty(equity, size_pct, risk_scale, price, step, min_qty, min_notional):
    if not equity or equity <= 0:
        return 0.0, 0.0, "equity_unreadable"
    if not price or price <= 0:
        return 0.0, 0.0, "price_unreadable"
    target = float(equity) * float(size_pct) / 100.0 * float(risk_scale or 1.0)
    raw = target / price
    qty = math.floor(raw / step + 1e-9) * step if step and step > 0 else raw
    qty = float(f"{qty:.12g}")
    if qty <= 0 or (min_qty and qty < min_qty - 1e-12):
        return 0.0, 0.0, "below_min_qty"
    notional = qty * price
    if min_notional and notional < min_notional:
        return 0.0, 0.0, "below_min_notional"
    return qty, notional, "ok"


def exit_reason(hour_ms, entry_due_ms, open_px, entry_px, fund_interval_h):
    if hour_ms >= entry_due_ms + HOLD_MS:
        return "time"
    if open_px is not None and entry_px and open_px >= entry_px * (1.0 + STOP_PCT):
        return "stop"
    if fund_interval_h is not None and fund_interval_h <= 1:
        return "fund1h"
    return None


def has_1h_gap(times):
    ts = sorted(int(t) for t in times)
    return any(0 < b - a <= HOUR_MS + 5 * 60 * 1000 for a, b in zip(ts, ts[1:]))


def parse_income(rows):
    out = dict(arrived=False, realized=0.0, commission=0.0, funding=0.0, other_fee={})
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        typ = r.get("incomeType")
        asset = str(r.get("asset") or "USDT").upper()
        try:
            v = float(r.get("income", 0) or 0)
        except (TypeError, ValueError):
            continue
        if typ == "REALIZED_PNL":
            out["arrived"] = True
            if asset == "USDT":
                out["realized"] += v
        elif typ == "COMMISSION":
            if asset == "USDT":
                out["commission"] += v
            else:
                out["other_fee"][asset] = out["other_fee"].get(asset, 0.0) + v
        elif typ == "FUNDING_FEE" and asset == "USDT":
            out["funding"] += v
    out["total"] = out["realized"] + out["commission"] + out["funding"]
    return out


def checkpoint_stats(closed):
    fin = [c for c in closed if c.get("final") and c.get("ret") is not None]
    rets = [float(c["ret"]) for c in fin]
    n = len(rets)
    if n == 0:
        return dict(n=0)
    mean = sum(rets) / n
    sd = statistics.stdev(rets) if n > 1 else 0.0
    t = mean / (sd / math.sqrt(n)) if sd > 0 else 0.0
    reasons = {}
    for c in fin:
        reasons[c.get("reason")] = reasons.get(c.get("reason"), 0) + 1
    fund = [float(c.get("fund_usdt") or 0) / float(c["notional"]) for c in fin if c.get("notional")]
    return dict(n=n, mean=mean, median=statistics.median(rets), sd=sd, t=t,
                win=sum(1 for r in rets if r > 0) / n, reasons=reasons,
                stop_share=(reasons.get("stop", 0) / n), fund_mean=(sum(fund) / len(fund)) if fund else 0.0)


def summary(ls, now, entries_on=None):
    return {"ver": ls.get("ver"), "entries_on": entries_on,
            "open": [{"symbol": s, "entry": p.get("entry"), "qty": p.get("qty"),
                      "held_h": round((now - int(p.get("due_ms") or now)) / HOUR_MS, 1),
                      "last_open": p.get("last_open"), "backstop": p.get("backstop"), "closing": p.get("closing"),
                      "needs_backstop": bool(p.get("needs_backstop"))}
                     for s, p in sorted((ls.get("pos") or {}).items())],
            "watch": sorted(s for s, e in (ls.get("events") or {}).items() if e.get("status") == "watch"),
            "entering": sorted(s for s, e in (ls.get("events") or {}).items() if e.get("status") == "entering"),
            "n_closed": ls.get("n_closed"), "cum_pnl": round(float(ls.get("cum_pnl") or 0.0), 4),
            "cum_ret": round(float(ls.get("cum_ret") or 0.0), 5),
            "k1_equity_factor": round(math.exp(float(ls.get("cum_log") or 0.0)), 5),
            "start_equity": ls.get("start_equity"), "kill_tripped": bool(ls.get("kill_tripped")),
            "pending_finalize": sum(1 for c in ls.get("closed", []) if not c.get("final")),
            "algo_cleanup": len(ls.get("algo_cleanup") or []), "counts": ls.get("counts")}


def _new_state(ctx, now, equity):
    return {"ver": SPEC_VERSION, "activated_ms": int(now), "start_equity": float(equity or 0.0),
            "paper_equity": float(equity or 0.0) if ctx.mode != "real" else None,
            "events": {}, "pos": {}, "closed": [], "cum_pnl": 0.0, "cum_ret": 0.0, "cum_log": 0.0, "n_closed": 0,
            "counts": {},
            "kill_alerted": False, "kill_tripped": False, "checkpoints_done": [], "last_scan_ms": 0,
            "algo_cleanup": []}


def _cfg(ctx):
    g = ctx.guards or {}

    def num(k, d, cast, allow_zero):
        try:
            v = cast(g.get(k, d))
        except (TypeError, ValueError):
            return d
        if v != v or v < 0 or (v == 0 and not allow_zero):
            return d
        return v
    excl = g.get("listing_short_exclude") or []
    return dict(size_pct=num("listing_short_size_pct", DEFAULT_SIZE_PCT, float, True),
                max_open=num("listing_short_max_open", DEFAULT_MAX_OPEN, int, True),
                leverage=num("listing_short_leverage", DEFAULT_LEVERAGE, int, False),
                exclude={str(s).upper() for s in excl if isinstance(s, str)},
                kill_pause=bool(g.get("listing_short_kill_pause", False)),
                mask=bool(g.get("mask_equity_push", False)),
                idem=bool(g.get("idempotent_orders", False)))


def _count(ls, key):
    ls.setdefault("counts", {})
    ls["counts"][key] = int(ls["counts"].get(key, 0)) + 1


def _push(ctx, api, msg):
    tag = f"[{ctx.acct_tag}]" if getattr(ctx, "acct_tag", "") else ""
    try:
        api.discord_push(ctx.webhook, f"{tag}{msg}")
    except Exception:
        pass


def _usdt(v, mask):
    return "—" if mask else f"{v:+.2f} USDT"


def _err(ctx, api, where, err, sym=None):
    lane = f"{LANE_TAG}:{sym}" if sym else LANE_TAG
    ev = {"type": "error", "lane": lane, "where": where, "err": str(err)[:300]}
    try:
        if api.emit_throttled(ctx, ev):
            print(f"[{lane}] {where}: {str(err)[:160]}")
    except Exception:
        pass


def _equity(ctx, api, ls):
    if ctx.mode != "real":
        if ls is not None:
            return float(ls.get("paper_equity") or 0.0)
        return float(ctx.st.get("equity", ctx.st.get("start_equity", 0.0)) or 0.0)
    st = ctx.st
    try:
        age = api.iso_age_s(st.get("equity_ts"))
    except Exception:
        age = None
    if st.get("equity_src") == "api" and age is not None and age <= 300 and st.get("equity"):
        return float(st["equity"])
    try:
        return float(ctx.bx.account_equity())
    except Exception:
        return None


def _own_stops(api, algos, ps):
    return [a for a in algos or [] if isinstance(a, dict) and a.get("algoId") and api.is_own_client_id(a.get("clientAlgoId"))
            and (not ps or (a.get("positionSide") or "").upper() in (ps, "BOTH"))]


def _algo_qty(a):
    for k in ("quantity", "origQty", "qty"):
        try:
            v = float(a.get(k))
            if v > 0:
                return v
        except (TypeError, ValueError):
            continue
    return 0.0


def _exchange_info(api, now):
    if _CACHE["xinfo"] is None or now - _CACHE["xinfo_ms"] >= SCAN_EVERY_MS:
        _CACHE["xinfo"] = api.public_get(f"{api.FAPI}/fapi/v1/exchangeInfo", {})
        _CACHE["xinfo_ms"] = now
    return _CACHE["xinfo"] or {}


def _symbol_status(api, sym, now):
    try:
        info = _exchange_info(api, now)
    except Exception:
        return None
    for meta in info.get("symbols", []) or []:
        if meta.get("symbol") == sym:
            return meta.get("status") or None
    return "GONE"


def _filters(ctx, api, sym, now):
    f = ctx.filt.get(sym)
    if f and f[0] and f[2]:
        return f
    try:
        for meta in _exchange_info(api, now).get("symbols", []) or []:
            if meta.get("symbol") == sym:
                f = parse_filters(meta)
                ctx.filt[sym] = f
                return f
    except Exception:
        pass
    return f or (0.0, 0.0, 0.0, 0.0)


def _funding_interval(api, sym, now):
    if _CACHE["finfo"] is None or now - _CACHE["finfo_ms"] >= FUNDINFO_TTL_MS:
        rows = api.public_get(f"{api.FAPI}/fapi/v1/fundingInfo", {})
        _CACHE["finfo"] = {r.get("symbol"): r for r in rows if isinstance(r, dict)} if isinstance(rows, list) else {}
        _CACHE["finfo_ms"] = now
    r = (_CACHE["finfo"] or {}).get(sym)
    if not r:
        return None
    try:
        return float(r.get("fundingIntervalHours"))
    except (TypeError, ValueError):
        return None


def _funding_interval_checked(ctx, api, sym, now, p=None):
    try:
        fih = _funding_interval(api, sym, now)
    except Exception as e:
        ctx.emit({"type": "ls_fundinfo_err", "symbol": sym, "err": str(e)[:120]})
        try:
            rows = _funding_rows(api, sym, now - 6 * HOUR_MS, now)
            return 1.0 if has_1h_gap([r["t"] for r in rows]) else None
        except Exception:
            return None
    if (fih is None or fih > 1) and p is not None and has_1h_gap(p.get("fund_times") or []):
        return 1.0
    return fih


def _klines(api, sym, start_ms, limit):
    rows = api.public_get(f"{api.FAPI}/fapi/v1/klines",
                          {"symbol": sym, "interval": "1h", "startTime": int(start_ms), "limit": int(limit)})
    return parse_klines(rows)


def _funding_rows(api, sym, start_ms, end_ms):
    rows = api.public_get(f"{api.FAPI}/fapi/v1/fundingRate",
                          {"symbol": sym, "startTime": int(start_ms), "endTime": int(end_ms), "limit": 1000})
    out = []
    for r in rows or []:
        try:
            mp = r.get("markPrice")
            out.append(dict(t=int(r["fundingTime"]), rate=float(r["fundingRate"]),
                            mark=float(mp) if mp not in (None, "") else None))
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(out, key=lambda x: x["t"])


def _income_rows(ctx, sym, start_ms, end_ms):
    rows, a, end = [], int(start_ms), int(end_ms)
    while a <= end:
        b = min(end, a + INCOME_CHUNK_MS)
        r = ctx.bx._req("GET", "/fapi/v1/income", {"symbol": sym, "startTime": a, "endTime": b, "limit": 1000})
        if not isinstance(r, list):
            raise RuntimeError(f"/fapi/v1/income unexpected response type {type(r).__name__}")
        rows.extend(r)
        a = b + 1
    return rows


def tick(ctx, api):
    st = ctx.st
    now = int(api.now_ms(ctx))
    allow_new = flag_on(ctx.guards, ctx.mode)
    old = st.get("ls")
    if isinstance(old, dict) and old.get("ver") != SPEC_VERSION:
        if has_work(old):
            if not old.get("drain_alerted"):
                old["drain_alerted"] = True
                ctx.emit({"type": "ls_version_drain", "old": old.get("ver"), "new": SPEC_VERSION})
                _push(ctx, api, f"ℹ️ 新上市做空規格 {old.get('ver')} → {SPEC_VERSION}:舊版本還有部位或待結算,"
                                f"照現行出場規則管理到結束;清空後才開始新版本的事件")
            allow_new = False
        else:
            st.setdefault("ls_archive", []).append(old)
            del st["ls"]
    if not isinstance(st.get("ls"), dict):
        if not allow_new:
            return
        eq = _equity(ctx, api, None)
        if not eq or eq <= 0:
            _err(ctx, api, "init_equity_unreadable", "")
            return
        st["ls"] = _new_state(ctx, now, eq)
        c0 = _cfg(ctx)
        ctx.emit({"type": "ls_activate", "ver": SPEC_VERSION, "start_equity": round(eq, 4), "mode": ctx.mode,
                  "size_pct": c0["size_pct"], "max_open": c0["max_open"]})
        _push(ctx, api, f"🆕 新上市做空({SPEC_VERSION})啟用 [{ctx.mode}]:每筆 {c0['size_pct']:g}% 權益、"
                        f"最多 {c0['max_open']} 筆、停損 25%(每小時開盤)、交易所保險 50%、持有 7 天")
    ls = st["ls"]
    cfg = _cfg(ctx)
    entries_on = bool(allow_new and cfg["max_open"] > 0 and cfg["size_pct"] > 0)
    steps = [_retry_cleanup, _finalize_pending, _resolve_entering_all, _manage_positions]
    if entries_on:
        steps += [_scan, _entries]
    steps.append(_housekeeping)
    for step_fn in steps:
        try:
            step_fn(ctx, api, ls, cfg, now)
        except Exception as e:
            _err(ctx, api, step_fn.__name__, f"{type(e).__name__}: {e}")
    ctx.ls_diag = summary(ls, now, entries_on)


def _scan(ctx, api, ls, cfg, now):
    if now - int(ls.get("last_scan_ms") or 0) < SCAN_EVERY_MS:
        return
    info = _exchange_info(api, now)
    ls["last_scan_ms"] = now
    for meta in info.get("symbols", []) or []:
        sym = meta.get("symbol")
        if not sym or sym in ls["events"]:
            continue
        try:
            ob = int(meta.get("onboardDate") or 0)
        except (TypeError, ValueError):
            continue
        if ob <= 0 or ob < now - LISTING_LOOKBACK_MS:
            continue
        if not is_crypto_perp(meta):
            continue
        ctx.filt[sym] = parse_filters(meta)
        ls["events"][sym] = {"onboard_ms": ob, "status": "watch", "first_seen_ms": now}
        ctx.emit({"type": "ls_listing_seen", "symbol": sym, "onboard_ms": ob})


def _entries(ctx, api, ls, cfg, now):
    for sym, ev in sorted(ls["events"].items()):
        if ev.get("status") != "watch":
            continue
        try:
            _try_entry(ctx, api, ls, cfg, now, sym, ev)
        except Exception as e:
            ev["last_err"] = f"{type(e).__name__}: {str(e)[:120]}"
            _err(ctx, api, "entry_presend", f"{type(e).__name__}: {e}", sym)


def _skip(ctx, ls, sym, ev, reason, **extra):
    ev.update(status="skipped", reason=reason)
    _count(ls, "skip:" + reason.split(":")[0])
    ctx.emit({"type": "ls_skip", "symbol": sym, "reason": reason, **extra})


def _try_entry(ctx, api, ls, cfg, now, sym, ev):
    onboard = int(ev["onboard_ms"])
    if "t0_ms" not in ev:
        if now < onboard + T0_LOOKUP_AFTER_MS or now - int(ev.get("t0_try_ms") or 0) < T0_LOOKUP_EVERY_MS:
            return
        ev["t0_try_ms"] = now
        bars = _klines(api, sym, floor_hour(onboard) - T0_LOOKBACK_MS, 60)
        t0 = first_bar_with_volume(bars)
        if t0 is None:
            if now > onboard + NO_VOLUME_GIVEUP_MS:
                _skip(ctx, ls, sym, ev, "no_volume")
            return
        ev["t0_ms"] = int(t0)
        ev["due_ms"] = int(t0) + ENTRY_AFTER_MS
    due = int(ev["due_ms"])
    if now < due:
        return
    if ctx.mode == "real" and ctx.bx is not None and int(ev.get("attempts") or 0) > 0:
        la = ev.get("last_attempt") or {}
        ps_la = la.get("ps", "SHORT" if getattr(ctx, "hedge", True) else None)
        amt0, ep0 = ctx.bx.position(sym, ps_la)
        if abs(amt0) > 0:
            ref0 = float(la.get("ref") or ep0 or 0.0)
            ev["entering"] = {"ts": int(la.get("ts") or now), "qty": abs(float(amt0)), "ref": ref0,
                              "backstop": float(la.get("backstop") or ref0 * (1.0 + BACKSTOP_PCT)), "ps": ps_la,
                              "eq": float(la.get("eq") or 0.0), "attempt": int(ev.get("attempts") or 0), "sent": True,
                              "err": "earlier attempt filled late"}
            ev["status"] = "entering"
            _adopt(ctx, api, ls, cfg, sym, ev, amt0, ep0, now)
            return
    if now > due + ENTRY_GRACE_MS:
        pre = due + ENTRY_GRACE_MS < int(ls.get("activated_ms") or 0)
        ev.update(status="missed", reason="before_activation" if pre else "late")
        _count(ls, "missed:" + ev["reason"])
        ctx.emit({"type": "ls_missed", "symbol": sym, "due_ms": due, "late_s": round((now - due) / 1000),
                  "reason": ev["reason"], "last_err": ev.get("last_err")})
        if not pre:
            _push(ctx, api, f"⏭️ 新上市做空 {sym}:bot 晚了 {round((now - due) / 60000)} 分鐘,依規格放棄這個事件"
                            + (f"(最後的錯誤:{ev['last_err'][:60]})" if ev.get("last_err") else ""))
        return
    if sym in cfg["exclude"]:
        return _skip(ctx, ls, sym, ev, "excluded")
    bars = _klines(api, sym, int(ev["t0_ms"]), 40)
    qv = firstday_qv(bars, int(ev["t0_ms"]))
    if qv is None:
        return _skip(ctx, ls, sym, ev, "firstday_bars_incomplete")
    ev["firstday_qv"] = round(qv, 2)
    if qv < FIRSTDAY_MIN_QV:
        return _skip(ctx, ls, sym, ev, "low_volume", firstday_qv=round(qv, 2))
    cur = next((b for b in bars if b["t"] == due), None)
    if cur is None:
        return
    prev = next((b for b in bars if b["t"] == due - HOUR_MS), None)
    fih = _funding_interval_checked(ctx, api, sym, now)
    if fih is not None and fih <= 1:
        return _skip(ctx, ls, sym, ev, "fund1h_at_entry")
    if getattr(ctx, "entries_paused", False):
        return _skip(ctx, ls, sym, ev, "paused")
    if getattr(ctx, "ks_tripped", False):
        return _skip(ctx, ls, sym, ev, "kill_switch")
    if cfg["kill_pause"] and ls.get("kill_tripped"):
        return _skip(ctx, ls, sym, ev, "k1_pause")
    n_active = len(ls["pos"]) + sum(1 for e in ls["events"].values() if e.get("status") == "entering")
    if n_active >= cfg["max_open"]:
        return _skip(ctx, ls, sym, ev, "max_open", open=n_active)
    step, min_qty, tick_sz, min_notional = _filters(ctx, api, sym, now)
    if not step or not tick_sz:
        return _skip(ctx, ls, sym, ev, "filters_missing")
    late = now - due > LATE_FILL_MS
    ref = float(cur["c"] if late else cur["o"])
    eq = _equity(ctx, api, ls)
    if not eq or eq <= 0:
        raise RuntimeError("equity_unreadable")
    qty, notional, why = size_qty(eq, cfg["size_pct"], getattr(ctx, "risk_scale", 1.0), ref, step, min_qty,
                                  min_notional)
    if qty <= 0:
        return _skip(ctx, ls, sym, ev, why, equity=eq)
    backstop = ref * (1.0 + BACKSTOP_PCT)
    if ctx.mode == "real":
        return _open_real(ctx, api, ls, cfg, sym, ev, qty, notional, ref, backstop, eq, step, tick_sz, now)
    slip = PAPER_SLIP_FIX + PAPER_SLIP_RANGE * bar_range(prev)
    fill = ref * (1.0 - slip)
    pos = {"qty": qty, "entry": fill, "notional": qty * fill, "fees": qty * fill * PAPER_FEE,
           "fund": 0.0, "last_fund_ms": due, "fund_times": [], "ps": None}
    _register_open(ctx, api, ls, cfg, sym, ev, pos, now, ref=ref, backstop=backstop, eq=eq, entry_ms=now)


def _register_open(ctx, api, ls, cfg, sym, ev, pos, now, ref, backstop, eq, entry_ms, adopted=None):
    due = int(ev["due_ms"])
    pos.update({"sid": SID_PREFIX + sym, "t0_ms": int(ev["t0_ms"]), "due_ms": due, "entry_ms": int(entry_ms),
                "ref": float(ref), "backstop": float(backstop), "last_check_hour": due, "equity_at_entry": float(eq),
                "closing": None})
    ls["pos"][sym] = pos
    ev.pop("entering", None)
    ev.update(status="open")
    _count(ls, "open")
    ctx.emit({"type": "ls_open", "symbol": sym, "qty": pos["qty"], "entry": pos["entry"], "ref": ref,
              "notional": round(pos["notional"], 4), "backstop": backstop, "firstday_qv": ev.get("firstday_qv"),
              "equity": round(float(eq), 4), "due_ms": due, "late_s": round((now - due) / 1000), "adopted": adopted})
    notional_txt = "—" if cfg["mask"] else f"{pos['notional']:.2f} USDT"
    _push(ctx, api, f"📉 [新上市做空] {sym} 做空 {pos['qty']:g} @ {pos['entry']:.6g}|名目 {notional_txt}"
                    f"({cfg['size_pct']:g}% 權益)|停損:整點開盤 ≥ {pos['entry'] * (1 + STOP_PCT):.6g}"
                    f"|交易所保險 {backstop:.6g}|7 天後出場"
                    + (f"|⚠️ 送單結果不明({adopted}),交易所上確有這筆空單,已接管並檢查保險停損" if adopted else ""))
    api.save_state(ctx)


def _prepare_symbol(ctx, api, sym, lev):
    bx = ctx.bx
    rows = bx._req("GET", "/fapi/v2/positionRisk", {"symbol": sym})
    rows = rows if isinstance(rows, list) else [rows]
    mts = {str(r.get("marginType") or "").lower() for r in rows if isinstance(r, dict)}
    if "isolated" in mts:
        try:
            bx._req("POST", "/fapi/v1/marginType", {"symbol": sym, "marginType": "CROSSED"})
        except Exception as e:
            if "-4046" not in str(e):
                return False, "margin_type"
    levs = []
    for r in rows:
        try:
            levs.append(int(float(r.get("leverage", 0) or 0)))
        except (TypeError, ValueError, AttributeError):
            pass
    if not levs or max(levs) != int(lev):
        try:
            bx.set_leverage(sym, int(lev))
        except Exception as e:
            ctx.emit({"type": "ls_leverage_warn", "symbol": sym, "err": str(e)[:120]})
    return True, "ok"


def _read_position(api, bx, sym, ps):
    amt, ep = 0.0, 0.0
    for k in range(POS_READ_TRIES):
        amt, ep = bx.position(sym, ps)
        if abs(amt) > 0:
            break
        if k + 1 < POS_READ_TRIES:
            api.sleep(POS_READ_SLEEP_S)
    return amt, ep


def _open_real(ctx, api, ls, cfg, sym, ev, qty, notional, ref, backstop, eq, step, tick_sz, now):
    bx, guards = ctx.bx, ctx.guards
    if bx is None:
        return _skip(ctx, ls, sym, ev, "no_exchange_client")
    ps = "SHORT" if getattr(ctx, "hedge", True) else None
    amt0, ep0 = bx.position(sym, ps)
    if abs(amt0) > 0:
        if int(ev.get("attempts") or 0) > 0:
            ev["entering"] = {"ts": int(now), "qty": abs(float(amt0)), "ref": float(ref), "backstop": float(backstop),
                              "ps": ps, "eq": float(eq), "attempt": int(ev.get("attempts") or 0), "sent": True,
                              "err": "earlier attempt filled late"}
            ev["status"] = "entering"
            return _adopt(ctx, api, ls, cfg, sym, ev, amt0, ep0, now)
        _skip(ctx, ls, sym, ev, "position_exists", exchange_qty=amt0)
        _push(ctx, api, f"⚠️ 新上市做空 {sym}:交易所已有 {ps or ''} 部位 {amt0}(不是本模組開的),不進場;請人工確認")
        return None
    opn = {k: v for k, v in ctx.st.get("pos", {}).items() if isinstance(v, dict)}
    opn.update(position_view(ctx.st))
    allow, why = api.pre_trade_check(eq, opn, sym, notional, guards, getattr(ctx, "day_pnl", None))
    if not allow:
        return _skip(ctx, ls, sym, ev, "pretrade:" + str(why))
    ok, why = _prepare_symbol(ctx, api, sym, cfg["leverage"])
    if not ok:
        return _skip(ctx, ls, sym, ev, why)
    attempt = int(ev.get("attempts") or 0) + 1
    ev["attempts"] = attempt
    ev["entering"] = {"ts": int(now), "qty": float(qty), "ref": float(ref), "backstop": float(backstop), "ps": ps,
                      "eq": float(eq), "attempt": attempt, "sent": False}
    ev["status"] = "entering"
    api.save_state(ctx)
    m = ev["entering"]
    try:
        t0 = api.srv_now_ms(bx)
        res = api.open_with_bracket(bx, sym, -1, qty, backstop, None, step, tick_sz, ps, ctx.webhook, ctx.emit,
                                    SID_PREFIX + sym, guards=guards, bar_t=int(ev["due_ms"]) + attempt - 1)
        srv = int((res or {}).get("entry_srv_ms") or 0) if isinstance(res, dict) else 0
        m.update(sent=True, srv_ms=min(t0, srv) if srv > 0 else t0)
    except Exception as e:
        m["err"] = f"{type(e).__name__}: {str(e)[:160]}"
        ctx.emit({"type": "ls_entry_ambiguous", "symbol": sym, "err": m["err"]})
        return _resolve_entering(ctx, api, ls, cfg, sym, ev, now)
    try:
        amt, ep = _read_position(api, bx, sym, ps)
    except Exception as e:
        ctx.emit({"type": "ls_entry_unverified", "symbol": sym, "err": str(e)[:160]})
        return None
    if abs(amt) <= 0:
        return None
    return _adopt(ctx, api, ls, cfg, sym, ev, amt, ep, now)


def _adopt(ctx, api, ls, cfg, sym, ev, amt, ep, now):
    m = ev.get("entering") or {}
    q = abs(float(amt))
    e = float(ep or m.get("ref") or 0.0)
    pos = {"qty": q, "entry": e, "notional": q * e, "ps": m.get("ps"),
           "entry_srv_ms": int(m.get("srv_ms") or m.get("ts") or now), "needs_backstop": True,
           "needs_backstop_since": int(now)}
    adopted = (str(m.get("err") or "送單後沒讀到部位")[:60]) if (m.get("err") or not m.get("sent")) else None
    _register_open(ctx, api, ls, cfg, sym, ev, pos, now, ref=m.get("ref") or e, backstop=m.get("backstop") or e * 1.5,
                   eq=m.get("eq") or 0.0, entry_ms=int(m.get("ts") or now), adopted=adopted)
    try:
        _ensure_backstop(ctx, api, ls, sym, ls["pos"][sym], now, cfg)
    except Exception as ex:
        _err(ctx, api, "ensure_backstop", f"{type(ex).__name__}: {ex}", sym)
    return ls["pos"][sym]


def _backstop_breached(ctx, api, sym, p):
    try:
        mk = (api.mark_prices(ctx) or {}).get(sym)
    except Exception:
        mk = None
    return bool(mk and mk >= float(p["backstop"])), mk


def _ensure_backstop(ctx, api, ls, sym, p, now, cfg):
    bx = ctx.bx
    ps = p.get("ps")
    algos = bx.open_algos(sym, strict=True)
    own = _own_stops(api, algos, ps)
    covered = sum(_algo_qty(a) for a in own)
    qty = float(p["qty"])
    if own and (ps is None or abs(covered - qty) <= qty * 0.001):
        for k in ("needs_backstop", "needs_backstop_since", "needs_backstop_pushed"):
            p.pop(k, None)
        return True
    breached, mk = _backstop_breached(ctx, api, sym, p)
    if breached:
        p["closing"] = "backstop"
        ctx.emit({"type": "ls_backstop_breached", "symbol": sym, "mark": mk, "trigger": p["backstop"]})
        return False
    step, _mq, tick_sz, _mn = _filters(ctx, api, sym, now)
    q = api.fmt(api.rs(float(p["qty"]), step or 0.001, api.ROUND_DOWN))
    px = api.fmt(api.rs(float(p["backstop"]), tick_sz or 1e-8, api.ROUND_HALF_UP))
    n = int(p.get("backstop_fix_n") or 0) + 1
    p["backstop_fix_n"] = n
    cid = api.make_client_id(p["sid"], int(p["due_ms"]), "sl", salt=f"fix{n}") if cfg["idem"] else None
    try:
        api.retry(lambda: bx.place_stop(sym, "BUY", px, ps, q if ps else None, client_id=cid), "ls_backstop", ctx.emit,
                  api.STOP_DEADLINE_S)
    except Exception as e:
        if "-2021" in str(e):
            p["closing"] = "backstop"
            ctx.emit({"type": "ls_backstop_breached", "symbol": sym, "err": str(e)[:120], "trigger": p["backstop"]})
            return False
        raise
    stale = []
    for a in own:
        try:
            bx.cancel_algo(a["algoId"])
        except Exception as e:
            if not api.is_benign_cancel_err(e):
                stale.append(a["algoId"])
                err = e
    if stale:
        _queue_cleanup(ctx, ls, sym, ps, err, ids=stale)
    for k in ("needs_backstop", "needs_backstop_since", "needs_backstop_pushed"):
        p.pop(k, None)
    ctx.emit({"type": "ls_backstop_fixed", "symbol": sym, "qty": p["qty"], "trigger": p["backstop"],
              "replaced": [a.get("algoId") for a in own], "covered_before": covered})
    _push(ctx, api, f"🛡️ 新上市做空 {sym}:保險停損補掛(數量 {p['qty']:g} @ {p['backstop']:.6g},原本蓋住 {covered:g})")
    return True


def _resolve_entering_all(ctx, api, ls, cfg, now):
    for sym, ev in sorted(ls["events"].items()):
        if ev.get("status") != "entering":
            continue
        try:
            _resolve_entering(ctx, api, ls, cfg, sym, ev, now)
        except Exception as e:
            _err(ctx, api, "resolve_entering", f"{type(e).__name__}: {e}", sym)


def _resolve_entering(ctx, api, ls, cfg, sym, ev, now):
    m = ev.get("entering") or {}
    if ctx.mode != "real" or ctx.bx is None:
        ev.pop("entering", None)
        ev["status"] = "watch"
        return None
    amt, ep = ctx.bx.position(sym, m.get("ps"))
    if abs(amt) > 0:
        return _adopt(ctx, api, ls, cfg, sym, ev, amt, ep, now)
    if now - int(m.get("ts") or now) < ENTER_SETTLE_MS:
        return None
    _cancel_own_stops(ctx, api, ls, sym, m.get("ps"))
    ev["last_attempt"] = {k: m.get(k) for k in ("ts", "ref", "backstop", "eq", "ps")}
    ev.pop("entering", None)
    due = int(ev["due_ms"])
    if now <= due + ENTRY_GRACE_MS and int(ev.get("attempts") or 1) < MAX_ENTRY_ATTEMPTS:
        ev["status"] = "watch"
        ctx.emit({"type": "ls_entry_retry", "symbol": sym, "err": m.get("err")})
    else:
        ev.update(status="error", reason="entry_failed")
        _count(ls, "error:entry_failed")
        ctx.emit({"type": "ls_entry_failed", "symbol": sym, "err": m.get("err")})
        _push(ctx, api, f"⚠️ 新上市做空 {sym}:進場沒有成交(交易所確認沒有部位),放棄這個事件"
                        + (f"({str(m.get('err'))[:60]})" if m.get("err") else ""))
    return None


def _flat_confirmed(p, now):
    fs = p.get("flat_seen_ms")
    if not fs:
        p["flat_seen_ms"] = int(now)
        return False
    return now - int(fs) >= FLAT_CONFIRM_MS


def _classify_flat(ctx, api, sym, p, mk, now):
    status = _symbol_status(api, sym, now)
    if status not in (None, "TRADING"):
        return "delisted"
    try:
        own = _own_stops(api, ctx.bx.open_algos(sym, strict=True), p.get("ps"))
        return "external_close" if own else "backstop"
    except Exception:
        return "backstop" if (mk and mk >= p["backstop"] * 0.95) else "external_close"


def _manage_positions(ctx, api, ls, cfg, now):
    flatten = bool(getattr(ctx, "ks_tripped", False) and (ctx.guards or {}).get("kill_switch_flatten"))
    marks = None
    for sym in sorted(list(ls["pos"])):
        p = ls["pos"][sym]
        try:
            if flatten and not p.get("closing"):
                p["closing"] = "kill_switch"
            if ctx.mode == "real":
                if p.get("needs_backstop") and not p.get("closing"):
                    try:
                        _ensure_backstop(ctx, api, ls, sym, p, now, cfg)
                    except Exception as e:
                        _err(ctx, api, "ensure_backstop", f"{type(e).__name__}: {e}", sym)
                        since = int(p.get("needs_backstop_since") or now)
                        if now - since >= NEEDS_BACKSTOP_PUSH_MS and not p.get("needs_backstop_pushed"):
                            p["needs_backstop_pushed"] = True
                            _push(ctx, api, f"⚠️ 新上市做空 {sym}:交易所保險停損補不上已 {round((now - since) / 60000)} 分鐘"
                                            f"({str(e)[:60]});目前只靠 bot 的整點停損,bot 停擺時沒有保護")
                if not p.get("closing"):
                    if marks is None:
                        try:
                            marks = api.mark_prices(ctx) or {}
                        except Exception:
                            marks = {}
                    mk = marks.get(sym)
                    if (mk and mk >= p["backstop"] * BACKSTOP_NEAR) or floor_hour(now) > int(p["last_check_hour"]) \
                            or p.get("flat_seen_ms"):
                        amt, ep = ctx.bx.position(sym, p.get("ps"))
                        if abs(amt) <= 0:
                            if _flat_confirmed(p, now):
                                why = _classify_flat(ctx, api, sym, p, mk, now)
                                _settle(ctx, api, ls, cfg, sym, p, why, now, exit_px=mk, already_flat=True)
                            continue
                        p.pop("flat_seen_ms", None)
                        if abs(abs(float(amt)) - float(p["qty"])) > float(p["qty"]) * 0.001:
                            ctx.emit({"type": "ls_qty_mismatch", "symbol": sym, "state_qty": p["qty"],
                                      "exchange_qty": abs(float(amt))})
                            p["qty"] = abs(float(amt))
                            p["notional"] = p["qty"] * float(p["entry"])
                            p["needs_backstop"] = True
                            p.setdefault("needs_backstop_since", int(now))
            _hourly_check(ctx, api, ls, cfg, sym, p, now)
        except Exception as e:
            if isinstance(e, api.StaleOrderError):
                ctx.emit({"type": "ls_close_deferred", "symbol": sym, "err": str(e)[:160]})
            else:
                _err(ctx, api, "manage", f"{type(e).__name__}: {e}", sym)
            if p.get("closing") and now - int(p.get("close_fail_push_ms") or 0) >= CLOSE_FAIL_PUSH_EVERY_MS:
                p["close_fail_push_ms"] = int(now)
                _push(ctx, api, f"⚠️ 新上市做空 {sym} 平倉({p['closing']})失敗:{str(e)[:80]};"
                                f"bot 每輪重試,交易所保險停損仍掛著")


def _hourly_check(ctx, api, ls, cfg, sym, p, now):
    if p.get("closing"):
        return _close(ctx, api, ls, cfg, sym, p, p["closing"], now, p.get("last_open"))
    hour = floor_hour(now)
    last = int(p["last_check_hour"])
    if hour <= last:
        return
    try:
        bars = _klines(api, sym, last, min(1000, int((hour - last) // HOUR_MS) + 2))
    except Exception:
        if _symbol_status(api, sym, now) in (None, "TRADING"):
            raise
        return _delisted(ctx, api, ls, cfg, sym, p, now, [], _symbol_status(api, sym, now))
    if bars:
        p["last_bar_t"] = max(int(p.get("last_bar_t") or 0), int(bars[-1]["t"]))
    if ctx.mode != "real":
        for b in bars:
            if last <= b["t"] < hour and b["h"] >= p["backstop"]:
                _paper_funding(api, sym, p, b["t"])
                p["closing"] = "backstop"
                return _close(ctx, api, ls, cfg, sym, p, "backstop", b["t"] + HOUR_MS // 2,
                              max(b["o"], p["backstop"]), bar=b)
        _paper_funding(api, sym, p, hour)
    cur = next((b for b in bars if b["t"] == hour), None)
    if cur is None:
        status = _symbol_status(api, sym, now)
        last_known = max(int(p.get("last_bar_t") or 0), int(p["due_ms"]))
        if status not in (None, "TRADING") or hour - last_known >= DELIST_STALE_MS:
            return _delisted(ctx, api, ls, cfg, sym, p, now, bars, status)
        return
    fih = _funding_interval_checked(ctx, api, sym, now, p if ctx.mode != "real" else None)
    reason = exit_reason(hour, int(p["due_ms"]), cur["o"], float(p["entry"]), fih)
    p["last_open"] = cur["o"]
    if reason:
        p["closing"] = reason
        prev = next((b for b in bars if b["t"] == hour - HOUR_MS), None)
        return _close(ctx, api, ls, cfg, sym, p, reason, now, cur["o"], bar=prev)
    p["last_check_hour"] = hour


def _delisted(ctx, api, ls, cfg, sym, p, now, bars, status):
    if ctx.mode != "real":
        px = bars[-1]["c"] if bars else float(p.get("last_open") or p["entry"])
        p["closing"] = "delisted"
        return _close(ctx, api, ls, cfg, sym, p, "delisted", now, px, bar=bars[-1] if bars else None)
    if not p.get("delist_warned"):
        p["delist_warned"] = True
        ctx.emit({"type": "ls_delist_warn", "symbol": sym, "status": status, "last_bar": p.get("last_bar_t")})
        _push(ctx, api, f"⚠️ 新上市做空 {sym}:K 線已停 / 狀態 {status};交易所會在下市結算時平倉,部位歸零後模組會記帳")
    return None


def _paper_funding(api, sym, p, until_ms):
    start = int(p.get("last_fund_ms") or p["due_ms"])
    if until_ms <= start:
        return
    rows = _funding_rows(api, sym, start + 1, until_ms)
    for r in rows:
        mark = r["mark"] or p["entry"]
        p["fund"] = float(p.get("fund") or 0.0) + r["rate"] * p["qty"] * mark
    times = list(p.get("fund_times") or []) + [r["t"] for r in rows]
    p["fund_times"] = times[-6:]
    p["last_fund_ms"] = int(until_ms)


def _close(ctx, api, ls, cfg, sym, p, reason, now, px, bar=None):
    if ctx.mode != "real":
        slip = PAPER_SLIP_FIX + PAPER_SLIP_RANGE * bar_range(bar)
        base = float(px) if px else float(p.get("last_open") or p["entry"])
        return _settle(ctx, api, ls, cfg, sym, p, reason, now, exit_px=base * (1.0 + slip))
    bx, guards = ctx.bx, ctx.guards
    ps = p.get("ps")
    amt, _ = bx.position(sym, ps)
    if abs(amt) <= 0:
        if p.get("close_sent"):
            return _settle(ctx, api, ls, cfg, sym, p, reason, now, exit_px=px, already_flat=True)
        if not _flat_confirmed(p, now):
            return None
        why = reason if p.get("close_attempted") else _classify_flat(ctx, api, sym, p, px, now)
        return _settle(ctx, api, ls, cfg, sym, p, why, now, exit_px=px, already_flat=True)
    p.pop("flat_seen_ms", None)
    step = _filters(ctx, api, sym, now)[0] or 0.001
    q = api.fmt(api.rs(abs(amt), step, api.ROUND_DOWN))
    cid = api.make_client_id(p["sid"], floor_hour(now), "cl", salt=reason) if cfg["idem"] else None
    p["close_attempted"] = True
    if cid:
        api.retry_idem(lambda: bx.close_market(sym, "BUY", q, ps, client_id=cid), "ls_close", ctx.emit,
                       api.CLOSE_DEADLINE_S, (lambda: api.probe_order(bx, sym, cid)))
    else:
        api.retry(lambda: bx.close_market(sym, "BUY", q, ps), "ls_close", ctx.emit, api.CLOSE_DEADLINE_S)
    p["close_sent"] = True
    amt2, _ = bx.position(sym, ps)
    if abs(amt2) > 0:
        raise RuntimeError(f"close sent but {ps} position still {amt2}")
    return _settle(ctx, api, ls, cfg, sym, p, reason, now, exit_px=px)


def _queue_cleanup(ctx, ls, sym, ps, err, ids=None):
    ls.setdefault("algo_cleanup", []).append({"symbol": sym, "ps": ps, "ids": list(ids) if ids else None, "tries": 0})
    ctx.emit({"type": "ls_cancel_algo_err", "symbol": sym, "err": str(err)[:120], "queued": True, "ids": ids})


def _cancel_own_stops(ctx, api, ls, sym, ps):
    try:
        own = _own_stops(api, ctx.bx.open_algos(sym, strict=True), ps)
    except Exception as e:
        _queue_cleanup(ctx, ls, sym, ps, e, ids=None)
        return
    left, err = [], None
    for a in own:
        try:
            ctx.bx.cancel_algo(a["algoId"])
        except Exception as e:
            if not api.is_benign_cancel_err(e):
                left.append(a["algoId"])
                err = e
    if left:
        _queue_cleanup(ctx, ls, sym, ps, err, ids=left)


def _retry_cleanup(ctx, api, ls, cfg, now):
    if ctx.mode != "real" or not ls.get("algo_cleanup"):
        return
    keep = []
    for item in ls["algo_cleanup"]:
        sym, ps, ids = item["symbol"], item.get("ps"), item.get("ids")
        busy = sym in ls["pos"] or (ls["events"].get(sym) or {}).get("status") == "entering"
        if not ids and busy:
            if sym in ls["pos"]:
                ls["pos"][sym]["needs_backstop"] = True
                ls["pos"][sym].setdefault("needs_backstop_since", int(now))
            ctx.emit({"type": "ls_cleanup_handover", "symbol": sym})
            continue
        try:
            if not ids:
                ids = [a["algoId"] for a in _own_stops(api, ctx.bx.open_algos(sym, strict=True), ps)]
            left = []
            for aid in ids:
                try:
                    ctx.bx.cancel_algo(aid)
                except Exception as e:
                    if not api.is_benign_cancel_err(e):
                        left.append(aid)
            if left:
                item["ids"] = left
                raise RuntimeError(f"cancel failed for {left}")
            ctx.emit({"type": "ls_cleanup_ok", "symbol": sym})
        except Exception as e:
            item["tries"] = int(item.get("tries") or 0) + 1
            if item["tries"] >= CLEANUP_MAX_TRIES:
                ctx.emit({"type": "ls_cleanup_giveup", "symbol": sym, "err": str(e)[:120]})
                _push(ctx, api, f"⚠️ 新上市做空 {sym}:殘留的保險停損撤不掉(試了 {item['tries']} 次),請到幣安手動撤單")
                continue
            keep.append(item)
    ls["algo_cleanup"] = keep


def _settle(ctx, api, ls, cfg, sym, p, reason, now, exit_px=None, already_flat=False):
    if ctx.mode == "real":
        _cancel_own_stops(ctx, api, ls, sym, p.get("ps"))
        now = max(int(now), int(api.now_ms(ctx)))
    qty, entry = float(p["qty"]), float(p["entry"])
    xp = float(exit_px) if exit_px else float(p.get("last_open") or entry)
    notional = float(p.get("notional") or 0.0)
    if ctx.mode != "real":
        fees = float(p.get("fees") or 0.0) + qty * xp * PAPER_FEE
        fund = float(p.get("fund") or 0.0)
        pnl = (entry - xp) * qty + fund - fees
        final = True
    else:
        fees = qty * (entry + xp) * REAL_FEE_EST
        fund = 0.0
        pnl = (entry - xp) * qty - fees
        final = False
    rec = {"symbol": sym, "t0_ms": p.get("t0_ms"), "due_ms": p.get("due_ms"), "entry_ms": p.get("entry_ms"),
           "exit_ms": int(now), "entry": entry, "exit": xp, "qty": qty, "notional": notional,
           "reason": reason, "pnl_usdt": pnl, "fund_usdt": fund, "fee_usdt": fees,
           "ret": pnl / notional if notional else None, "final": final, "final_src": "paper" if final else None,
           "equity_at_entry": p.get("equity_at_entry"), "entry_srv_ms": p.get("entry_srv_ms")}
    if not final:
        ok, dk = api.bot_day_add(ctx, pnl)
        rec["bot_day_est"], rec["bot_day_key"] = (pnl if ok else None), dk
        api.stats_event(ctx, "pending")
    ls["closed"].append(rec)
    del ls["pos"][sym]
    ev = ls["events"].get(sym)
    if ev is not None:
        ev.update(status="closed", reason=reason)
    _count(ls, "close:" + reason)
    if final:
        _book(ctx, api, ls, cfg, rec)
    held_h = (int(now) - int(p.get("due_ms") or now)) / HOUR_MS
    ctx.emit({"type": "ls_close", "symbol": sym, "reason": reason, "entry": entry, "exit": xp, "qty": qty,
              "pnl_usdt": round(pnl, 6), "fund_usdt": round(fund, 6), "final": final, "held_h": round(held_h, 1),
              "already_flat": bool(already_flat)})
    icon = "📗" if pnl >= 0 else "📕"
    pct = (pnl / notional * 100.0) if notional else 0.0
    _push(ctx, api, f"{icon} [新上市做空] {sym} 平倉:{REASON_WORDS.get(reason, reason)}|{entry:.6g} → {xp:.6g}"
                    f"|{'' if final else '估計'}損益 {_usdt(pnl, cfg['mask'])}({pct:+.1f}% 名目)|持有 {held_h:.0f} 小時")
    api.save_state(ctx)


def _finalize_pending(ctx, api, ls, cfg, now):
    if ctx.mode != "real":
        return
    for rec in ls["closed"]:
        if rec.get("final") and not rec.get("late_check"):
            continue
        age = now - int(rec["exit_ms"])
        if age < FINALIZE_DELAY_MS:
            continue
        interval = FINALIZE_RETRY_MS if int(rec.get("api_errs") or 0) < 3 else INCOME_ERR_RETRY_MS
        if now - int(rec.get("income_try_ms") or 0) >= interval:
            rec["income_try_ms"] = int(now)
            start = int(rec.get("entry_srv_ms") or rec.get("entry_ms") or rec["exit_ms"]) - INCOME_PAD_MS
            try:
                inc = parse_income(_income_rows(ctx, rec["symbol"], start, int(rec["exit_ms"]) + INCOME_PAD_END_MS))
            except Exception as e:
                inc = None
                rec["api_errs"] = int(rec.get("api_errs") or 0) + 1
                _err(ctx, api, "income", f"{type(e).__name__}: {e}", rec["symbol"])
            if inc is not None and inc["arrived"]:
                notional = float(rec.get("notional") or 0.0)
                upd = dict(pnl_usdt=inc["total"], fund_usdt=inc["funding"], fee_usdt=-inc["commission"],
                           other_fee=inc["other_fee"], ret=inc["total"] / notional if notional else None)
                if rec.get("final"):
                    delta = inc["total"] - float(rec["pnl_usdt"])
                    rec.update(final_src="income_late", late_check=False, **upd)
                    _book_delta(ctx, api, ls, cfg, rec, delta)
                else:
                    rec.update(final=True, final_src="income", **upd)
                    _book(ctx, api, ls, cfg, rec)
                ctx.emit({"type": "ls_finalize", "symbol": rec["symbol"], "src": rec["final_src"],
                          "pnl_usdt": round(rec["pnl_usdt"], 6), "fund_usdt": round(rec["fund_usdt"], 6),
                          "fee_usdt": round(rec["fee_usdt"], 6), "other_fee": rec.get("other_fee")})
                continue
        if not rec.get("final") and age >= FINALIZE_ESTIMATE_AFTER_MS:
            rec.update(final=True, final_src="estimate", late_check=True)
            _book(ctx, api, ls, cfg, rec)
            ctx.emit({"type": "ls_finalize", "symbol": rec["symbol"], "src": "estimate", "api_errs": rec.get("api_errs")})
            _push(ctx, api, f"⚠️ 新上市做空 {rec['symbol']}:平倉 24 小時後仍拿不到交易所入帳紀錄"
                            f"({'查詢一直失敗' if rec.get('api_errs') else '沒有紀錄'}),先用估計值記帳(7 天內入帳會自動補差額)")
        elif rec.get("late_check") and age >= LATE_UPGRADE_MS:
            rec["late_check"] = False


def _k1_term(pnl, eqe):
    if not eqe or eqe <= 0:
        return 0.0
    return math.log1p(max(float(pnl) / float(eqe), -0.999))


def _book(ctx, api, ls, cfg, rec):
    pnl = float(rec["pnl_usdt"])
    fund = float(rec.get("fund_usdt") or 0.0)
    ls["cum_pnl"] = float(ls.get("cum_pnl") or 0.0) + pnl
    ls["n_closed"] = int(ls.get("n_closed") or 0) + 1
    eqe = float(rec.get("equity_at_entry") or ls.get("start_equity") or 0.0)
    ls["cum_ret"] = float(ls.get("cum_ret") or 0.0) + (pnl / eqe if eqe > 0 else 0.0)
    rec["k1_term"] = _k1_term(pnl, eqe)
    ls["cum_log"] = float(ls.get("cum_log") or 0.0) + rec["k1_term"]
    if ctx.mode != "real":
        ls["paper_equity"] = float(ls.get("paper_equity") or 0.0) + pnl
    if rec.get("final_src") == "estimate":
        api.stats_event(ctx, "unknown")
    else:
        api.stats_event(ctx, "final_from_pending" if ctx.mode == "real" else "final", pnl, fund)
    if rec.get("bot_day_est") is not None:
        api.bot_day_add(ctx, pnl - float(rec["bot_day_est"]), day_key=rec.get("bot_day_key"))
    elif ctx.mode != "real":
        api.bot_day_add(ctx, pnl)
    _check_k1(ctx, api, ls, cfg)
    n = ls["n_closed"]
    if n in CHECKPOINTS and n not in ls["checkpoints_done"]:
        ls["checkpoints_done"].append(n)
        s = checkpoint_stats(ls["closed"])
        ctx.emit({"type": "ls_checkpoint", "n": n, **{k: v for k, v in s.items() if k != "reasons"},
                  "reasons": s.get("reasons")})
        _push(ctx, api, f"📊 新上市做空 第 {n} 個事件檢查點:每事件平均 {s['mean'] * 100:+.2f}%"
                        f"(歷史 {HIST['mean_all'] * 100:+.1f}%;2025~26 {HIST['mean_recent'] * 100:+.1f}%)、"
                        f"中位數 {s['median'] * 100:+.2f}%、t {s['t']:.2f}、勝率 {s['win'] * 100:.0f}%;"
                        f"被停損 {s['stop_share'] * 100:.0f}%(歷史 {HIST['stop_all'] * 100:.0f}% / {HIST['stop_recent'] * 100:.0f}%);"
                        f"每事件資金費 {s['fund_mean'] * 100:+.2f}%(歷史 {HIST['fund_all'] * 100:+.2f}% / "
                        f"{HIST['fund_recent'] * 100:+.2f}%);出場 {s['reasons']};累計 {_usdt(ls['cum_pnl'], cfg['mask'])}")


def _book_delta(ctx, api, ls, cfg, rec, delta):
    ls["cum_pnl"] = float(ls.get("cum_pnl") or 0.0) + delta
    eqe = float(rec.get("equity_at_entry") or ls.get("start_equity") or 0.0)
    ls["cum_ret"] = float(ls.get("cum_ret") or 0.0) + (delta / eqe if eqe > 0 else 0.0)
    new_term = _k1_term(float(rec["pnl_usdt"]), eqe)
    ls["cum_log"] = float(ls.get("cum_log") or 0.0) + new_term - float(rec.get("k1_term") or 0.0)
    rec["k1_term"] = new_term
    api.stats_event(ctx, "final_from_unknown", float(rec["pnl_usdt"]), float(rec.get("fund_usdt") or 0.0))
    if rec.get("bot_day_est") is not None:
        api.bot_day_add(ctx, delta, day_key=rec.get("bot_day_key"))
    _check_k1(ctx, api, ls, cfg)


def _check_k1(ctx, api, ls, cfg):
    if float(ls.get("cum_log") or 0.0) <= KILL_LOG and not ls.get("kill_alerted"):
        ls["kill_alerted"] = True
        ls["kill_tripped"] = True
        factor = math.exp(float(ls["cum_log"]))
        ctx.emit({"type": "ls_kill", "equity_factor": round(factor, 5), "cum_pnl": round(ls["cum_pnl"], 4),
                  "pause": cfg["kill_pause"]})
        _push(ctx, api, f"🛑 新上市做空:累計 {_usdt(ls['cum_pnl'], cfg['mask'])}(以每筆進場權益複利計,"
                        f"權益剩 {factor * 100:.1f}%),已達規格 K1 的 −20%。"
                        + ("依設定停開新倉,既有部位照規則管理到出場。" if cfg["kill_pause"] else
                           "依規格建議停止新進場:guards 設 listing_short_max_open = 0(或 listing_short_kill_pause = true)"
                           "後重啟,既有部位會照規則管理到出場。"))


def _housekeeping(ctx, api, ls, cfg, now):
    for sym in list(ls["events"]):
        ev = ls["events"][sym]
        if ev.get("status") in ("watch", "open", "entering"):
            continue
        if now - int(ev.get("first_seen_ms") or now) > EVENT_KEEP_MS:
            del ls["events"][sym]
