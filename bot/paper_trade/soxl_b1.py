# -*- coding: utf-8 -*-
import re
from datetime import date, datetime, timedelta, timezone

import listing_short as LS
import pt_guards

SPEC_VERSION = "B1-v1"
LANE_TAG = "SOXL_B1"
SYM = "SOXLUSDT"
LOOK = 14
MIN = 60_000
BAR15 = 15 * MIN
DAY_MS = 86_400_000

US_HALF_DAYS = frozenset({"2026-11-27", "2026-12-24", "2027-11-26"})

SIDES = ("LONG", "SHORT")
ENTER = {"LONG": "BUY", "SHORT": "SELL"}
EXIT = {"LONG": "SELL", "SHORT": "BUY"}
SIGN = {"LONG": 1, "SHORT": -1}

DEFAULT_SIZE_PCT = 10.0
DEFAULT_LEVERAGE = 3
PREP_BEFORE_MS = 30 * MIN
LAST_ARM_MS = 5 * MIN
CONFIRM_MS = 50 * 1000
ABSENT_MS = 30 * 1000
FIRED_MS = 60 * 1000
LOST_MS = 5 * MIN
STOP_FAIL_MAX = 3
KEEP_CLOSED = 400
ALERT_EVERY_MS = 10 * MIN
ACTIVE_POLL_S = 15.0
FAST_POLL_S = 5.0
FEE_EST = 0.0005
FINALIZE_AFTER_MS = 60 * 1000
FINALIZE_EVERY_MS = 55 * 1000
FINALIZE_GIVEUP_MS = 24 * 3_600_000
ORDER, ALGO = "/fapi/v1/order", "/fapi/v1/algoOrder"
FIRED = ("TRIGGERING", "TRIGGERED", "FINISHED")
DONE = ("FILLED", "CANCELED", "REJECTED", "EXPIRED", "EXPIRED_IN_MATCH")
BAD_STOP = ("SEND_FAIL", "ABSENT", "REJECTED", "EXPIRED", "EXPIRED_IN_MATCH", "UNKNOWN", "STUCK")
UNSURE_CODES = (-1000, -1001, -1006, -1007)
HIST_MAX_DD = 0.77

REASON_WORDS = {"close": "收盤平倉", "stop": "停損(碰到對面邊)", "both": "兩邊都碰到(等於停損)",
                "kill_switch": "帳戶斷路器清倉", "no_stop": "停損掛不上,直接平倉",
                "external_close": "交易所端已平倉(強平、強制減倉,或查不到結果的停損 / 平倉單)"}
SKIP_WORDS = {"touched": "機器人掛單前已經碰到邊界", "touched_at_arm": "掛單當下價格已越過邊界",
              "too_late": "離收盤不到 5 分鐘", "bot_kill_switch": "機器人當日虧損斷路器",
              "history_incomplete": "過去 14 個交易日的 K 線不完整", "one_way_mode": "帳戶不是雙向持倉模式",
              "reserved": "SOXLUSDT 在保留清單", "entry_failed": "進場單送不出去",
              "entry_gone": "進場單不見了而且沒有部位(沒送成,或觸發後被交易所拒絕)",
              "lane_conflict": "portfolio 裡有 SOXLUSDT 的 lane,會和這個策略的部位混在一起", "no_open_bar": "讀不到 9:30 那根 K 線",
              "paused": "已暫停進場", "flag_off": "策略已關閉",
              "kill_switch": "帳戶斷路器", "no_trade": "整天沒碰到邊界", "below_min_notional": "部位太小,低於最小下單金額",
              "below_min_qty": "部位太小,低於最小下單量", "equity_unreadable": "帳戶權益是 0 或讀不到",
              "margin_type": "改不成全倉模式"}


def flag_on(guards, mode):
    return mode == "real" and bool((guards or {}).get("soxl_b1")) and not (guards or {}).get("soxl_avg")


def needs_tick(st):
    b1 = (st or {}).get("b1")
    return isinstance(b1, dict) and bool(b1.get("day") or any(not c.get("final") for c in b1.get("closed") or []))


def _utc_ms(day):
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)


def _sunday(year, month, nth):
    d = date(year, month, 1)
    return d + timedelta(days=(6 - d.weekday()) % 7 + 7 * (nth - 1))


def ny_offset_h(day):
    return -4 if _sunday(day.year, 3, 2) <= day < _sunday(day.year, 11, 1) else -5


def session(day):
    if day.weekday() >= 5:
        return None
    if day.year not in pt_guards.US_HOLIDAY_YEARS:
        raise ValueError(f"{day.year} 不在美股假日表")
    iso = day.isoformat()
    if iso in pt_guards.US_MARKET_HOLIDAYS:
        return None
    base = _utc_ms(day) - ny_offset_h(day) * 3_600_000
    return {"date": iso, "open_ms": base + 570 * MIN, "close_ms": base + (780 if iso in US_HALF_DAYS else 960) * MIN}


def session_at(now_ms):
    t = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc)
    return session((t + timedelta(hours=ny_offset_h(t.date()))).date())


def sigma_prev_close(bars15, day):
    moves, prev_close, d = [], None, day
    while len(moves) < LOOK:
        d -= timedelta(days=1)
        ses = session(d)
        if ses is None:
            continue
        first, last = bars15.get(ses["open_ms"]), bars15.get(ses["close_ms"] - BAR15)
        if not first or not last:
            return None
        if prev_close is None:
            prev_close = last[1]
        moves.append(abs(last[1] / first[0] - 1.0))
    return sum(moves) / LOOK, prev_close


def bands(open_px, prev_close, sigma):
    return max(open_px, prev_close) * (1.0 + sigma), min(open_px, prev_close) * (1.0 - sigma)


def position_view(st):
    own = (((st or {}).get("b1") or {}).get("day") or {}).get("own") or {}
    return {f"{LANE_TAG}:{s}": {"symbol": SYM, "ps": s, "dir": SIGN[s], "qty": g["qty"], "entry": g["entry"],
                                "notional": g["qty"] * g["entry"]} for s, g in own.items() if g["qty"] > 0}


def reconcile_view(st):
    d = ((st or {}).get("b1") or {}).get("day") or {}
    if not d or any(g["filled"] > 0 for g in d["own"].values()):
        return position_view(st)
    return {f"{LANE_TAG}:{s}": {"symbol": SYM, "ps": s, "dir": SIGN[s], "qty": d["qty"], "entry": d["o"],
                                "notional": d["qty"] * d["o"]} for s in SIDES}


def own_client_ids(st):
    return set((((st or {}).get("b1") or {}).get("day") or {}).get("orders") or {})


def next_wake_s(st, guards, mode, now_ms, default_s, slow=False):
    d = ((st or {}).get("b1") or {}).get("day")
    if not d and not flag_on(guards, mode):
        return default_s
    wait, event = float(default_s), None
    if d:
        wait, event = min(wait, FAST_POLL_S if d.get("urgent") else default_s if slow else ACTIVE_POLL_S), d["close_ms"]
    else:
        try:
            ses = session_at(now_ms)
        except ValueError:
            ses = None
        if ses and ((st.get("b1") or {}).get("last_day") != ses["date"]):
            event = ses["open_ms"] + 1500
            if 0 <= now_ms - ses["open_ms"] < 5 * MIN:
                wait = min(wait, FAST_POLL_S)
    if event and event > now_ms:
        wait = min(wait, (event - now_ms) / 1000.0 + 0.2)
    return max(1.0, wait)


def summary(b1, entries_on):
    d = b1.get("day") or {}
    gp, gl = float(b1.get("gross_win") or 0), float(b1.get("gross_loss") or 0)
    return {"ver": SPEC_VERSION, "entries_on": entries_on, "last_day": b1.get("last_day"), "last_result": b1.get("last_result"),
            "day": {k: d.get(k) for k in ("date", "U", "L", "sigma", "qty", "own", "halt", "closing")} if d else None,
            "n_closed": b1.get("n_closed", 0), "wins": b1.get("wins", 0), "cum_pnl": round(float(b1.get("cum_pnl") or 0), 4),
            "profit_factor": round(gp / gl, 3) if gl > 0 else None, "cum_ret": round(float(b1.get("cum_ret") or 0), 5),
            "drawdown": round(float(b1.get("peak_ret") or 0) - float(b1.get("cum_ret") or 0), 5),
            "pending_finalize": sum(1 for c in b1.get("closed") or [] if not c.get("final"))}


def _cfg(ctx):
    g = ctx.guards or {}
    return {"size_pct": float(g.get("soxl_b1_size_pct", DEFAULT_SIZE_PCT)),
            "leverage": int(g.get("soxl_b1_leverage", DEFAULT_LEVERAGE)), "mask": bool(g.get("mask_equity_push"))}


def _push(ctx, api, msg):
    tag = f"[{ctx.acct_tag}]" if getattr(ctx, "acct_tag", "") else ""
    try:
        api.discord_push(ctx.webhook, f"{tag}[SOXL B1] {msg}")
    except Exception:
        pass


def _err(ctx, api, where, e):
    try:
        if api.emit_throttled(ctx, {"type": "error", "lane": LANE_TAG, "where": where, "err": str(e)[:300]}):
            print(f"[{LANE_TAG}] {where}: {str(e)[:160]}")
    except Exception:
        pass


def _alert(ctx, api, d, key, now, msg):
    al = d.setdefault("alerts", {})
    if now - int(al.get(key) or 0) >= ALERT_EVERY_MS:
        al[key] = int(now)
        _push(ctx, api, msg)


def _bars(api, interval, start_ms, limit):
    return LS.parse_klines(api.public_get(f"{api.FAPI}/fapi/v1/klines", {
        "symbol": SYM, "interval": interval, "startTime": int(start_ms), "limit": int(limit)}))


def _positions(bx):
    out = {s: (0.0, 0.0) for s in SIDES}
    rows = bx._req("GET", "/fapi/v2/positionRisk", {"symbol": SYM})
    if not rows:
        raise RuntimeError("部位讀數是空的")
    for r in rows if isinstance(rows, list) else [rows]:
        s = str(r.get("positionSide") or "").upper()
        if s in out:
            out[s] = (abs(float(r.get("positionAmt") or 0)), float(r.get("entryPrice") or 0))
        elif abs(float(r.get("positionAmt") or 0)) > 0:
            raise RuntimeError("帳戶不是雙向持倉模式,但 SOXLUSDT 有部位")
    return out


def _err_code(err):
    m = re.search(r'"code"\s*:\s*"?(-\d+)', str(err))
    return int(m.group(1)) if m else None


def _rejected(err):
    code = _err_code(err)
    if code is not None:
        return code not in UNSURE_CODES
    return "rate-gate cooldown" in str(err) or pt_guards.classify_order_error(err) == "TRANSIENT"


def _send(ctx, api, d, kind, s, qty, trigger=None):
    bx = ctx.bx
    d["seq"] += 1
    cid = pt_guards.make_client_id(LANE_TAG, d["open_ms"], kind, salt=f"{kind}_{s}{d['seq']}_{d['armed_ms']}")
    o = d["orders"][cid] = {"kind": kind, "side": s, "qty": qty, "sent_ms": int(api.now_ms(ctx)), "acc": False, "final": False,
                            "exec": 0.0, "avg": 0.0, "st": "SENDING"}
    try:
        api.save_state(ctx)
    except Exception as e:
        if kind == "en":
            o.update(final=True, st="SEND_FAIL", err=f"存檔失敗:{e}"[:160])
            return o
        _err(ctx, api, "save_state", e)
    q = api.fmt(api.rs(qty, d["step"], api.ROUND_DOWN))
    for k in range(3):
        try:
            if kind == "cl":
                bx.close_market(SYM, EXIT[s], q, s, client_id=cid)
            else:
                r = bx.place_stop(SYM, (ENTER if kind == "en" else EXIT)[s], trigger, s, q, client_id=cid)
                o["algo_id"] = r.get("algoId") if isinstance(r, dict) else None
            o["acc"] = True
            break
        except Exception as e:
            if k < 2 and pt_guards.classify_order_error(e) == "TRANSIENT" and "HTTP 418" not in str(e):
                api.sleep(1.5)
                continue
            o.update(err=str(e)[:160], sent_ms=int(api.now_ms(ctx)))
            if pt_guards.is_duplicate_order_err(e):
                o["acc"] = True
            elif _rejected(e):
                o.update(final=True, st="SEND_FAIL")
            _err(ctx, api, "send_" + kind, e)
            break
    d["urgent"] = True
    return o


def _get(bx, path, params):
    try:
        return bx._req("GET", path, params)
    except Exception as e:
        if _err_code(e) in (-2013, -2011):
            return None
        raise


def _book_fill(d, o, qty, avg):
    new, s = max(0.0, qty - o["exec"]), o["side"]
    o.update(exec=qty, avg=avg)
    if o["kind"] != "en":
        if o["sent_ms"] <= d["ext_ms"].get(s, -1):
            d["ext"][s] = max(0.0, round(d["ext"][s] - new, 8))
        return
    for x in d["orders"].values():
        if x["st"] == "ADOPTED" and x["side"] == s and new > 0 and o["sent_ms"] <= x["sent_ms"]:
            cut = min(x["exec"], new)
            x["exec"], new = round(x["exec"] - cut, 8), new - cut


def _refresh(ctx, d, pos, now):
    for cid, o in d["orders"].items():
        if o["final"]:
            continue
        child = failed = None
        try:
            if o["kind"] == "cl":
                child = _get(ctx.bx, ORDER, {"symbol": SYM, "origClientOrderId": cid})
            else:
                a = _get(ctx.bx, ALGO, {"clientAlgoId": cid})
                if a is not None:
                    st = str(a.get("algoStatus") or "").upper()
                    o.update(acc=True, seen=True, algo_id=a.get("algoId") or o.get("algo_id"))
                    oid = str(a.get("actualOrderId") or "0")
                    if oid.isdigit() and int(oid) > 0:
                        o["fired"] = True
                        child = _get(ctx.bx, ORDER, {"symbol": SYM, "orderId": int(oid)})
                    elif st in FIRED:
                        o.update(fired=True, st=st)
                    else:
                        o.update(st=st, final=st in DONE)
                        o.pop("odd_ms", None)
                        continue
        except Exception as e:
            failed = o["q_err"] = str(e)[:160]
        if child is not None:
            o.update(acc=True, oid=int(child["orderId"]), st=str(child.get("status") or "").upper())
            _book_fill(d, o, float(child.get("executedQty") or 0), float(child.get("avgPrice") or 0))
            o["final"] = o["st"] in DONE
        if o["final"]:
            o.pop("odd_ms", None)
            continue
        since = now - int(o.setdefault("odd_ms", now))
        if child is not None:
            if since >= FIRED_MS:
                o.update(final=True, st="STUCK")
                ctx.emit({"type": "b1_order_stuck", "cid": cid, **o})
            continue
        soon = o.get("fired") or o["kind"] == "cl" or o["kind"] == "sl" and not o.get("seen")
        if o["acc"] and since >= (FIRED_MS if soon else LOST_MS) \
                or failed and not o["acc"] and now - o["sent_ms"] >= (LOST_MS if o["kind"] == "en" else FIRED_MS):
            q, px = pos[o["side"]]
            o.update(final=True, st="UNKNOWN")
            if o["kind"] == "en":
                more = min(round(q - d["own"][o["side"]]["qty"], 8), round(o["qty"] - o["exec"], 8))
                if more > 0:
                    o.update(exec=round(o["exec"] + more, 8), avg=px)
            ctx.emit({"type": "b1_order_unknown", "cid": cid, **o})
        elif not failed and not o["acc"] and now - o["sent_ms"] >= ABSENT_MS:
            o.update(final=True, st="ABSENT")
    own = {}
    for s in SIDES:
        q_in = cost = q_out = 0.0
        for o in d["orders"].values():
            if o["side"] == s and o["kind"] == "en":
                q_in, cost = q_in + o["exec"], cost + o["exec"] * o["avg"]
            elif o["side"] == s:
                q_out += o["exec"]
        own[s] = {"qty": max(0.0, round(q_in - q_out - d["ext"][s], 8)), "entry": cost / q_in if q_in else 0.0, "filled": q_in}
    d["own"] = own


def _orders(d, kind, side=None):
    return [o for o in d["orders"].values() if o["kind"] == kind and not o["final"] and side in (None, o["side"])]


def _cancel(ctx, api, d, pos, orders):
    if not orders:
        return []
    for o in orders:
        if o.get("algo_id") and not o.get("fired"):
            try:
                ctx.bx.cancel_algo(o["algo_id"])
            except Exception as e:
                if not pt_guards.is_benign_cancel_err(e):
                    _err(ctx, api, "cancel", e)
    _refresh(ctx, d, pos, int(api.now_ms(ctx)))
    left = [o for o in orders if not o["final"]]
    d["urgent"] = d["urgent"] or bool(left)
    return left


def _sweep(ctx, api, keep=()):
    rows = [a for a in ctx.bx.open_algos(SYM, strict=True) if a.get("clientAlgoId") not in keep]
    for a in rows:
        ctx.emit({"type": "b1_stray_order", "cid": a.get("clientAlgoId"), "algo_id": a.get("algoId")})
        try:
            ctx.bx.cancel_algo(a["algoId"])
        except Exception as e:
            if not pt_guards.is_benign_cancel_err(e):
                _err(ctx, api, "cancel", e)
    return not rows


def _all_clear(ctx, api, d, pos, left, now):
    if not left and all(q <= d["step"] / 2 for q, _ in pos.values()) and _sweep(ctx, api):
        return True
    d["urgent"] = True
    if now - d["short_ms"].setdefault("left", now) >= MIN:
        _alert(ctx, api, d, "cancel", now, "⚠️ 要收工,但還有單沒撤掉、查不到結果,或部位還沒歸零,每輪重試中")
    return False


def tick(ctx, api):
    st, now = ctx.st, int(api.now_ms(ctx))
    on = flag_on(ctx.guards, ctx.mode)
    b1 = st.get("b1")
    if not isinstance(b1, dict):
        if not on:
            return
        b1 = st["b1"] = {"ver": SPEC_VERSION, "day": None, "last_day": None, "closed": [], "n_closed": 0, "wins": 0,
                         "cum_pnl": 0.0, "cum_ret": 0.0, "peak_ret": 0.0, "gross_win": 0.0, "gross_loss": 0.0}
        c = _cfg(ctx)
        ctx.emit({"type": "b1_activate", "ver": SPEC_VERSION, "size_pct": c["size_pct"]})
        _push(ctx, api, f"🆕 策略啟用({SPEC_VERSION}):每筆名目 = 權益的 {c['size_pct']:g}%,每個美股交易日最多一筆")
    for fn in (_finalize, _watch if on else None, _arm if on else None, _manage):
        try:
            if fn:
                for _ in range(5):
                    if not fn(ctx, api, b1, _cfg(ctx), int(api.now_ms(ctx))):
                        break
        except Exception as e:
            _err(ctx, api, fn.__name__, f"{type(e).__name__}: {e}")
            d = b1.get("day")
            if fn is _manage and d:
                d["short_ms"], d["urgent"] = {}, True
                if now >= d["close_ms"] or any(g["filled"] > 0 for g in d["own"].values()):
                    _alert(ctx, api, d, "manage", now, f"⚠️ 查詢 / 管理部位時出錯,每輪重試中:{str(e)[:100]}")
    ctx.b1_diag = summary(b1, on)


def _skip(ctx, api, b1, iso, reason, **extra):
    b1.update(last_day=iso, last_result=reason)
    ctx.emit({"type": "b1_skip", "date": iso, "reason": reason, **extra})
    _push(ctx, api, f"⏭️ {iso} 不進場:{SKIP_WORDS.get(reason, reason)}")
    api.save_state(ctx)


def _blocked(ctx):
    if not getattr(ctx, "hedge", False):
        return "one_way_mode"
    if SYM in pt_guards.resolve_reserved_sides(ctx.guards, None):
        return "reserved"
    if any(sp.get("symbol") == SYM for sp in (getattr(ctx, "lanes", None) or {}).values()):
        return "lane_conflict"
    return None


def _prep(api, b1, ses):
    prep = b1.get("prep")
    if prep and prep["date"] == ses["date"]:
        return prep
    bars, t = {}, ses["open_ms"] - 28 * DAY_MS
    while t < ses["open_ms"]:
        rows = _bars(api, "15m", t, 1500)
        bars.update({b["t"]: (b["o"], b["c"]) for b in rows})
        if not rows or rows[-1]["t"] < t + BAR15:
            break
        t = rows[-1]["t"] + BAR15
    got = sigma_prev_close(bars, date.fromisoformat(ses["date"]))
    if got is None:
        return None
    b1["prep"] = {"date": ses["date"], "sigma": got[0], "pc": got[1]}
    return b1["prep"]


def _levels(ctx, api, prep, ses, now):
    bars = [b for b in _bars(api, "1m", ses["open_ms"], 500) if ses["open_ms"] <= b["t"] < ses["close_ms"]]
    if not bars or bars[0]["t"] != ses["open_ms"]:
        return None
    step, min_qty, tick_sz, min_notional = LS._filters(ctx, api, SYM, now)
    if not step or not tick_sz:
        raise RuntimeError("SOXLUSDT 下單精度讀不到")
    u_s, l_s = (api.fmt(api.rs(v, tick_sz, api.ROUND_HALF_UP)) for v in bands(bars[0]["o"], prep["pc"], prep["sigma"]))
    return {"o": bars[0]["o"], "U": float(u_s), "L": float(l_s), "U_s": u_s, "L_s": l_s, "step": step, "min_qty": min_qty,
            "min_notional": min_notional, "hi": max(b["h"] for b in bars), "lo": min(b["l"] for b in bars)}


def _new_day(api, ctx, ses, **kw):
    now = int(api.now_ms(ctx))
    return {**ses, "armed_ms": now, "from_ms": ses["open_ms"] - MIN, "orders": {}, "ext": {s: 0.0 for s in SIDES}, "ext_ms": {},
            "own": {s: {"qty": 0.0, "entry": 0.0, "filled": 0.0} for s in SIDES}, "short_ms": {}, "told": [], "seq": 0,
            "halt": None, "closing": None, "urgent": True, "takeover": False, **kw}


def _watch(ctx, api, b1, cfg, now):
    if b1.get("day") or _blocked(ctx):
        b1.pop("seen_ms", None)
        b1.pop("idle_ms", None)
        return
    pos = _positions(ctx.bx)
    live = [s for s in SIDES if pos[s][0] > 0]
    if not live:
        b1.pop("seen_ms", None)
        if now - b1.setdefault("idle_ms", now) >= CONFIRM_MS:
            _sweep(ctx, api)
        return
    b1.pop("idle_ms", None)
    seen = now - b1.setdefault("seen_ms", now)
    if seen < CONFIRM_MS:
        return
    try:
        ses = session_at(now)
    except ValueError:
        ses = None
    lv = prep = None
    if ses and ses["open_ms"] <= now < ses["close_ms"]:
        try:
            prep = _prep(api, b1, ses)
            lv = _levels(ctx, api, prep, ses, now) if prep else None
        except Exception:
            if seen < 10 * MIN:
                raise
    if lv:
        d = _new_day(api, ctx, ses, pc=prep["pc"], sigma=prep["sigma"], qty=pos[live[0]][0], **lv)
        b1.update(last_day=ses["date"])
    else:
        iso = ses["date"] if ses else datetime.fromtimestamp(now / 1000.0, tz=timezone.utc).date().isoformat()
        d = _new_day(api, ctx, {"date": iso, "open_ms": now, "close_ms": now}, from_ms=now - DAY_MS, pc=None, sigma=None, o=None,
                     U=None, L=None, U_s="?", L_s="?", qty=pos[live[0]][0], step=LS._filters(ctx, api, SYM, now)[0] or 0.01)
    last = (b1["closed"] or [None])[-1]
    if last and not last.get("final"):
        b1["closed"].pop()
        d.update(from_ms=last["from_ms"], merged=True)
        if last.get("bot_day_est") is not None:
            api.bot_day_add(ctx, -float(last["bot_day_est"]), day_key=last.get("bot_day_key"))
    elif last:
        d["from_ms"] = max(d["from_ms"], int(last["exit_ms"]) + 1)
    d.update(takeover=True, told=list(live))
    for s in live:
        d["orders"]["adopt_" + s] = {"kind": "en", "side": s, "qty": pos[s][0], "sent_ms": now, "acc": True, "final": True,
                                     "exec": pos[s][0], "avg": pos[s][1], "st": "ADOPTED"}
        d["own"][s] = {"qty": pos[s][0], "entry": pos[s][1], "filled": pos[s][0]}
    b1.pop("seen_ms")
    b1.update(day=d, last_result="takeover")
    ctx.emit({"type": "b1_takeover", "date": d["date"], "pos": {s: pos[s] for s in live}, "in_session": bool(lv)})
    _push(ctx, api, f"⚠️ 發現沒有紀錄的 SOXLUSDT 部位({'、'.join(f'{s} {pos[s][0]:g}' for s in live)}),已接手:"
                    + (f"停損 {d['L_s'] if live[0] == 'LONG' else d['U_s']},收盤平倉" if lv else "不在交易時段內或算不出停損價,現在市價平倉"))


def _arm(ctx, api, b1, cfg, now):
    if b1.get("day"):
        return
    try:
        ses = session_at(now)
    except ValueError as e:
        if b1.get("calendar_alert") != now // DAY_MS:
            b1["calendar_alert"] = now // DAY_MS
            _push(ctx, api, f"⚠️ {e},無法判斷開收盤時間 → 停止進場,請更新假日表")
        return
    if not ses or b1.get("last_day") == ses["date"] or now < ses["open_ms"] - PREP_BEFORE_MS or now >= ses["close_ms"]:
        return
    iso = ses["date"]
    prep = _prep(api, b1, ses)
    if prep is None:
        return _skip(ctx, api, b1, iso, "history_incomplete")
    if now < ses["open_ms"] or any(getattr(ctx, k, False) for k in ("entries_paused", "ks_tripped", "bot_ks_tripped")):
        return
    if now >= ses["close_ms"] - LAST_ARM_MS:
        return _skip(ctx, api, b1, iso, "too_late")
    why = _blocked(ctx)
    if why:
        return _skip(ctx, api, b1, iso, why)
    if any(q > 0 for q, _ in _positions(ctx.bx).values()):
        return
    lv = _levels(ctx, api, prep, ses, now)
    if lv is None:
        return _skip(ctx, api, b1, iso, "no_open_bar") if now >= ses["open_ms"] + 10 * MIN else None
    if lv["hi"] >= lv["U"] or lv["lo"] <= lv["L"]:
        return _skip(ctx, api, b1, iso, "touched", U=lv["U"], L=lv["L"])
    if not _sweep(ctx, api):
        return
    eq = LS._equity(ctx, api, None)
    if eq is None:
        raise RuntimeError("帳戶權益讀不到")
    qty, notional, why = LS.size_qty(eq, cfg["size_pct"], getattr(ctx, "risk_scale", 1.0), lv["o"], lv["step"], lv["min_qty"], lv["min_notional"])
    if qty > 0 and lv["min_notional"] and qty * lv["L"] < lv["min_notional"]:
        qty, why = 0.0, "below_min_notional"
    if qty <= 0:
        return _skip(ctx, api, b1, iso, why, equity=eq)
    held = {k: v for k, v in ctx.st.get("pos", {}).items() if isinstance(v, dict)}
    allow, why = pt_guards.pre_trade_check(eq, {**held, **LS.position_view(ctx.st)}, SYM, notional, ctx.guards,
                                           getattr(ctx, "day_pnl", None))
    if not allow:
        return _skip(ctx, api, b1, iso, "風控:" + str(why))
    ok, why = LS._prepare_symbol(ctx, api, SYM, cfg["leverage"])
    if not ok:
        return _skip(ctx, api, b1, iso, why)
    d = _new_day(api, ctx, ses, pc=prep["pc"], sigma=prep["sigma"], qty=qty, eq=float(eq), **lv)
    b1.update(day=d, last_day=iso, last_result="armed")
    for s, trig in (("LONG", d["U_s"]), ("SHORT", d["L_s"])):
        o_ = _send(ctx, api, d, "en", s, qty, trig)
        if o_["final"]:
            d["halt"] = "touched_at_arm" if "-2021" in o_["err"] else "entry_failed"
            return
    ctx.emit({"type": "b1_armed", "date": iso, "open": d["o"], "prev_close": prep["pc"], "sigma": round(prep["sigma"], 6),
              "U": d["U"], "L": d["L"], "qty": qty, "equity": round(float(eq), 4), "late_s": round((now - ses["open_ms"]) / 1000)})
    amount = "" if cfg["mask"] else f"(名目約 {notional:.2f} USDT)"
    _push(ctx, api, f"🎯 {iso} 已掛單:碰 {d['U_s']} 做多、碰 {d['L_s']} 做空,數量 {qty:g}{amount}")


def _manage(ctx, api, b1, cfg, now):
    d = b1.get("day")
    if not d:
        return False
    d["urgent"] = False
    tol = d["step"] / 2
    pos = _positions(ctx.bx)
    _refresh(ctx, d, pos, now)
    own = d["own"]
    for o in d["orders"].values():
        if o["st"] in ("STUCK", "UNKNOWN"):
            _alert(ctx, api, d, "stuck", now, "⚠️ 有一張單觸發 / 送出後超過 60 秒還查不到完整結果,已改以實際部位為準繼續管理,請到交易所核對這張單的成交")
    for s in SIDES:
        gap = own[s]["qty"] - pos[s][0]
        key = s + ("少" if gap > 0 else "多")
        for k in (s + "少", s + "多"):
            if k != key or abs(gap) <= tol or any(o["side"] == s and not o["final"] and (o.get("fired") or not o["acc"] or o["kind"] == "cl")
                                                  for o in d["orders"].values()):
                d["short_ms"].pop(k, None)
        if abs(gap) > tol and now - d["short_ms"].setdefault(key, now) >= CONFIRM_MS:
            d["short_ms"].pop(key)
            if gap > 0:
                d["ext"][s] += gap
                d["ext_ms"][s] = now
            else:
                d["seq"] += 1
                d["orders"][f"adopt{d['seq']}"] = {"kind": "en", "side": s, "qty": -gap, "sent_ms": now, "acc": True, "final": True,
                                                   "exec": -gap, "avg": pos[s][1], "st": "ADOPTED"}
            ctx.emit({"type": "b1_position_fix", "side": s, "gap": gap})
            _alert(ctx, api, d, "fix" + key, now, f"⚠️ {s} 部位和帳上差 {abs(gap):g},已改以交易所的部位為準")
            return True
        if own[s]["filled"] > 0 and s not in d["told"]:
            d["told"].append(s)
            ctx.emit({"type": "b1_fill", "date": d["date"], "side": s, **own[s]})
            word, stop = ("📈 做多", d["L_s"]) if s == "LONG" else ("📉 做空", d["U_s"])
            _push(ctx, api, f"{word}成交 {own[s]['filled']:g} @ {own[s]['entry']:.6g},停損 {stop},收盤平倉")
    filled = [s for s in SIDES if own[s]["filled"] > 0]
    if not filled:
        return _wait_for_touch(ctx, api, b1, d, pos, now)
    if not d["closing"]:
        flatten = getattr(ctx, "ks_tripped", False) and (ctx.guards or {}).get("kill_switch_flatten")
        d["closing"] = ("both" if len(filled) == 2 else "kill_switch" if flatten
                        else "close" if now >= d["close_ms"] else None)
    live = [s for s in SIDES if own[s]["qty"] > tol]
    if live and not d["closing"]:
        if _ensure_stop(ctx, api, d, pos, live[0], now):
            _cancel(ctx, api, d, pos, _orders(d, "en"))
            if d["takeover"] and _sweep(ctx, api, set(d["orders"])):
                d["takeover"] = False
        return bool(d["closing"]) or any(d["own"][s]["filled"] > 0 for s in SIDES if s not in filled)
    left = _cancel(ctx, api, d, pos, _orders(d, "en"))
    live = [s for s in SIDES if d["own"][s]["qty"] > tol]
    if live and not d["closing"]:
        return True
    if live:
        return any([_close(ctx, api, d, pos, s, now) for s in live])
    left += _cancel(ctx, api, d, pos, _orders(d, "sl") + _orders(d, "cl"))
    if any(d["own"][s]["qty"] > tol for s in SIDES):
        return True
    if _all_clear(ctx, api, d, pos, left, now):
        _settle(ctx, api, b1, d, cfg)
    return False


def _wait_for_touch(ctx, api, b1, d, pos, now):
    entries = [o for o in d["orders"].values() if o["kind"] == "en"]
    halt = d["halt"] or ("no_trade" if now >= d["close_ms"] else "kill_switch" if getattr(ctx, "ks_tripped", False)
                         else "paused" if getattr(ctx, "entries_paused", False)
                         else "bot_kill_switch" if getattr(ctx, "bot_ks_tripped", False)
                         else "flag_off" if not flag_on(ctx.guards, ctx.mode)
                         else "entry_gone" if len(entries) < 2 or any(o["final"] for o in entries) else None)
    if not halt:
        return False
    d["halt"] = halt
    left = _cancel(ctx, api, d, pos, _orders(d, "en"))
    if any(d["own"][s]["filled"] > 0 for s in SIDES):
        return True
    if _all_clear(ctx, api, d, pos, left, now):
        b1["day"] = None
        _skip(ctx, api, b1, d["date"], halt, U=d["U"], L=d["L"])
    return False


def _ensure_stop(ctx, api, d, pos, s, now):
    qty, stops = d["own"][s]["qty"], _orders(d, "sl", s)
    if any(o.get("fired") or not o["acc"] for o in stops):
        d["urgent"] = True
        return False
    good = [o for o in stops if abs(o["qty"] - qty) < d["step"] / 2][:1]
    if not good:
        tried = [o for o in d["orders"].values() if o["kind"] == "sl"]
        bad = sum(o["st"] in BAD_STOP for o in tried)
        if bad >= STOP_FAIL_MAX or len(tried) >= 20:
            d["closing"] = "no_stop"
            return False
        o = _send(ctx, api, d, "sl", s, qty, d["L_s"] if s == "LONG" else d["U_s"])
        if o["final"] and "-2021" in o["err"]:
            d["closing"] = "stop"
        elif o["final"]:
            _alert(ctx, api, d, "stop", now, f"⚠️ 停損掛不上(第 {bad + 1} 次;{STOP_FAIL_MAX} 次就市價平倉):{o['err'][:80]}")
        if not o["acc"]:
            return False
        ctx.emit({"type": "b1_stop_set", "side": s, "qty": qty, "trigger": d["L"] if s == "LONG" else d["U"]})
        good = [o]
    _cancel(ctx, api, d, pos, [o for o in stops if o is not good[0]])
    return True


def _close(ctx, api, d, pos, s, now):
    if _orders(d, "cl", s) or any(o.get("fired") for o in _orders(d, "sl", s)):
        d["urgent"] = True
        return False
    dead = [c for c, o in d["orders"].items() if o["kind"] == "cl" and o["final"] and not o["exec"]]
    for c in dead[:-3]:
        del d["orders"][c]
    o = _send(ctx, api, d, "cl", s, min(d["own"][s]["qty"], pos[s][0]) or d["own"][s]["qty"])
    ctx.emit({"type": "b1_close_sent", "side": s, "qty": o["qty"], "reason": d["closing"], "st": o["st"]})
    if o["final"]:
        d["urgent"] = len(dead) < 3
        if "-2022" not in o["err"] or pos[s][0] > 0:
            _alert(ctx, api, d, "close", now, f"⚠️ 平倉單被拒,每輪重試中(停損單還掛著):{o['err'][:80]}")
    return o["acc"]


def _settle(ctx, api, b1, d, cfg):
    now = int(api.now_ms(ctx))
    done = [o for o in d["orders"].values() if o["exec"] > 0]
    by = {k: sum(o["exec"] for o in done if o["kind"] == k) for k in ("sl", "cl")}
    reason = (d["closing"] if d["closing"] and by["cl"] else "stop" if by["sl"] else "external_close")
    gross = turnover = notional = 0.0
    legs = {}
    for s in SIDES:
        g = d["own"][s]
        if g["filled"] <= 0:
            continue
        outs = [(o["exec"], o["avg"]) for o in done if o["side"] == s and o["kind"] != "en"]
        if d["ext"][s] > 0:
            try:
                mark = float((api.mark_prices(ctx) or {}).get(SYM) or 0)
            except Exception:
                mark = 0.0
            outs.append((d["ext"][s], mark or g["entry"]))
        gross += sum(SIGN[s] * (px - g["entry"]) * q for q, px in outs)
        turnover += g["filled"] * g["entry"] + sum(q * px for q, px in outs)
        notional = max(notional, g["filled"] * g["entry"])
        legs[s] = {"qty": g["filled"], "entry": g["entry"], "exit": sum(q * px for q, px in outs) / sum(q for q, _ in outs) if outs else None}
    pnl = gross - FEE_EST * turnover
    ok, key = api.bot_day_add(ctx, pnl)
    rec = {"date": d["date"], "legs": legs, "reason": reason, "from_ms": d["from_ms"], "exit_ms": now, "notional": notional,
           "U": d["U"], "L": d["L"], "gross": gross, "pnl_usdt": pnl, "final": False, "bot_day_est": pnl if ok else None, "bot_day_key": key,
           "fills": [[o["oid"], o["exec"]] for o in done if o.get("oid")]}
    b1["closed"] = [c for c in b1["closed"] if not c.get("final")] + [rec] if len(b1["closed"]) >= KEEP_CLOSED else b1["closed"] + [rec]
    b1.update(day=None, last_result=reason)
    if not d.get("merged"):
        api.stats_event(ctx, "pending")
    ctx.emit({"type": "b1_closed", "date": d["date"], "reason": reason, "legs": legs, "gross": round(gross, 6), "ext": d["ext"]})
    _push(ctx, api, f"{'📗' if pnl >= 0 else '📕'} {d['date']} 出場:{REASON_WORDS.get(reason, reason)},"
                    f"損益約 {LS._usdt(pnl, cfg['mask'])}({pnl / notional * 100:+.2f}% 名目);對帳後更新")
    api.save_state(ctx)


def _true_pnl(ctx, api, rec):
    rows = ctx.bx._req("GET", "/fapi/v1/userTrades", {"symbol": SYM, "startTime": rec["from_ms"],
                                                      "endTime": rec["exit_ms"] + 15 * MIN, "limit": 1000})
    got, net, cash, fee = {}, {s: 0.0 for s in SIDES}, 0.0, 0.0
    for r in rows:
        q, sign = float(r["qty"]), 1 if r["side"] == "BUY" else -1
        got[int(r["orderId"])] = got.get(int(r["orderId"]), 0.0) + q
        net[r["positionSide"]] += sign * q
        cash -= sign * q * float(r["price"])
        asset, c = str(r.get("commissionAsset") or "USDT").upper(), float(r.get("commission") or 0)
        fee += c if asset == "USDT" or not c else c * float((api.mark_prices(ctx) or {})[asset + "USDT"])
    if not rows or any(abs(v) > 1e-6 for v in net.values()) or any(got.get(int(i), 0.0) < q - 1e-6 for i, q in rec["fills"]):
        return None
    fund = 0.0
    for f in LS._funding_rows(api, SYM, rec["from_ms"], rec["exit_ms"]):
        for r in rows:
            if int(r["time"]) <= f["t"]:
                fund -= float(r["qty"]) * (1 if r["side"] == "BUY" else -1) * (f["mark"] or float(r["price"])) * f["rate"]
    return cash, fee, fund


def _finalize(ctx, api, b1, cfg, now):
    for rec in b1["closed"]:
        age = now - int(rec["exit_ms"])
        if rec.get("final") or age < FINALIZE_AFTER_MS or now - int(rec.get("try_ms") or 0) < (
                FINALIZE_EVERY_MS if age < 30 * MIN else ALERT_EVERY_MS):
            continue
        rec["try_ms"] = now
        got = None
        try:
            got = _true_pnl(ctx, api, rec)
        except Exception as e:
            _err(ctx, api, "true_pnl", f"{type(e).__name__}: {e}")
        if got:
            rec.update(gross=got[0], fee_usdt=got[1], fund_usdt=got[2], pnl_usdt=got[0] - got[1] + got[2], final=True, src="trades")
        elif age >= FINALIZE_GIVEUP_MS:
            rec.update(final=True, src="estimate")
            _push(ctx, api, f"⚠️ {rec['date']} 平倉 24 小時後仍對不到完整的交易所成交紀錄,損益用估計值記帳,請自行核對")
        else:
            continue
        _book(ctx, api, b1, cfg, rec)


def _book(ctx, api, b1, cfg, rec):
    pnl = float(rec["pnl_usdt"])
    b1["n_closed"] += 1
    b1["wins"] += pnl > 0
    b1["cum_pnl"] += pnl
    b1["gross_win" if pnl > 0 else "gross_loss"] += abs(pnl)
    b1["cum_ret"] += pnl / rec["notional"] if rec["notional"] else 0.0
    b1["peak_ret"] = max(b1["peak_ret"], b1["cum_ret"])
    api.stats_event(ctx, "unknown" if rec["src"] == "estimate" else "final_from_pending", pnl, float(rec.get("fund_usdt") or 0))
    if rec.get("bot_day_est") is not None:
        api.bot_day_add(ctx, pnl - float(rec["bot_day_est"]), day_key=rec.get("bot_day_key"))
    pf = f"{b1['gross_win'] / b1['gross_loss']:.2f}" if b1["gross_loss"] > 0 else "—"
    ctx.emit({"type": "b1_final", "date": rec["date"], "src": rec["src"], "pnl_usdt": round(pnl, 6),
              "fee_usdt": rec.get("fee_usdt"), "fund_usdt": rec.get("fund_usdt"), "n": b1["n_closed"]})
    _push(ctx, api, f"🧾 {rec['date']} 對帳完成:損益 {LS._usdt(pnl, cfg['mask'])};累計 {b1['n_closed']} 筆 "
                    f"{LS._usdt(b1['cum_pnl'], cfg['mask'])},獲利因子 {pf}")
    if b1["peak_ret"] - b1["cum_ret"] >= HIST_MAX_DD and not b1.get("dd_alerted"):
        b1["dd_alerted"] = True
        _push(ctx, api, f"🛑 累計回撤已達 1 倍名目的 {HIST_MAX_DD * 100:.0f}%,比 2010 年以來回測的最大回撤還大。"
                        f"建議停用:guards.json 的 soxl_b1 改成 false 後重啟(有部位會照規則管理到出場)")
    api.save_state(ctx)
