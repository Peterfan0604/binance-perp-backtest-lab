# -*- coding: utf-8 -*-
import inspect
import math
import numpy as np

from qr_strategies import STRATEGIES

TREND_FAMILIES = {"trend", "momentum", "趨勢", "動能"}
MOMENTUM_FAMILIES = {"momentum", "動能"}


def default_exit(family, trail=False, be=1.0, trail_k=3.0):
    if trail and family in TREND_FAMILIES:
        mode = "trail_tp" if family in MOMENTUM_FAMILIES else "trail"
        return dict(exit_mode=mode, be_trigger=be, trail_k=trail_k)
    return dict(exit_mode="fixed", be_trigger=0.0, trail_k=0.0)


def exit_candidates(cfg):
    be = float(cfg.get("trail_be", 1.0)); tk = float(cfg.get("trail_k", 3.0))
    return [
        dict(exit_mode="fixed",    be_trigger=0.0, trail_k=0.0),
        dict(exit_mode="trail",    be_trigger=be,  trail_k=tk),
        dict(exit_mode="trail_tp", be_trigger=be,  trail_k=tk),
    ]


def exit_params(spec):
    d = default_exit(spec.get("family", ""))
    return dict(
        atr_mult=float(spec.get("atr_mult", 2.0)),
        rr=float(spec.get("rr", 2.0) or 2.0),
        exit_mode=spec.get("exit_mode", d["exit_mode"]),
        be_trigger=float(spec.get("be_trigger", d["be_trigger"])),
        trail_k=float(spec.get("trail_k", d["trail_k"])),
        ma_len=int(spec.get("ma_len", 20)),
        ma_kind=str(spec.get("ma_kind", "sma")),
    )


def split_entry_params(fn, params):
    keys = set(inspect.signature(fn).parameters.keys())
    return {k: v for k, v in (params or {}).items() if k in keys}


def entry_signals(fn, df, params):
    return fn(df, **split_entry_params(fn, params))


def apply_funding_veto(long_sig, short_sig, funding, thr):
    f = np.asarray(funding, dtype=float)
    L = np.asarray(long_sig, dtype=bool).copy()
    S = np.asarray(short_sig, dtype=bool).copy()
    fin = np.isfinite(f)
    if thr is not None and thr > 0:
        L &= ~(fin & (f >= thr))
        S &= ~(fin & (f <= -thr))
    return L, S


def signals_for_spec(spec, df):
    fn = STRATEGIES[spec["strategy"]]["fn"]
    long_sig, short_sig = entry_signals(fn, df, spec.get("params"))
    L = np.asarray(long_sig, dtype=bool).copy()
    S = np.asarray(short_sig, dtype=bool).copy()
    if spec.get("close_only"):
        L[:] = False
        S[:] = False
        return L, S
    sf = spec.get("side", "both")
    if sf == "long":
        S[:] = False
    elif sf == "short":
        L[:] = False
    thr = spec.get("funding_veto_thr")
    cols = getattr(df, "columns", [])
    if thr and ("funding" in cols):
        L, S = apply_funding_veto(L, S, df["funding"].values, float(thr))
    return L, S


def funding_required(spec):
    if spec.get("funding_veto_thr"):
        return True
    return str(spec.get("strategy", "")).startswith("funding")


def assert_funding_parity(spec, df):
    if not funding_required(spec):
        return True
    cols = getattr(df, "columns", [])
    ok = ("funding" in cols) and bool(np.isfinite(np.asarray(df["funding"].values, dtype=float)).any())
    if not ok:
        raise ValueError(
            f"parity precondition: spec {spec.get('id', spec.get('strategy'))} needs a 'funding' column "
            f"(funding_veto_thr or funding-family) but df has none — research would veto/use funding, live would not -> drift")
    return True


LIVE_EXECUTABLE_EXIT_MODES = {"fixed", "trail", "trail_tp"}


def exit_live_executable(spec):
    return exit_params(spec)["exit_mode"] in LIVE_EXECUTABLE_EXIT_MODES


def assert_exit_parity(spec):
    em = exit_params(spec)["exit_mode"]
    if em not in LIVE_EXECUTABLE_EXIT_MODES:
        raise ValueError(
            f"exit parity precondition: spec {spec.get('id', spec.get('strategy'))} uses exit_mode='{em}', "
            f"which the live bracket executor cannot reproduce (no signal-exit path) -> research exits on the "
            f"dynamic signal, live would not -> parity break. Keep research-only or add a live signal-exit path.")
    return True


SPEC_KEYS_WHITELIST = frozenset({
    "strategy", "family", "params", "side", "close_only", "funding_veto_thr",
    "exit_mode", "be_trigger", "trail_k", "atr_mult", "rr", "ma_len", "ma_kind",
    "id", "symbol", "timeframe", "max_hold_bars", "risk_pct", "regime_gate", "oos", "source",
    "hypothesis", "expected_regime", "failure_regime",
    "dead_zone_calendar",
})


def assert_spec_keys(spec, extra_allowed=None):
    allowed = SPEC_KEYS_WHITELIST if not extra_allowed else (SPEC_KEYS_WHITELIST | set(extra_allowed))
    keys = set((spec or {}).keys())
    unknown = keys - allowed
    if unknown:
        raise ValueError(
            "spec key whitelist: spec %r has unknown key(s) %s (typo? not in whitelist) -- "
            "silently-ignored keys cause research!=intent drift; fix the typo or add to SPEC_KEYS_WHITELIST."
            % (spec.get("id", spec.get("strategy", "?")), sorted(unknown)))
    if "strategy" not in keys:
        raise ValueError("spec key whitelist: spec is missing required key 'strategy'")
    return True


_DAY_MS = 86_400_000
_HOUR_MS = 3_600_000


def is_weekend_dead_zone_ms(ts_ms):
    ts = int(ts_ms)
    wd = (ts // _DAY_MS + 3) % 7
    hr = (ts % _DAY_MS) // _HOUR_MS
    return (wd == 4 and hr >= 20) or wd in (5, 6)


def weekend_dead_mask(ts_ms_arr):
    ts = np.asarray(ts_ms_arr, dtype=np.int64)
    wd = (ts // _DAY_MS + 3) % 7
    hr = (ts % _DAY_MS) // _HOUR_MS
    return ((wd == 4) & (hr >= 20)) | (wd == 5) | (wd == 6)


def held_live_bars(entry_close_ms, bar_close_ms, period_ms):
    try:
        e, b, p = int(entry_close_ms), int(bar_close_ms), int(period_ms)
    except (TypeError, ValueError):
        return 0
    if p <= 0 or b <= e:
        return 0
    held = 0
    for m in range(1, (b - e) // p + 1):
        if not is_weekend_dead_zone_ms(e + m * p):
            held += 1
    return held


def signal_latest(spec, df, atr_period=14):
    from qr_data import atr
    closed = df.iloc[:-1].reset_index(drop=True)
    if len(closed) < 60:
        return 0, None, None
    long_sig, short_sig = signals_for_spec(spec, closed)
    i = len(closed) - 1
    L = bool(np.asarray(long_sig)[i])
    S = bool(np.asarray(short_sig)[i])
    d = 1 if (L and not S) else (-1 if (S and not L) else 0)
    a = atr(closed, atr_period).values
    av = a[i] if (i < len(a) and np.isfinite(a[i]) and a[i] > 0) else None
    return d, av, int(closed["close_time"].iloc[-1])


def initial_sl_tp(side, entry, atr_v, atr_mult, rr, exit_mode):
    dist = atr_mult * atr_v
    has_tp = exit_mode in ("fixed", "trail_tp")
    if side == 1:
        sl = entry - dist
        tp = (entry + rr * dist) if has_tp else None
    else:
        sl = entry + dist
        tp = (entry - rr * dist) if has_tp else None
    return sl, tp


def updated_stop(side, sl, entry, ext, atr_v, be_trigger, trail_k, exit_mode):
    new = sl
    if be_trigger > 0:
        moved = (ext - entry) if side == 1 else (entry - ext)
        if moved >= be_trigger * atr_v:
            new = max(new, entry) if side == 1 else min(new, entry)
    if exit_mode in ("trail", "trail_tp") and trail_k > 0:
        ch = (ext - trail_k * atr_v) if side == 1 else (ext + trail_k * atr_v)
        new = max(new, ch) if side == 1 else min(new, ch)
    return new


def _why(sl, sl0, entry):
    if abs(sl - sl0) < 1e-12:
        return "stop"
    if abs(sl - entry) < 1e-9:
        return "breakeven"
    return "trail"


def simulate_exit(side, e_idx, entry, atr_v, h, l, c, o, n,
                  atr_mult, rr, max_hold, exit_mode, be_trigger, trail_k, ma=None, dead=None):
    sl, tp = initial_sl_tp(side, entry, atr_v, atr_mult, rr, exit_mode)
    sl0 = sl
    ext = entry
    if dead is None:
        jmax = min(n - 1, e_idx + max_hold)
    else:
        lived, jmax = 0, n - 1
        for j in range(e_idx, n):
            if not dead[j]:
                lived += 1
                if lived >= max_hold:
                    jmax = j
                    break
    for j in range(e_idx, jmax + 1):
        hi, lo = h[j], l[j]
        if side == 1:
            if lo <= sl:
                return j, min(sl, o[j]), _why(sl, sl0, entry)
            if tp is not None and hi >= tp:
                return j, tp, "take_profit"
            ext = max(ext, hi)
        else:
            if hi >= sl:
                return j, max(sl, o[j]), _why(sl, sl0, entry)
            if tp is not None and lo <= tp:
                return j, tp, "take_profit"
            ext = min(ext, lo)
        if exit_mode == "ma_revert" and ma is not None:
            mv = ma[j]
            if np.isfinite(mv) and ((side == 1 and c[j] >= mv) or (side == -1 and c[j] <= mv)):
                return j, c[j], "ma_revert"
        sl = updated_stop(side, sl, entry, ext, atr_v, be_trigger, trail_k, exit_mode)
    return jmax, c[jmax], "time_stop"


def trade_cost(cfg):
    fm = cfg.get("fill_model", "taker")
    if fm == "maker":
        return cfg.get("maker_fee", 0.0002) + cfg["taker_fee"] + cfg["slippage"]
    return 2 * cfg["taker_fee"] + 2 * cfg["slippage"]


def net_return(side, e_idx, x_idx, entry, x_px, ot, ct, cost, fund_lookup):
    gross = (x_px - entry) / entry if side == 1 else (entry - x_px) / entry
    fund = 0.0
    if fund_lookup is not None:
        fr = fund_lookup(int(ot[e_idx]), int(ct[x_idx]))
        fund = -fr if side == 1 else fr
    return gross - cost + fund


def backtest(df, long_sig, short_sig, atr_arr, exitp, cfg, fund_lookup, with_times=False):
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    ot = df["open_time"].values
    ct = df["close_time"].values
    ls = np.asarray(long_sig, dtype=bool)
    ss = np.asarray(short_sig, dtype=bool)
    n = len(df)
    cost = trade_cost(cfg)
    am = exitp["atr_mult"]
    rr = exitp["rr"]
    mh = cfg["max_hold_bars"]
    em = exitp["exit_mode"]
    bt = exitp["be_trigger"]
    tk = exitp["trail_k"]
    ma_arr = None
    if em == "ma_revert":
        from qr_data import sma, ema
        _mlen = int(exitp.get("ma_len", 20)); _mkind = str(exitp.get("ma_kind", "sma"))
        _ma = ema(df["close"], _mlen) if _mkind == "ema" else sma(df["close"], _mlen)
        ma_arr = np.asarray(_ma.values, dtype=float)
    dz = cfg.get("dead_zone_calendar")
    if dz not in (None, "", "us_weekend"):
        raise ValueError("dead_zone_calendar: unknown value %r (supported: 'us_weekend'); "
                         "refusing to run with unvalidated dead-zone semantics" % (dz,))
    dead_c = weekend_dead_mask(ct) if dz else None
    dead_o = weekend_dead_mask(ot) if dz else None
    out = []
    i = 0
    while i < n - 1:
        side = 1 if ls[i] else (-1 if ss[i] else 0)
        if side == 0:
            i += 1
            continue
        a = atr_arr[i]
        if not np.isfinite(a) or a <= 0:
            i += 1
            continue
        e_idx = i + 1
        if dead_o is not None and dead_o[e_idx]:
            i += 1
            continue
        if cfg.get("fill_model", "taker") == "maker":
            limit = c[i]
            if side == 1:
                if l[e_idx] <= limit:
                    entry = limit
                else:
                    i = e_idx; continue
            else:
                if h[e_idx] >= limit:
                    entry = limit
                else:
                    i = e_idx; continue
        else:
            entry = o[e_idx]
        x_idx, x_px, reason = simulate_exit(side, e_idx, entry, a, h, l, c, o, n,
                                            am, rr, mh, em, bt, tk, ma_arr, dead_c)
        net = net_return(side, e_idx, x_idx, entry, x_px, ot, ct, cost, fund_lookup)
        if with_times:
            out.append(dict(entry_time=int(ot[e_idx]), exit_time=int(ct[x_idx]),
                            side=side, net=net, reason=reason,
                            entry_px=float(entry), exit_px=float(x_px)))
        else:
            out.append(net)
        i = x_idx + 1
    return out


def size_qty(equity, entry, sl, risk_pct, step, min_qty, min_notional, leverage):
    dist = abs(entry - sl)
    if dist <= 0 or entry <= 0 or step <= 0:
        return 0.0, "bad_input"
    raw = (equity * risk_pct) / dist
    q = math.floor(raw / step) * step
    min_by_notional = (math.ceil((min_notional / entry) / step) * step) if min_notional > 0 else 0.0
    floor_q = max(min_qty, min_by_notional)
    if q < floor_q:
        q = floor_q
    q = round(q, 8)
    if q <= 0:
        return 0.0, "no_min_size"
    if (q * entry) / max(leverage, 1) > equity * 0.95:
        return 0.0, "insufficient_margin"
    return q, "ok"
