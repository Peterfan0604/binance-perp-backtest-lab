# -*- coding: utf-8 -*-
import os, json, math, sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import numpy as np, pandas as pd
import qr_core as C, qr_strategies as S, qr_data as D
try:
    from qr_engine import make_fund_lookup as _mfl, metrics as _eng_metrics
except Exception:
    _mfl = None; _eng_metrics = None
try:
    from qr_dataqa import find_kline_cache as _find_kl, find_funding_cache as _find_fd
except Exception:
    import glob as _glob, re as _re
    def _dn(p):
        m = _re.search(r"_(\d+)d\.csv$", p); return int(m.group(1)) if m else 0
    def _find_kl(cd, s, tf):
        c = _glob.glob(os.path.join(cd, f"kl_{s}_{tf}_*d.csv")); return max(c, key=_dn) if c else None
    def _find_fd(cd, s):
        c = _glob.glob(os.path.join(cd, f"fund_{s}_*d.csv")); return max(c, key=_dn) if c else None
try:
    import qr_stats as _QS
except Exception:
    _QS = None
try:
    import qr_registry as _REG
except Exception:
    _REG = None

CFG = dict(D.CONFIG); CFG.update(taker_fee=0.0005, slippage=0.0002, use_funding=True, max_hold_bars=48, train_frac=0.6)
CACHE = D.CONFIG.get("cache_dir", "data_cache")
try:
    import qr_engine as _QE
    _SLIP = _QE._load_slippage_table(CFG)
except Exception:
    _SLIP = {}


def lane_cfg(sp):
    cfg = dict(CFG)
    s = _SLIP.get(sp.get("symbol"))
    if s:
        cfg["slippage"] = s
    if sp.get("max_hold_bars") is not None:
        cfg["max_hold_bars"] = int(sp["max_hold_bars"])
    if sp.get("dead_zone_calendar"):
        cfg["dead_zone_calendar"] = str(sp["dead_zone_calendar"])
    return cfg
N_UNIV_FLOOR = 600
N_UNIV = max(1, len(D.CONFIG.get("symbols", [])) * len(D.CONFIG.get("intervals", [])), N_UNIV_FLOOR)


def lane_n_univ(sp):
    try:
        v = int((sp.get("oos") or {}).get("n_univ") or 0)
    except (TypeError, ValueError):
        v = 0
    return v if v >= 1 else N_UNIV
PRIM = {"rsi2": "rsi_buy", "donchian": "dc_n", "funding_trend": "fund_thr", "roc_mom": "roc_thr",
        "ema_cross": "slow", "bbands": "bb_k", "supertrend": "st_mult", "squeeze": "sq_look",
        "wick_rsi": "rsi_max", "funding_fade": "fund_thr"}
N_NULL = 200
NULL_SEED = 20260629
MIN_NULL_TRADES = 10

def make_fund_lookup(t, r):
    if _mfl is not None: return _mfl(t, r)
    if t is None or len(t) == 0: return None
    ft = np.asarray(t, "int64"); fr = np.asarray(r, float); o = np.argsort(ft); ft, fr = ft[o], fr[o]
    cs = np.concatenate([[0.0], np.cumsum(fr)])
    return lambda a, b: float(cs[np.searchsorted(ft, b, "right")] - cs[np.searchsorted(ft, a, "right")])

def metrics(rets):
    r = np.asarray(rets, float); n = len(r)
    if n == 0: return dict(n=0, wr=0, ev=0, sd=0, total=0, tstat=0, maxdd=0, sharpe=0)
    wins = r[r > 0]; ev = float(r.mean()); sd = float(r.std(ddof=1)) if n > 1 else 0.0
    eq = np.concatenate([[0.0], np.cumsum(r)]); mdd = float((np.maximum.accumulate(eq) - eq).max())
    return dict(n=n, wr=len(wins) / n, ev=ev, sd=sd, total=float(r.sum()),
                tstat=(ev / (sd / math.sqrt(n))) if sd > 0 else 0.0, maxdd=mdd,
                sharpe=(ev / sd) if sd > 0 else 0.0)

def _load_csv(path, tcol):
    if not os.path.exists(path): return None
    try:
        d = pd.read_csv(path); t = pd.to_numeric(d[tcol], errors="coerce")
        if t.isna().any() or not t.is_monotonic_increasing or t.iloc[-1] < 1.5e12: return None
        return d
    except Exception: return None

def lane_data(sp):
    klp = _find_kl(CACHE, sp["symbol"], sp["timeframe"])
    kl = _load_csv(klp, "open_time") if klp else None
    if kl is None: return None, None
    for c in ["open", "high", "low", "close", "volume"]: kl[c] = kl[c].astype(float)
    kl["open_time"] = kl["open_time"].astype("int64"); kl["close_time"] = kl["close_time"].astype("int64")
    kl = kl.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    fdp = _find_fd(CACHE, sp["symbol"])
    fd = _load_csv(fdp, "fundingTime") if fdp else None
    if fd is not None:
        ft = fd["fundingTime"].values.astype("int64"); fr = fd["fundingRate"].values.astype(float)
    else:
        ft = fr = None
    df = D.attach_funding_oi(kl, ft, fr, None)
    return df, make_fund_lookup(ft, fr)

def backtest_lane(df, sp, fl):
    fn = S.STRATEGIES[sp["strategy"]]["fn"]
    ls, ss = fn(df, **C.split_entry_params(fn, dict(sp.get("params", {}))))
    if sp["side"] == "long": ss = ss & False
    elif sp["side"] == "short": ls = ls & False
    atr = D.atr(df, 14).values
    ep = dict(atr_mult=float(sp["atr_mult"]), rr=float(sp["rr"]), exit_mode=sp["exit_mode"],
              be_trigger=float(sp["be_trigger"]), trail_k=float(sp["trail_k"]))
    return C.backtest(df, ls, ss, atr, ep, lane_cfg(sp), fl, with_times=True)

def null_dist_for_lane(df, sp, fl, k=N_NULL, lane_index=0):
    fn = S.STRATEGIES[sp["strategy"]]["fn"]
    ls, ss = fn(df, **C.split_entry_params(fn, dict(sp.get("params", {}))))
    ls = np.asarray(ls, bool).copy(); ss = np.asarray(ss, bool).copy()
    if sp["side"] == "long": ss[:] = False
    elif sp["side"] == "short": ls[:] = False
    atr = D.atr(df, 14).values
    ep = dict(atr_mult=float(sp["atr_mult"]), rr=float(sp["rr"]), exit_mode=sp["exit_mode"],
              be_trigger=float(sp["be_trigger"]), trail_k=float(sp["trail_k"]))
    n = len(df)
    rng = np.random.default_rng([NULL_SEED, int(lane_index)])
    totals = np.empty(int(k)); evs = np.empty(int(k))
    cfgL = lane_cfg(sp)
    for j in range(int(k)):
        off = int(rng.integers(1, n)) if n > 1 else 0
        nets = C.backtest(df, np.roll(ls, off), np.roll(ss, off), atr, ep, cfgL, fl)
        if nets:
            arr = np.asarray(nets, float); totals[j] = arr.sum(); evs[j] = arr.mean()
        else:
            totals[j] = 0.0; evs[j] = 0.0
    return totals, evs

_BTC_CACHE = {}
def _btc_series(tf):
    if tf in _BTC_CACHE:
        return _BTC_CACHE[tf]
    p = _find_kl(CACHE, "BTCUSDT", tf)
    s = None
    if p and os.path.exists(p):
        try:
            d = pd.read_csv(p, usecols=["open_time", "open", "close_time", "close"])
            ot = d["open_time"].values.astype("int64")
            if ot.size >= 2 and np.all(np.diff(ot) > 0):
                s = (ot, d["open"].values.astype(float),
                     d["close_time"].values.astype("int64"), d["close"].values.astype(float))
        except Exception:
            s = None
    _BTC_CACHE[tf] = s
    return s

def btc_signed_returns(recs, tf):
    s = _btc_series(tf)
    if s is None:
        return None, 0
    ot, op, ct, cl = s
    out = np.full(len(recs), np.nan)
    nm = 0
    for i, r in enumerate(recs):
        ie = int(np.searchsorted(ot, r["entry_time"]))
        ix = int(np.searchsorted(ct, r["exit_time"]))
        if ie < ot.size and ot[ie] == r["entry_time"] and ix < ct.size and ct[ix] == r["exit_time"]:
            be = op[ie]; bx = cl[ix]
            if be > 0 and np.isfinite(be) and np.isfinite(bx):
                out[i] = r["side"] * (bx - be) / be
                nm += 1
    return out, nm

def grid_n(strat):
    n = 1
    for v in S.STRATEGIES[strat]["grid"].values(): n *= len(v)
    return n

LEDGER_COLS = ["entry_time", "exit_time", "side", "entry_px", "exit_px",
               "gross", "fee", "funding", "net", "mfe", "mae", "hold_bars", "reason"]

def _write_ledger_csv(base, lane_id, rows):
    d = os.path.join(base, "research_out", "ledger"); os.makedirs(d, exist_ok=True)
    D._atomic_to_csv(pd.DataFrame(rows, columns=LEDGER_COLS), os.path.join(d, f"{lane_id}.csv"))
    return os.path.join("research_out", "ledger", f"{lane_id}.csv")

def _atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as _f:
        json.dump(obj, _f, ensure_ascii=False, indent=1, default=float)
        _f.flush()
        os.fsync(_f.fileno())
    os.replace(tmp, path)


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    champ = json.load(open(os.path.join(base, "research_out", "stock_portfolio.json"), encoding="utf-8"))
    lanes = champ["portfolio"]; rep = []; alerts = []; agg_risk = 0.0; btc_unavail_tfs = set()
    print("=" * 118)
    print("Champion lane monitor — recomputed on cached data w/ taker+slippage+8h funding (CI-2). ALERT-ONLY, no orders.")
    print("=" * 118)
    hdr = f"{'lane':27s}{'n':>5}{'wr%':>6}{'ev%':>8}{'tot%':>7}{'mdd%':>6}{'shrp':>6}{'rec90ev%':>9}{'fundPnL%':>9}{'turn‰':>7}{'lev~':>6}{'t':>5}{'t**':>6} {'verdict':>9}"
    print(hdr); print("-" * 118)
    for lane_idx, sp in enumerate(lanes):
        agg_risk += float(sp.get("risk_pct", 0))
        df, fl = lane_data(sp)
        if df is None:
            print(f"{sp['id']:27s}  [cache missing/corrupt — skipped]"); alerts.append(f"DATA: {sp['id']} cache unavailable/corrupt — re-fetch & re-run")
            rep.append(dict(id=sp['id'], status="data_unavailable")); continue
        cfgL = lane_cfg(sp)
        recs = backtest_lane(df, sp, fl); recs_g = backtest_lane(df, sp, None)
        nets = [r["net"] for r in recs]; nets_g = [r["net"] for r in recs_g]; sides = [r["side"] for r in recs]; m = metrics(nets)
        tmax = df["open_time"].iloc[-1]; t90 = tmax - 90 * 86400000
        rec90 = metrics([r["net"] for r in recs if r["entry_time"] >= t90])
        fund_pnl = sum(nets) - sum(nets_g)
        turn = m["n"] / len(df) * 1000
        atr = D.atr(df, 14).values
        med_stop = float(np.nanmedian(sp["atr_mult"] * atr / df["close"].values))
        lev = (sp["risk_pct"] / med_stop) if med_stop > 0 else float("nan")
        t = sp["oos"]["tstat"]; tuniv = math.sqrt(2 * math.log(grid_n(sp["strategy"]) * lane_n_univ(sp)))
        verdict = "PASS" if t > tuniv else "n.s."
        boot = _QS.bootstrap_ci(nets) if _QS is not None else None
        decomp = _QS.pnl_decomposition(nets, nets_g, C.trade_cost(cfgL)) if _QS is not None else None
        bh = _QS.buy_hold_return(df["close"].values) if _QS is not None else None
        cstress = _QS.cost_stress(nets, C.trade_cost(cfgL)) if _QS is not None else None
        be = _QS.breakeven_cost_mult(nets, C.trade_cost(cfgL)) if _QS is not None else None
        lss = _QS.long_short_split(nets, sides) if _QS is not None else None
        sess = _QS.session_split(nets, [r["entry_time"] for r in recs]) if _QS is not None else None
        annp = _QS.annualized_performance(nets, [r["exit_time"] for r in recs]) if _QS is not None else None
        ledg = ledg_sum = None
        if _QS is not None and hasattr(_QS, "trade_ledger"):
            ledg = _QS.trade_ledger(recs, recs_g, df["open"].values, df["high"].values, df["low"].values,
                                    df["close"].values, df["open_time"].values, df["close_time"].values,
                                    C.trade_cost(cfgL), CFG.get("fill_model", "taker"))
            ledg_sum = _QS.ledger_summary(ledg)
            _write_ledger_csv(base, sp["id"], ledg)
        bb = None
        if _QS is not None and CFG.get("monitor_btc_beta", True):
            bsig, n_bmatch = btc_signed_returns(recs, sp["timeframe"])
            if bsig is not None and n_bmatch >= 5:
                bb = _QS.btc_beta(nets, bsig); bb["n_matched"] = int(n_bmatch); bb["n_trades"] = int(len(nets))
            elif bsig is None:
                btc_unavail_tfs.add(sp["timeframe"])
        nullt = None
        if _QS is not None and m["n"] >= MIN_NULL_TRADES:
            nt_arr, ne_arr = null_dist_for_lane(df, sp, fl, N_NULL, lane_idx)
            pt = _QS.null_pvalue(m["total"], nt_arr, "upper")
            pe = _QS.null_pvalue(m["ev"], ne_arr, "upper")
            nullt = dict(n_null=int(N_NULL), seed=int(NULL_SEED),
                         total=dict(actual=m["total"], null_mean=pt["null_mean"], p_value=pt["p_value"],
                                    percentile=pt["percentile"], z=pt["z"]),
                         ev=dict(actual=m["ev"], null_mean=pe["null_mean"], p_value=pe["p_value"],
                                 percentile=pe["percentile"], z=pe["z"]))
        if m["ev"] <= 0: alerts.append(f"DEGRADE: {sp['id']} full-sample EV {m['ev']*100:+.3f}% <=0 (was OOS {sp['oos']['ev']*100:+.3f}%)")
        if rec90["n"] >= 5 and rec90["ev"] < 0: alerts.append(f"RECENT: {sp['id']} last-90d EV {rec90['ev']*100:+.3f}% negative (n={rec90['n']})")
        if m["maxdd"] > 0.20: alerts.append(f"DRAWDOWN: {sp['id']} full-sample MDD {m['maxdd']*100:.1f}% >20%")
        if lev == lev and lev > 5: alerts.append(f"LEVERAGE: {sp['id']} implied notional ~{lev:.1f}x equity at risk_pct={sp['risk_pct']} (tight stop)")
        if boot is not None and m["n"] >= 5 and not boot["ev_ci_excludes_zero"]:
            alerts.append(f"NOISE: {sp['id']} per-trade EV 95% CI [{boot['ev_lo']*100:+.3f}%, {boot['ev_hi']*100:+.3f}%] includes 0 (p(EV<=0)={boot['p_ev_le_0']:.2f}) — not distinguishable from zero")
        if decomp is not None and decomp["net"] > 0 and decomp["direction"] < 0:
            alerts.append(f"ATTRIBUTION: {sp['id']} net {decomp['net']*100:+.1f}% but DIRECTION {decomp['direction']*100:+.1f}% (<0) — profit relies on funding carry, fragile if funding flips")
        if be is not None and be["breakeven_mult"] is not None and m["ev"] > 0 and be["breakeven_mult"] < 1.5:
            alerts.append(f"FRAGILE-COST: {sp['id']} edge dies if trade cost rises to {be['breakeven_mult']:.2f}x current (breakeven {be['breakeven_cost']*100:.3f}%/trade) — thin margin vs fees/slippage")
        if lss is not None and lss["long"]["n"] >= 5 and lss["short"]["n"] >= 5 and m["total"] > 0 and (lss["long"]["total"] <= 0 or lss["short"]["total"] <= 0):
            drag = "short" if lss["short"]["total"] <= 0 else "long"; keep = "long" if drag == "short" else "short"
            alerts.append(f"DIRECTIONAL: {sp['id']} net +{m['total']*100:.1f}% but {drag}-side total {lss[drag]['total']*100:+.1f}% (<=0) — profit concentrated on {keep} side, one-directional edge")
        if nullt is not None and nullt["total"]["p_value"] > 0.05:
            alerts.append(f"NO-EDGE-VS-RANDOM: {sp['id']} total {m['total']*100:+.1f}% vs random-entry null mean {nullt['total']['null_mean']*100:+.1f}% (p={nullt['total']['p_value']:.3f}, pctile {nullt['total']['percentile']:.0f}) — entry timing not distinguishable from chance")
        if sess is not None and m["total"] > 0:
            nrn = sess["OUT"]["n"] + sess["WEEKEND"]["n"]
            if sess["rth_total"] <= 0 and nrn >= 5:
                alerts.append(f"SESSION-CONCENTRATED: {sp['id']} net +{m['total']*100:.1f}% but RTH-session total {sess['rth_total']*100:+.1f}% (<=0) — edge lives entirely in non-RTH (after-hours/weekend, no US spot anchor); gap/basis-regime dependent, elevated platform/tail risk")
            elif sess["non_rth_total"] <= 0 and sess["RTH"]["n"] >= 5:
                alerts.append(f"SESSION-CONCENTRATED: {sp['id']} net +{m['total']*100:.1f}% but non-RTH total {sess['non_rth_total']*100:+.1f}% (<=0) — profit concentrated in US regular hours; after-hours/weekend drags")
        if bb is not None and bb["n"] >= 5 and bb["strat_total"] > 0 and bb["alpha_total"] <= 0:
            alerts.append(f"BETA-DEPENDENT: {sp['id']} net +{bb['strat_total']*100:.1f}% but side-matched BTC-beta explains all of it (beta {bb['beta']:.2f}, residual alpha {bb['alpha_total']*100:+.1f}% <=0, r2 {bb['r2']:.2f}) — no idiosyncratic edge vs holding BTC in the same direction over the same windows")
        if (ledg_sum is not None and ledg_sum["n"] >= 10 and m["total"] > 0 and ledg_sum["capture"] is not None
                and ledg_sum["capture"] < 0.15 and ledg_sum["mean_mfe"] > 3 * C.trade_cost(cfgL)):
            alerts.append(f"MFE-GIVEBACK: {sp['id']} captures only {ledg_sum['capture']*100:.0f}% of mean favorable excursion (MFE {ledg_sum['mean_mfe']*100:+.2f}%/trade vs realized gross {ledg_sum['mean_gross']*100:+.2f}%, giveback {ledg_sum['giveback']*100:.2f}%/trade) — exits leave most of the favorable move on the table; exit-rule study candidate (G1, not auto-changed)")
        print(f"{sp['id']:27s}{m['n']:5d}{m['wr']*100:6.1f}{m['ev']*100:8.3f}{m['total']*100:7.1f}{m['maxdd']*100:6.1f}{m['sharpe']:6.2f}{rec90['ev']*100:9.3f}{fund_pnl*100:9.2f}{turn:7.1f}{lev:6.1f}{t:5.2f}{tuniv:6.2f} {verdict:>9}")
        rep.append(dict(id=sp['id'], full=m, recent90=rec90, fund_pnl_pct=fund_pnl*100, turnover_per1000=turn,
                        implied_leverage=(lev if lev == lev else None), t_stored=t, t_univ_threshold=tuniv,
                        significant=bool(t > tuniv),
                        bootstrap=boot, pnl_decomp=decomp, buy_hold_pct=(bh*100 if bh is not None else None),
                        cost_stress=cstress, breakeven=be, long_short=lss, null_test=nullt, session_split=sess, annualized=annp,
                        btc_beta=bb, ledger=ledg_sum, stored_oos=sp["oos"]))
    print("-" * 118)
    print(f"Aggregate portfolio heat (sum risk_pct over {len(lanes)} lanes) = {agg_risk*100:.0f}%  "
          f"[design doc 整合規劃.md §4 suggests a portfolio-level cap; per-lane 2% x{len(lanes)} stacks]")
    if agg_risk > 0.06: alerts.append(f"PORTFOLIO HEAT: aggregate risk {agg_risk*100:.0f}% across {len(lanes)} lanes — exceeds prudent cap; size by total heat, not per-lane")
    if btc_unavail_tfs:
        alerts.append(f"BTC-BETA-UNAVAILABLE: 'is-edge-real' BTC-beta defense line skipped for timeframe(s) {sorted(btc_unavail_tfs)} — BTCUSDT cache unavailable/unmatched while monitor_btc_beta=ON; re-fetch BTC klines so beta/alpha decomposition is not silently disabled (same trailing-'1' corruption class as AVGO_5m; iter30)")
    print("\n### Multiple-testing: t** = sqrt(2 ln(Ngrid*55)); ALL lanes n.s. => statistically indistinguishable from best-of-N noise.")
    print("### Parameter-neighborhood sensitivity (full-sample EV%, Champion=*):")
    for sp in lanes:
        df, fl = lane_data(sp)
        if df is None: continue
        fn = S.STRATEGIES[sp["strategy"]]["fn"]; key = PRIM.get(sp["strategy"]); grid = S.STRATEGIES[sp["strategy"]]["grid"].get(key, [])
        atr = D.atr(df, 14).values; cells = []
        for val in grid:
            p = dict(sp["params"]); p[key] = val
            ls, ss = fn(df, **C.split_entry_params(fn, p))
            if sp["side"] == "long": ss = ss & False
            elif sp["side"] == "short": ls = ls & False
            ep = dict(atr_mult=float(sp["atr_mult"]), rr=float(sp["rr"]), exit_mode=sp["exit_mode"], be_trigger=float(sp["be_trigger"]), trail_k=float(sp["trail_k"]))
            mm = metrics(C.backtest(df, ls, ss, atr, ep, lane_cfg(sp), fl))
            cells.append(f"{key}={val}{'*' if val==sp['params'].get(key) else ''}:{mm['ev']*100:+.3f}%")
        print(f"  {sp['id']:27s} " + "  ".join(cells))
    print("\n### Bootstrap 95% CI(每筆EV)/ PnL 來源分解(方向·資金費·費用,佔名目)/ Buy&Hold 基準")
    print(f"  {'lane':27s}{'n':>5}{'EV%':>8}{'EVlo%':>8}{'EVhi%':>8}{'p(EV<=0)':>10}{'dir%':>8}{'fund%':>8}{'fee%':>8}{'B&H%':>8}")
    n_excl = n_have = 0
    for r in rep:
        b = r.get("bootstrap"); d = r.get("pnl_decomp")
        if not b or not d:
            continue
        n_have += 1; n_excl += int(b["ev_ci_excludes_zero"])
        bhv = r.get("buy_hold_pct")
        print(f"  {r['id']:27s}{b['n']:5d}{b['ev']*100:8.3f}{b['ev_lo']*100:8.3f}{b['ev_hi']*100:8.3f}"
              f"{b['p_ev_le_0']:10.2f}{d['direction']*100:8.2f}{d['funding']*100:8.2f}{d['fees']*100:8.2f}"
              f"{(bhv if bhv is not None else float('nan')):8.1f}")
    print(f"  -> {n_excl}/{n_have} lane 的每筆EV 95% CI 與 0 分得開;其餘在此樣本下與雜訊無法區分 -> 不應晉升(節奏紀律)。")

    print("\n### 成本壓力(EV @ 1.0/1.5/2.0× 成本)/ break-even 成本倍率 / Long·Short 拆分")
    print(f"  {'lane':27s}{'EV@1x%':>8}{'EV@1.5x%':>9}{'EV@2x%':>8}{'BEmult':>8}{'Ln':>5}{'Ltot%':>8}{'Sn':>5}{'Stot%':>8}")
    n_cm = n_have_cs = 0
    for r in rep:
        cs = r.get("cost_stress"); be = r.get("breakeven"); ls = r.get("long_short")
        if not cs or not be or not ls:
            continue
        n_have_cs += 1
        evm = {round(c["mult"], 1): c["ev"] for c in cs}
        bem = be.get("breakeven_mult"); n_cm += int(bem is not None and bem >= 1.5)
        print(f"  {r['id']:27s}{evm.get(1.0, float('nan'))*100:8.3f}{evm.get(1.5, float('nan'))*100:9.3f}"
              f"{evm.get(2.0, float('nan'))*100:8.3f}{(bem if bem is not None else float('nan')):8.2f}"
              f"{ls['long']['n']:5d}{ls['long']['total']*100:8.1f}{ls['short']['n']:5d}{ls['short']['total']*100:8.1f}")
    print(f"  -> {n_cm}/{n_have_cs} lane 在成本漲到 1.5× 後仍維持正 EV(BEmult>=1.5);其餘對成本上升脆弱(BEmult<1.5)。")

    print(f"\n### 隨機進場 null(旋轉訊號 N={N_NULL};同出場/成本):累積報酬 vs null,p 小=與隨機分得開")
    print(f"  {'lane':27s}{'tot%':>8}{'nullmu%':>9}{'p(tot)':>8}{'pctile':>8}{'EV%':>9}{'nullEVmu%':>11}{'p(EV)':>8}")
    n_edge = n_have_n = 0
    for r in rep:
        nt = r.get("null_test")
        if not nt:
            continue
        n_have_n += 1; n_edge += int(nt["total"]["p_value"] <= 0.05)
        t = nt["total"]; e = nt["ev"]
        print(f"  {r['id']:27s}{t['actual']*100:8.1f}{t['null_mean']*100:9.2f}{t['p_value']:8.3f}{t['percentile']:8.0f}"
              f"{e['actual']*100:9.3f}{e['null_mean']*100:11.3f}{e['p_value']:8.3f}")
    print(f"  -> {n_edge}/{n_have_n} lane 的累積報酬與隨機進場 null 分得開(p<=0.05);其餘進場時點與隨機無異(無 edge 證據)。")

    print(f"\n### Session 分段(RTH 美股正常盤 09:30–16:00 ET / OUT 平日盤後隔夜 / WEEKEND 週末;依進場時點;§48)")
    print(f"  {'lane':27s}{'RTHn':>6}{'RTHtot%':>9}{'OUTn':>6}{'OUTtot%':>9}{'WEn':>5}{'WEtot%':>8}{'nonRTH%':>9}")
    n_nonrth = n_have_s = 0
    for r in rep:
        ss = r.get("session_split")
        if not ss:
            continue
        n_have_s += 1
        if ss["total_net"] > 0 and ss["rth_total"] <= 0:
            n_nonrth += 1
        print(f"  {r['id']:27s}{ss['RTH']['n']:6d}{ss['RTH']['total']*100:9.1f}{ss['OUT']['n']:6d}{ss['OUT']['total']*100:9.1f}"
              f"{ss['WEEKEND']['n']:5d}{ss['WEEKEND']['total']*100:8.1f}{ss['non_rth_total']*100:9.1f}")
    print(f"  -> {n_nonrth}/{n_have_s} lane 整體為正但 RTH(現貨錨定盤)total<=0 → edge 全靠盤後/週末無錨 regime(跳空/basis,尾部風險較高)。")

    print(f"\n### 真·年化績效(日曆日彙總;annSharpe=時間年化 vs 上表逐筆;cROI=複利 vs sum=算術和;CAGR;trades/yr;§6.7)")
    print(f"  {'lane':27s}{'n':>5}{'spanD':>7}{'tr/yr':>8}{'sumROI%':>9}{'cROI%':>9}{'CAGR%':>9}{'annSh':>7}")
    n_have_ap = 0
    for r in rep:
        ap = r.get("annualized")
        if not ap or not ap.get("n"):
            continue
        n_have_ap += 1
        cg = (ap["cagr"] * 100 if ap["cagr"] is not None else float('nan'))
        print(f"  {r['id']:27s}{ap['n']:5d}{ap['span_days']:7.0f}{ap['trades_per_year']:8.1f}"
              f"{ap['sum_roi']*100:9.1f}{ap['compound_roi']*100:9.1f}{cg:9.1f}{ap['ann_sharpe']:7.2f}")
    print(f"  -> annSharpe 為日曆時間年化(含無交易日=0),與上表逐筆 trade_sharpe 口徑不同;交易頻率越低年化越保守;cROI=複利、sum=算術和。")
    if CFG.get("monitor_btc_beta", True):
        print(f"\n### BTC-beta 分解(每筆 net 對『side×BTC 持有視窗報酬』OLS;beta=BTC 曝險, alpha=去 beta 後殘餘 edge;§30.1)")
        print(f"  {'lane':27s}{'n':>5}{'beta':>7}{'r2':>6}{'alpha%':>9}{'alpha_t':>8}{'aTot%':>8}{'bTot%':>8}{'betaSh%':>8}")
        n_alpha = n_have_b = 0
        for r in rep:
            bb = r.get("btc_beta")
            if not bb:
                continue
            n_have_b += 1
            n_alpha += int(bb["strat_total"] > 0 and bb["alpha_total"] > 0)
            print(f"  {r['id']:27s}{bb['n']:5d}{bb['beta']:7.2f}{bb['r2']:6.2f}{bb['alpha']*100:9.4f}"
                  f"{bb['alpha_t']:8.2f}{bb['alpha_total']*100:8.1f}{bb['beta_total']*100:8.1f}{bb['beta_share']*100:8.0f}")
        print(f"  -> {n_alpha}/{n_have_b} lane 去掉 side-matched BTC-beta 後累積仍為正(有殘餘 alpha);其餘獲利主要由 BTC 市場 beta 解釋(betaSh→100%)。")
    else:
        alerts.append("BTC-BETA-SKIPPED: monitor_btc_beta=False(config)— §30.1 第六道『edge 是否只是 BTC beta』防線本趟被關閉;允許關、但必須可見。開回:CONFIG.monitor_btc_beta=True")

    print(f"\n### Trade Ledger 摘要(逐筆帳本落檔於 research_out/ledger/<lane>.csv;hold=bar數,MFE/MAE=持有期極值佔名目,cap=毛利/MFE,edge=MFE/|MAE|)")
    print(f"  {'lane':27s}{'n':>5}{'avgHold':>8}{'stop':>6}{'be':>4}{'trail':>6}{'tp':>4}{'time':>5}{'MFE%':>8}{'MAE%':>8}{'cap%':>6}{'edge':>6}")
    n_have_lg = 0
    for r in rep:
        lg = r.get("ledger")
        if not lg or not lg.get("n"):
            continue
        n_have_lg += 1; rc = lg["reason_counts"]
        cap = (lg["capture"] * 100 if lg["capture"] is not None else float('nan'))
        edge = (lg["edge_ratio"] if lg["edge_ratio"] is not None else float('nan'))
        print(f"  {r['id']:27s}{lg['n']:5d}{lg['avg_hold_bars']:8.1f}{rc.get('stop',0):6d}{rc.get('breakeven',0):4d}"
              f"{rc.get('trail',0):6d}{rc.get('take_profit',0):4d}{rc.get('time_stop',0):5d}"
              f"{lg['mean_mfe']*100:8.2f}{lg['mean_mae']*100:8.2f}{cap:6.0f}{edge:6.2f}")
    print(f"  -> {n_have_lg} lane 落帳本;cap 低=反覆達到有利幅度卻在出場前吐回(出場規則研究線索,屬 G1,不自動改)。")

    print("\n### ALERTS (alert-only; action is the user's / live risk layer's, per red lines):")
    for a in alerts: print("  - " + a)
    outp = os.path.join(base, "research_out", "lane_monitor_latest.json")
    _atomic_write_json(outp, dict(generated_utc=pd.Timestamp.utcnow().isoformat(), cost_model=dict(taker=0.0005, slippage=0.0002, funding=True, per_symbol_slippage={k: v for k, v in sorted(_SLIP.items())}),
                   aggregate_heat_pct=agg_risk*100, lanes=rep, alerts=alerts))
    print(f"\nWrote {outp}")

    if _REG is not None:
        try:
            cfg_keys = ("taker_fee", "slippage", "maker_fee", "fill_model", "use_funding",
                        "max_hold_bars", "train_frac", "trail_be", "trail_k", "exit_trail",
                        "optimize_exit", "lookback_days", "cache_dir", "mr_funding_veto_thr",
                        "funding_fallback")
            cfg_snap = {k: CFG.get(k) for k in cfg_keys}
            n_recomp = sum(1 for r in rep if r.get("status") != "data_unavailable")
            btc_used = (sorted({os.path.basename(_find_kl(CACHE, "BTCUSDT", tf) or "")
                                for tf in {sp["timeframe"] for sp in lanes}} - {""})
                        if CFG.get("monitor_btc_beta", True) else [])
            n_ledger = sum(1 for r in rep if r.get("ledger"))
            man = _REG.build_manifest(
                base, config=cfg_snap, seeds=dict(bootstrap_seed=12345, null_seed=NULL_SEED),
                cache_dir=CACHE, lanes=lanes, produced=["lane_monitor_latest.json", "ledger/<lane>.csv"],
                extra=dict(monitor=dict(n_lanes=len(lanes), n_recomputed=n_recomp,
                                        aggregate_heat_pct=agg_risk * 100, n_alerts=len(alerts),
                                        n_ledger_lanes=n_ledger),
                           btc_beta_caches=btc_used))
            mp = _REG.write_manifest(os.path.join(base, "research_out", "run_manifest_latest.json"), man)
            print(f"Wrote {mp}  (experiment registry: {len(man['modules'])} modules, "
                  f"{len(man.get('data_provenance', []))} cache files fingerprinted)")
        except Exception as e:
            print(f"[warn] experiment-registry manifest skipped: {type(e).__name__}: {e}")

if __name__ == "__main__":
    main()
