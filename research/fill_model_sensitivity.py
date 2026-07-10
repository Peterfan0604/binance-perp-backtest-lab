# -*- coding: utf-8 -*-
import sys, os, json, math
sys.stdout.reconfigure(encoding="utf-8", errors="replace") if hasattr(sys.stdout, "reconfigure") else None
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import qr_core as C, qr_strategies as S, qr_data as D
import monitor_lanes as ML


def _signals(df, sp):
    fn = S.STRATEGIES[sp["strategy"]]["fn"]
    ls, ss = fn(df, **C.split_entry_params(fn, dict(sp.get("params", {}))))
    if sp["side"] == "long":
        ss = ss & False
    elif sp["side"] == "short":
        ls = ls & False
    return ls, ss


def run_lane(sp, fill_model):
    df, fl = ML.lane_data(sp)
    if df is None:
        return None
    ls, ss = _signals(df, sp)
    atr = D.atr(df, 14).values
    ep = dict(atr_mult=float(sp["atr_mult"]), rr=float(sp["rr"]), exit_mode=sp["exit_mode"],
              be_trigger=float(sp["be_trigger"]), trail_k=float(sp["trail_k"]))
    cfg = dict(ML.CFG); cfg["fill_model"] = fill_model
    return C.backtest(df, ls, ss, atr, ep, cfg, fl, with_times=True)


def _ev(recs):
    nets = [r["net"] for r in recs]
    n = len(nets)
    return (float(np.mean(nets)) if n else 0.0), (float(np.sum(nets)) if n else 0.0), n


def analyze(sp):
    rt = run_lane(sp, "taker")
    if rt is None:
        return dict(id=sp["id"], status="data_unavailable")
    rm = run_lane(sp, "maker")
    ev_t, tot_t, n_t = _ev(rt)
    ev_m, tot_m, n_m = _ev(rm)
    fill = (n_m / n_t) if n_t else float("nan")
    flags = []
    if ev_t > 0 and ev_m <= 0:
        flags.append("FRAGILE")
    if n_t and fill < 0.60:
        flags.append("LOW-FILL")
    if ev_t > 0 and np.isfinite(fill) and ev_m > 0 and ev_m < 0.5 * ev_t:
        flags.append("EV-HALVED")
    return dict(id=sp["id"], status="ok", n_taker=n_t, n_maker=n_m, fill_rate=fill,
                ev_taker=ev_t, ev_maker=ev_m, tot_taker=tot_t, tot_maker=tot_m,
                d_ev=ev_m - ev_t, flags=flags)


def run_report(champion_path=None):
    champion_path = champion_path or os.path.join(HERE, "research_out", "stock_portfolio.json")
    lanes = json.load(open(champion_path, encoding="utf-8"))["portfolio"]
    return [analyze(sp) for sp in lanes]


def _selftest():
    import pandas as pd
    n = 120
    close = np.full(n, 100.0); openp = np.full(n, 100.0)
    high = np.full(n, 100.5); low = np.full(n, 99.5)
    sig_idx = [20, 50, 80]
    openp[21] = 102.0; low[21] = 101.0; high[21] = 103.0; close[21] = 102.5
    for e in (51, 81):
        openp[e] = 100.0; low[e] = 99.0; high[e] = 101.0; close[e] = 100.2
    ot = (np.arange(n) * 3600000 + 1_700_000_000_000).astype("int64"); ct = ot + 3599999
    df = pd.DataFrame(dict(open_time=ot, open=openp, high=high, low=low, close=close,
                           volume=1.0, funding=np.nan, close_time=ct))
    ls = np.zeros(n, bool); ss = np.zeros(n, bool)
    for k in sig_idx:
        ls[k] = True
    atr = D.atr(df, 14).values
    ep = dict(atr_mult=2.0, rr=2.0, exit_mode="fixed", be_trigger=0.0, trail_k=0.0)
    cfg_t = dict(ML.CFG); cfg_t["fill_model"] = "taker"; cfg_t["max_hold_bars"] = 10
    cfg_m = dict(cfg_t); cfg_m["fill_model"] = "maker"
    rt = C.backtest(df, ls, ss, atr, ep, cfg_t, None, with_times=True)
    rm1 = C.backtest(df, ls, ss, atr, ep, cfg_m, None, with_times=True)
    rm2 = C.backtest(df, ls, ss, atr, ep, cfg_m, None, with_times=True)
    checks = [
        ("taker fills all 3 signals", len(rt) == 3),
        ("maker misses the gap-up entry (n_maker==2)", len(rm1) == 2),
        ("n_maker<n_taker (post-only miss captured)", len(rm1) < len(rt)),
        ("fill_rate in [0,1]", 0.0 <= len(rm1) / max(len(rt), 1) <= 1.0),
        ("maker deterministic run1==run2", [r["net"] for r in rm1] == [r["net"] for r in rm2]),
    ]
    passed = sum(1 for _, ok in checks if ok)
    print("fill_model_sensitivity selftest: %d/%d 通過" % (passed, len(checks)))
    for name, ok in checks:
        print("  [%s] %s" % ("OK" if ok else "XX", name))
    return 0 if passed == len(checks) else 1


def main():
    argv = sys.argv[1:]
    if "--selftest" in argv:
        return _selftest()
    quiet = "--quiet" in argv
    rows = run_report()
    ok = [r for r in rows if r.get("status") == "ok"]
    print("=" * 96)
    print("Fill-model sensitivity (taker vs maker post-only) — read-only, no orders. G1-5 step1.")
    print("=" * 96)
    print(f"{'lane':27s}{'n_tk':>5}{'n_mk':>5}{'fill%':>6}{'ev_tk%':>8}{'ev_mk%':>8}{'dEV%':>8}  flags")
    print("-" * 96)
    for r in rows:
        if r.get("status") != "ok":
            print(f"{r['id']:27s}  [{r.get('status')}]"); continue
        print(f"{r['id']:27s}{r['n_taker']:>5}{r['n_maker']:>5}{r['fill_rate']*100:>6.0f}"
              f"{r['ev_taker']*100:>8.3f}{r['ev_maker']*100:>8.3f}{r['d_ev']*100:>8.3f}  {','.join(r['flags'])}")
    frag = [r['id'] for r in ok if 'FRAGILE' in r['flags']]
    lowf = [r['id'] for r in ok if 'LOW-FILL' in r['flags']]
    if ok:
        mean_fill = float(np.mean([r['fill_rate'] for r in ok]))
        print("-" * 96)
        print(f"lanes={len(ok)}  mean fill_rate={mean_fill*100:.0f}%  FRAGILE={len(frag)} {frag}  LOW-FILL={len(lowf)} {lowf}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
