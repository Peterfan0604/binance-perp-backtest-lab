# -*- coding: utf-8 -*-
import argparse, json, os, statistics, sys
from datetime import datetime, timezone
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

TAKER = 0.0005
DEFAULT_SLIP = 0.0002
MIN_N = 6
STOP_PROX = 0.05
EXIT_REASONS = {"bracket", "bracket_event"}


def entry_slips_from_log(log_path):
    out = []
    if not os.path.exists(log_path):
        return out
    for line in open(log_path, encoding="utf-8"):
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("type") == "open" and o.get("intended_entry") and o.get("entry"):
            it, en, d = float(o["intended_entry"]), float(o["entry"]), int(o.get("dir", 1))
            if it > 0:
                out.append((o.get("symbol"), (en - it) / it * d, o.get("ts")))
    return out


def summarize(slips):
    by = {}
    for sym, s, _ts in slips:
        by.setdefault(sym, []).append(s * 1e4)
    rep = {}
    for sym, xs in sorted(by.items()):
        xs2 = sorted(xs)
        p50 = statistics.median(xs2)
        med_abs = statistics.median(sorted(abs(x) for x in xs2))
        p90 = xs2[min(len(xs2) - 1, max(0, int(round(0.9 * (len(xs2) - 1)))))]
        rep[sym] = {"n": len(xs2), "mean_bps": round(sum(xs2) / len(xs2), 2),
                    "p50_bps": round(p50, 2), "med_abs_bps": round(med_abs, 2),
                    "p90_bps": round(p90, 2), "worst_bps": round(xs2[-1], 2)}
    return rep


def pair_exits_from_log(log_path):
    pairs, cur_open, cur_sl = [], {}, {}
    if not os.path.exists(log_path):
        return pairs
    for line in open(log_path, encoding="utf-8"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        t, lane = e.get("type"), e.get("lane")
        if t == "open" and e.get("entry") and e.get("qty"):
            cur_open[lane] = e
            cur_sl[lane] = float(e["sl"]) if e.get("sl") else None
        elif t == "trail" and lane in cur_sl and e.get("new_sl"):
            cur_sl[lane] = float(e["new_sl"])
        elif t == "close" and lane in cur_open:
            o = cur_open.pop(lane)
            sl = cur_sl.pop(lane, None)
            if not e.get("pnl_actual") or not sl:
                continue
            try:
                _d = int(o["dir"])
                pairs.append(dict(
                    symbol=o.get("symbol"), lane=lane, reason=e.get("reason"),
                    dir=_d, entry=float(o["entry"]), qty=float(o["qty"]),
                    sl=sl, tp=(float(o["tp"]) if o.get("tp") else None),
                    pnl=float(e.get("pnl", 0.0)), funding=float(e.get("funding", 0.0) or 0.0),
                    ps=("LONG" if _d == 1 else "SHORT"),
                    ts_open=o.get("ts"), ts_close=e.get("ts")))
            except (TypeError, ValueError, KeyError):
                continue
    return pairs


def exit_estimates(pairs, taker=TAKER):
    out = []
    for p in pairs:
        if p["reason"] not in EXIT_REASONS or p["qty"] <= 0 or not p["sl"]:
            continue
        d, entry, qty = p["dir"], p["entry"], p["qty"]
        implied = entry + d * (p["pnl"] - p["funding"]) / qty
        comm = taker * (entry + implied) * qty
        actual = implied + d * comm / qty
        d_sl = abs(actual - p["sl"])
        d_tp = abs(actual - p["tp"]) if p["tp"] else float("inf")
        if d_sl > d_tp:
            continue
        if p["sl"] <= 0 or d_sl / p["sl"] > STOP_PROX:
            continue
        out.append((p["symbol"], d * (p["sl"] - actual) / p["sl"], p["reason"]))
    return out


def summarize_exits(ests):
    by = {}
    for sym, s, _r in ests:
        by.setdefault(sym, []).append(s * 1e4)
    rep = {}
    for sym, xs in sorted(by.items()):
        xs2 = sorted(xs)
        p90 = xs2[min(len(xs2) - 1, max(0, int(round(0.9 * (len(xs2) - 1)))))]
        rep[sym] = {"n": len(xs2), "mean_bps": round(sum(xs2) / len(xs2), 2),
                    "p50_bps": round(statistics.median(xs2), 2),
                    "p90_bps": round(p90, 2), "worst_bps": round(xs2[-1], 2)}
    return rep


def _parse_ts_ms(ts):
    try:
        return int(datetime.fromisoformat(str(ts)).timestamp() * 1000)
    except Exception:
        return None


FETCH_CHUNK_MS = 6 * 86_400_000


def _fetch_trades_chunked(bx, sym, t0, t1):
    rows, trunc = [], 0
    cur = int(t0)
    while cur <= t1:
        hi = min(cur + FETCH_CHUNK_MS - 1, int(t1))
        part = bx.user_trades(sym, cur, hi) or []
        if len(part) >= 1000:
            trunc += 1
        rows.extend(part)
        cur = hi + 1
    return rows, trunc


def refine_with_fills(pairs, bx, pad_ms=300_000):
    ests, n_ref, n_trunc = [], 0, 0
    by_sym = {}
    for p in pairs:
        by_sym.setdefault(p["symbol"], []).append(p)
    for sym, plist in sorted(by_sym.items()):
        t0 = min((_parse_ts_ms(p["ts_open"]) or 0) for p in plist)
        t1 = max((_parse_ts_ms(p["ts_close"]) or 0) for p in plist) + pad_ms
        rows, _tr = _fetch_trades_chunked(bx, sym, t0, t1)
        n_trunc += _tr
        for p in plist:
            if p["reason"] not in EXIT_REASONS or not p["sl"]:
                continue
            o_ms, c_ms = _parse_ts_ms(p["ts_open"]), _parse_ts_ms(p["ts_close"])
            if not o_ms or not c_ms:
                continue
            fills = [r for r in rows
                     if o_ms <= int(r.get("time", 0)) <= c_ms + pad_ms
                     and abs(float(r.get("realizedPnl", 0) or 0)) > 1e-12
                     and (not p.get("ps") or r.get("positionSide") in (p.get("ps"), "BOTH"))]
            q = sum(float(r.get("qty", 0)) for r in fills)
            if q <= 0:
                continue
            if abs(q - p["qty"]) > 0.02 * max(p["qty"], 1e-12):
                continue
            vwap = sum(float(r["price"]) * float(r["qty"]) for r in fills) / q
            d_sl = abs(vwap - p["sl"])
            d_tp = abs(vwap - p["tp"]) if p["tp"] else float("inf")
            if d_sl > d_tp or (p["sl"] > 0 and d_sl / p["sl"] > STOP_PROX):
                continue
            ests.append((sym, p["dir"] * (p["sl"] - vwap) / p["sl"], p["reason"] + "+fills"))
            n_ref += 1
    return ests, n_ref, n_trunc


def _leg_cost_bps(rep, sym):
    r = rep.get(sym)
    if not r or r["n"] < MIN_N:
        return None
    return max(r["p50_bps"], 0.0)


def build_cost_table(entry_rep, exit_rep, source_log):
    dflt = DEFAULT_SLIP * 1e4
    symbols = {}
    for sym in sorted(set(entry_rep) | set(exit_rep)):
        a = _leg_cost_bps(entry_rep, sym)
        b = _leg_cost_bps(exit_rep, sym)
        if a is None and b is None:
            continue
        per_side = max(dflt, ((a if a is not None else dflt) + (b if b is not None else dflt)) / 2)
        if per_side <= dflt:
            continue
        p90s = [rep[sym]["p90_bps"] for rep in (entry_rep, exit_rep)
                if sym in rep and rep[sym].get("n", 0) >= MIN_N]
        symbols[sym] = {"slippage": round(per_side / 1e4, 6),
                        "stress_slippage": round(max(p90s + [dflt]) / 1e4, 6),
                        "entry_leg_bps": a, "exit_leg_bps": b,
                        "n_entry": entry_rep.get(sym, {}).get("n", 0),
                        "n_exit": exit_rep.get(sym, {}).get("n", 0)}
    return {"_meta": {
                "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source_log": source_log,
                "method": "per-side = max(DEFAULT, (entry p50⁺ + exit p50⁺)/2); 每腿 n>=%d,缺腿以 DEFAULT 補" % MIN_N,
                "default_slippage": DEFAULT_SLIP,
                "note": "p50(位置)非 med|x|/p90(尺度)——波動不是成本;p90 僅供 cost stress。"
                        "qr_engine.run_live 消費;缺檔=行為不變。"},
            "symbols": symbols}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="real")
    ap.add_argument("--fetch", action="store_true", help="另拉 userTrades 以實際成交價精算出場腿(需本機連網+唯讀簽章)")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--export-table", action="store_true", help="輸出 research_out/tca_cost_table.json 供研究端 per-symbol 成本")
    a = ap.parse_args()
    log_path = os.path.join(ROOT, "logs", f"live_{a.mode}_log.jsonl")

    slips = entry_slips_from_log(log_path)
    entry_rep = summarize(slips)
    pairs = pair_exits_from_log(log_path)
    ests = exit_estimates(pairs)
    exit_rep = summarize_exits(ests)
    rep = {"source_log": log_path, "n_entries": len(slips),
           "entry_slippage": entry_rep,
           "n_exit_paired": len(pairs), "n_exit_stop_classified": len(ests),
           "exit_slippage_estimate": exit_rep,
           "exit_note": "離線估計:由 pnl 反推+手續費假設 TAKER=%g;--fetch 可精算" % TAKER}

    if a.fetch:
        sys.path.insert(0, HERE)
        from live_trader import Binance, load_creds
        key, secret, _ = load_creds()
        if not key:
            print("[tca] 無 API key(env 或 config)→ 跳過 --fetch")
        else:
            ests_f, n_ref, n_trunc = refine_with_fills(pairs, Binance(key, secret))
            rep["exit_slippage_fills"] = summarize_exits(ests_f)
            rep["n_exit_refined"] = n_ref
            rep["n_fetch_truncated_chunks"] = n_trunc

    outp = os.path.join(ROOT, "logs", "tca_report.json")
    tmp = outp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, outp)

    print(f"[tca] entries={rep['n_entries']} exit_paired={rep['n_exit_paired']} "
          f"stop_classified={rep['n_exit_stop_classified']} → {outp}")
    print("── 進場腿(正=不利) ──")
    for sym, r in entry_rep.items():
        print(f"  {sym:<12} n={r['n']:<4} mean={r['mean_bps']:+7.2f} p50={r['p50_bps']:+7.2f} "
              f"p90={r['p90_bps']:+7.1f} worst={r['worst_bps']:+8.1f} bps")
    print("── 出場腿·停損(離線估計;正=比觸發價差) ──")
    for sym, r in exit_rep.items():
        print(f"  {sym:<12} n={r['n']:<4} mean={r['mean_bps']:+7.1f} p50={r['p50_bps']:+7.1f} "
              f"p90={r['p90_bps']:+8.1f} worst={r['worst_bps']:+9.1f} bps")
    exit_for_table = dict(exit_rep)
    _fills_rep = rep.get("exit_slippage_fills") or {}
    _n_replaced = 0
    for _sym, _r in _fills_rep.items():
        if _r.get("n", 0) >= MIN_N:
            exit_for_table[_sym] = _r
            _n_replaced += 1
    if _n_replaced:
        print(f"── 出場腿:{_n_replaced} symbol 以 --fetch 實際成交 VWAP 取代 B 層反推(n>=%d)──" % MIN_N)
    table = build_cost_table(entry_rep, exit_for_table, log_path)
    print("── per-symbol 建議(僅高於預設者;per-side=兩腿 p50⁺ 平均) ──")
    for sym, r in table["symbols"].items():
        print(f"  {sym:<12} suggest={r['slippage']}({r['slippage']*1e4:.1f}bps) "
              f"stress={r['stress_slippage']} [entry {r['entry_leg_bps']} / exit {r['exit_leg_bps']} bps]")

    if a.export_table:
        sys.path.insert(0, HERE)
        import research_path
        tpath = research_path.research_file("research_out", "tca_cost_table.json")
        ttmp = tpath + ".tmp"
        with open(ttmp, "w", encoding="utf-8") as f:
            json.dump(table, f, ensure_ascii=False, indent=1)
            f.flush(); os.fsync(f.fileno())
        os.replace(ttmp, tpath)
        print(f"[tca] per-symbol 成本表({len(table['symbols'])} symbols)→ {tpath}")

    print("[tca] 注意:CONFIG.slippage / 成本表變更=研究成本模型變更(G1),請人工檢視後自行套用。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
