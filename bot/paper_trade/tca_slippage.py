# -*- coding: utf-8 -*-
import argparse, json, os, statistics, sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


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
        p90 = xs2[min(len(xs2) - 1, max(0, int(round(0.9 * (len(xs2) - 1)))))]
        rep[sym] = {"n": len(xs2), "p50_bps": round(p50, 2), "p90_bps": round(p90, 2),
                    "mean_bps": round(sum(xs2) / len(xs2), 2), "worst_bps": round(xs2[-1], 2),
                    "suggest_slippage": round(max(p90, 0.0) / 1e4, 6)}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="real")
    ap.add_argument("--fetch", action="store_true", help="另拉 userTrades 計出場腿滑價(需本機連網+唯讀簽章)")
    ap.add_argument("--days", type=int, default=30)
    a = ap.parse_args()
    log_path = os.path.join(ROOT, "logs", f"live_{a.mode}_log.jsonl")
    slips = entry_slips_from_log(log_path)
    rep = {"source_log": log_path, "n_entries": len(slips), "entry_slippage": summarize(slips)}
    if a.fetch:
        sys.path.insert(0, HERE)
        import time as _t
        from live_trader import Binance, load_creds
        key, secret, _ = load_creds()
        if not key:
            print("[tca] 無 API key(env 或 config)→ 跳過 --fetch");
        else:
            bx = Binance(key, secret)
            end = int(_t.time() * 1000); start = end - a.days * 86400000
            fills = {}
            for sym in sorted({s for s, _x, _y in slips} | set()):
                rows = bx.user_trades(sym, start, end) or []
                fills[sym] = len(rows)
            rep["exit_fills_fetched"] = fills
    outp = os.path.join(ROOT, "logs", "tca_report.json")
    tmp = outp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, outp)
    print(f"[tca] entries={rep['n_entries']} → {outp}")
    for sym, r in rep["entry_slippage"].items():
        print(f"  {sym:<14} n={r['n']:<4} p50={r['p50_bps']:+.1f}bps p90={r['p90_bps']:+.1f}bps → suggest slippage={r['suggest_slippage']}")
    print("[tca] 注意:CONFIG.slippage 變更=研究成本模型變更(G1),請人工檢視後自行套用。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
