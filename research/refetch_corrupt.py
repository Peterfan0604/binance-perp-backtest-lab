# -*- coding: utf-8 -*-
import os, sys, json, time
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qr_data import fetch_klines, CONFIG

CACHE = os.path.join(HERE, CONFIG.get("cache_dir", "data_cache"))
DAYS = int(CONFIG.get("lookback_days", 720))
FNAME_DAYS = 720
TARGETS = [("MUUSDT", "15m"), ("AVGOUSDT", "1h"), ("METAUSDT", "1h"),
           ("MSFTUSDT", "5m"), ("TSLAUSDT", "5m"), ("AVGOUSDT", "5m")]


def verify(path):
    if not os.path.exists(path):
        return False, "missing after fetch"
    try:
        d = pd.read_csv(path)
    except Exception as e:
        return False, f"read fail: {type(e).__name__} {e}"
    if "open_time" not in d.columns:
        return False, "no open_time column"
    t = pd.to_numeric(d["open_time"], errors="coerce")
    if bool(t.isna().any()):
        return False, "NaN/garbage row present (e.g. trailing '1')"
    if not bool(t.is_monotonic_increasing):
        return False, "open_time not monotonic increasing"
    if len(d) < 100:
        return False, f"too few rows ({len(d)})"
    if float(t.iloc[-1]) < 1.5e12:
        return False, "last timestamp too old"
    last = open(path, encoding="utf-8").read().splitlines()[-1].split(",")
    if len(last) < 7:
        return False, f"malformed last line ({len(last)} cols): {last}"
    return True, f"{len(d)} rows, last_ts={int(t.iloc[-1])}"


def main():
    os.makedirs(CACHE, exist_ok=True)
    print("=" * 72)
    print("Re-fetch 6 corrupt K-line caches + verify (needs Binance network).")
    print("cache_dir =", CACHE)
    print("=" * 72)
    results = []
    for sym, itv in TARGETS:
        path = os.path.join(CACHE, f"kl_{sym}_{itv}_{FNAME_DAYS}d.csv")
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception as e:
                print(f"  [warn] cannot remove old {path}: {e}")
        print(f"\n--- fetching {sym} {itv} (~{DAYS}d) ---")
        t0 = time.time()
        try:
            fetch_klines(sym, itv, FNAME_DAYS, CACHE)
            ok, msg = verify(path)
        except Exception as e:
            ok, msg = False, f"fetch error: {type(e).__name__} {e}"
        print(f"  [{'OK ' if ok else 'FAIL'}] {sym} {itv}: {msg}  ({time.time()-t0:.1f}s)")
        results.append(dict(symbol=sym, interval=itv, file=os.path.basename(path), ok=bool(ok), detail=msg))

    npass = sum(1 for r in results if r["ok"])
    summary = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%S"), days=DAYS,
                   passed=npass, total=len(results), results=results)
    _out = os.path.join(HERE, "refetch_result.json")
    _tmp = _out + ".tmp.%d" % os.getpid()
    with open(_tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.flush(); os.fsync(f.fileno())
    os.replace(_tmp, _out)
    print("\n" + "=" * 72)
    print(f"RESULT: {npass}/{len(results)} re-fetched & verified clean")
    for r in results:
        print(f"  {'PASS' if r['ok'] else 'FAIL'}  {r['symbol']:10s} {r['interval']:4s}  {r['detail']}")
    print("=" * 72)
    print("Wrote refetch_result.json")
    return 0 if npass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
