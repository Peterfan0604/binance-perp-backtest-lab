# -*- coding: utf-8 -*-
import argparse
import os
import sys
import time

DEFAULT_SYMBOLS = ["MUUSDT", "AVGOUSDT", "GOOGLUSDT", "TSMUSDT", "MSFTUSDT"]
PREMIUM_COLS = ["ts", "mark", "index", "basis", "basis_bps", "funding", "next_funding", "est_settle"]
BOOK_COLS = ["ts", "bid", "bid_qty", "ask", "ask_qty", "mid", "spread", "spread_bps"]
OI_COLS = ["ts", "oi"]


def parse_premium(j):
    ts = int(j["time"])
    mark = float(j["markPrice"]); index = float(j["indexPrice"])
    funding = float(j.get("lastFundingRate", 0) or 0)
    nf = int(j.get("nextFundingTime", 0) or 0)
    est = float(j.get("estimatedSettlePrice", 0) or 0)
    basis = mark - index
    basis_bps = ((mark / index - 1.0) * 1e4) if index > 0 else float("nan")
    return dict(ts=ts, mark=mark, index=index, basis=basis, basis_bps=basis_bps,
                funding=funding, next_funding=nf, est_settle=est)


def parse_book(j, now_ms=None):
    ts = int(j.get("time") or now_ms or 0)
    bid = float(j["bidPrice"]); bidq = float(j["bidQty"])
    ask = float(j["askPrice"]); askq = float(j["askQty"])
    mid = ((bid + ask) / 2.0) if (bid > 0 and ask > 0) else float("nan")
    spread = ask - bid
    spread_bps = (spread / mid * 1e4) if (mid == mid and mid > 0) else float("nan")
    return dict(ts=ts, bid=bid, bid_qty=bidq, ask=ask, ask_qty=askq,
                mid=mid, spread=spread, spread_bps=spread_bps)


def parse_oi(j, now_ms=None):
    ts = int(j.get("time") or now_ms or 0)
    return dict(ts=ts, oi=float(j["openInterest"]))


def _last_ts(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - 512))
            lines = f.read().decode("utf-8", "ignore").strip().splitlines()
        if not lines:
            return None
        first = lines[-1].split(",")[0]
        return int(float(first))
    except Exception:
        return None


def _repair_tail(path, cols, max_lines=4):
    try:
        size = os.path.getsize(path)
    except OSError:
        return 0
    if size == 0:
        return 0
    header = ",".join(cols)
    try:
        with open(path, "rb") as f:
            f.seek(max(0, size - 8192))
            tail = f.read()
        base = size - len(tail)
        keep = len(tail)
        for _ in range(max_lines):
            seg = tail[:keep]
            if not seg:
                break
            if not seg.endswith(b"\n"):
                nl = seg.rfind(b"\n")
                if nl < 0 and base > 0:
                    return 0
                keep = nl + 1 if nl >= 0 else 0
                continue
            body = seg[:-1]
            nl = body.rfind(b"\n")
            if nl < 0 and base > 0:
                return 0
            line = body[nl + 1:].decode("utf-8", "ignore").rstrip("\r")
            if line == header:
                break
            fld = line.split(",")
            good = (len(fld) == len(cols))
            if good:
                try:
                    int(float(fld[0]))
                except Exception:
                    good = False
            if good:
                break
            keep = nl + 1 if nl >= 0 else 0
        trimmed = len(tail) - keep
        if trimmed > 0:
            with open(path, "rb+") as f:
                f.truncate(base + keep)
            print("[repair] %s: trimmed %d bytes broken tail (crash 殘留自癒)" % (path, trimmed))
            return trimmed
        return 0
    except Exception as e:
        print("[repair] %s: tail check failed (%s) — file left as-is" % (path, e))
        return 0


def append_row(path, row, cols):
    assert cols[0] == "ts", "ts must be the first column"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if os.path.exists(path):
        _repair_tail(path, cols)
    last = _last_ts(path)
    if last is not None and int(row["ts"]) <= last:
        return False
    new_file = (not os.path.exists(path)) or os.path.getsize(path) == 0
    data = ",".join(_fmt(row[c]) for c in cols) + "\n"
    if new_file:
        data = ",".join(cols) + "\n" + data
    enc = data.encode("utf-8")
    with open(path, "ab") as f:
        f.write(enc)
        f.flush()
        os.fsync(f.fileno())
    with open(path, "rb") as f:
        f.seek(max(0, os.path.getsize(path) - len(enc)))
        got = f.read()
    if got != enc:
        raise RuntimeError("append_row post-write verify FAILED: %s ts=%s (檔尾與寫入不符 — FS/掛載異常?)"
                           % (path, row.get("ts")))
    return True


def _fmt(v):
    if isinstance(v, float):
        if v != v:
            return ""
        return repr(v)
    return str(v)


def _client():
    from qr_data import _get, BINANCE_FAPI
    return _get, BINANCE_FAPI


def fetch_premium(sym):
    g, base = _client()
    return parse_premium(g(f"{base}/fapi/v1/premiumIndex", {"symbol": sym}))


def fetch_book(sym):
    g, base = _client()
    return parse_book(g(f"{base}/fapi/v1/ticker/bookTicker", {"symbol": sym}), now_ms=int(time.time() * 1000))


def fetch_oi(sym):
    g, base = _client()
    return parse_oi(g(f"{base}/fapi/v1/openInterest", {"symbol": sym}), now_ms=int(time.time() * 1000))


def backfill_klines(sym, interval, days, kind, cache_dir):
    g, base = _client()
    short = "mark" if kind == "markPriceKlines" else "index"
    path = os.path.join(cache_dir, "raw", f"{short}_{sym}_{interval}.csv")
    step = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "1d": 86_400_000}.get(interval, 3_600_000)
    now = int(time.time() * 1000); cur = now - days * 86_400_000; wrote = 0
    while cur < now:
        d = g(f"{base}/fapi/v1/{kind}", {"symbol": sym, "interval": interval, "startTime": cur, "limit": 1500})
        if not d:
            break
        for k in d:
            append_row(path, dict(ts=int(k[0]), open=float(k[1]), high=float(k[2]),
                                  low=float(k[3]), close=float(k[4])),
                       ["ts", "open", "high", "low", "close"])
            wrote += 1
        cur = d[-1][0] + step
        if len(d) < 1500:
            break
        time.sleep(0.15)
    return path, wrote


def run_once(symbols, cache_dir):
    raw = os.path.join(cache_dir, "raw")
    counts = {"premium": 0, "book": 0, "oi": 0, "errors": 0}
    for sym in symbols:
        for kind, fetch, cols in (("premium", fetch_premium, PREMIUM_COLS),
                                  ("book", fetch_book, BOOK_COLS),
                                  ("oi", fetch_oi, OI_COLS)):
            try:
                row = fetch(sym)
                if append_row(os.path.join(raw, f"{kind}_{sym}.csv"), row, cols):
                    counts[kind] += 1
            except Exception as e:
                counts["errors"] += 1
                print(f"  [warn] {kind} {sym}: {type(e).__name__}: {str(e)[:80]}")
    return counts


def poll(symbols, interval_s, duration_s, cache_dir):
    print(f"[collector] READ-ONLY public market data; store-only; never trades; no API key. "
          f"symbols={symbols} interval={interval_s}s duration={duration_s}s")
    t0 = time.time(); n = 0
    while True:
        c = run_once(symbols, cache_dir); n += 1
        print(f"[{time.strftime('%H:%M:%S')}] pass {n}: +premium {c['premium']} +book {c['book']} +oi {c['oi']} (errors {c['errors']})")
        if duration_s <= 0 or (time.time() - t0) >= duration_s:
            break
        time.sleep(max(1, interval_s))
    print(f"[collector] done: {n} passes -> {os.path.join(cache_dir, 'raw')}")


def collect_liquidations_note():
    return ("liquidations require a websocket collector (!forceOrder@arr); deferred as a pinned-dependency "
            "follow-up to avoid introducing a heavy dep here. REST has no public liquidation history.")


def selftest():
    import tempfile, pandas as pd
    print("=" * 70); print(" qr_collect 自我驗證(合成資料,無需網路)"); print("=" * 70)
    ok = []

    pr = parse_premium({"time": 1000, "markPrice": "101.0", "indexPrice": "100.0",
                        "lastFundingRate": "0.0001", "nextFundingTime": 2000, "estimatedSettlePrice": "100.5"})
    ok1 = (pr["basis"] == 1.0 and abs(pr["basis_bps"] - 100.0) < 1e-9 and pr["funding"] == 0.0001 and pr["ts"] == 1000)
    bk = parse_book({"time": 1000, "bidPrice": "99.0", "bidQty": "5", "askPrice": "101.0", "askQty": "7"})
    ok1 = ok1 and (bk["mid"] == 100.0 and bk["spread"] == 2.0 and abs(bk["spread_bps"] - 200.0) < 1e-9)
    oi = parse_oi({"time": 1000, "openInterest": "1234.5"})
    ok1 = ok1 and (oi["oi"] == 1234.5)
    ok.append(ok1); print(f"[1] 解析 basis/spread/oi 衍生欄位:{'PASS' if ok1 else 'FAIL'}")

    d = tempfile.mkdtemp(); p = os.path.join(d, "raw", "premium_TEST.csv")
    w1 = append_row(p, dict(parse_premium({"time": 1000, "markPrice": "101", "indexPrice": "100",
                                           "lastFundingRate": "0", "nextFundingTime": 0, "estimatedSettlePrice": "0"})), PREMIUM_COLS)
    w2 = append_row(p, dict(parse_premium({"time": 2000, "markPrice": "102", "indexPrice": "100",
                                           "lastFundingRate": "0", "nextFundingTime": 0, "estimatedSettlePrice": "0"})), PREMIUM_COLS)
    w3 = append_row(p, dict(ts=2000, mark=9, index=9, basis=0, basis_bps=0, funding=0, next_funding=0, est_settle=0), PREMIUM_COLS)
    w4 = append_row(p, dict(ts=1500, mark=9, index=9, basis=0, basis_bps=0, funding=0, next_funding=0, est_settle=0), PREMIUM_COLS)
    df = pd.read_csv(p)
    ok2 = (w1 and w2 and not w3 and not w4 and len(df) == 2
           and list(df["ts"]) == [1000, 2000] and df["ts"].is_monotonic_increasing
           and list(df.columns) == PREMIUM_COLS)
    ok.append(ok2); print(f"[2] append 嚴格遞增去重 + 表頭 + 重載:{'PASS' if ok2 else 'FAIL'}(寫入 {len(df)} 列,monotonic={df['ts'].is_monotonic_increasing})")

    pr0 = parse_premium({"time": 3000, "markPrice": "1", "indexPrice": "0", "lastFundingRate": "0",
                         "nextFundingTime": 0, "estimatedSettlePrice": "0"})
    append_row(p, pr0, PREMIUM_COLS); df2 = pd.read_csv(p)
    ok3 = (pr0["basis_bps"] != pr0["basis_bps"]) and bool(df2["basis_bps"].isna().iloc[-1]) and len(df2) == 3
    ok.append(ok3); print(f"[3] NaN 安全(index=0):{'PASS' if ok3 else 'FAIL'}")

    rej = append_row(p, dict(ts=2500, mark=1, index=1, basis=0, basis_bps=0, funding=0, next_funding=0, est_settle=0), PREMIUM_COLS)
    acc = append_row(p, dict(ts=4000, mark=1, index=1, basis=0, basis_bps=0, funding=0, next_funding=0, est_settle=0), PREMIUM_COLS)
    df3 = pd.read_csv(p)
    ok4 = (rej is False) and (acc is True) and df3["ts"].is_monotonic_increasing and bool(df3["ts"].is_unique) and list(df3["ts"]) == [1000, 2000, 3000, 4000]
    ok.append(ok4); print(f"[4] 較舊拒絕/較新接受 → 單調+唯一(防亂序/重複):{'PASS' if ok4 else 'FAIL'}")

    print("\n" + "=" * 70); print(f" 結果:{sum(ok)}/{len(ok)} 通過"); print("=" * 70)
    if all(ok):
        print("收集器正確:公開唯讀解析正確、存檔 ts 嚴格遞增去重、NaN 安全、資料完整性守住(CI-1#5)。")
    else:
        print("有測項未過,請把 FAIL 貼回。")
    return all(ok)


def qa_raw(cache_dir):
    import glob
    import pandas as pd
    raw = os.path.join(cache_dir, "raw")
    results = []
    n_fail = 0
    for fp in sorted(glob.glob(os.path.join(raw, "*.csv"))):
        name = os.path.basename(fp)
        try:
            df = pd.read_csv(fp)
            if "ts" not in df.columns or len(df) == 0:
                results.append((name, "WARN", "empty / no ts")); continue
            issues = []
            if not df["ts"].is_monotonic_increasing:
                issues.append("ts not monotonic")
            if not bool(df["ts"].is_unique):
                issues.append("ts duplicated")
            nat = int(df["ts"].isna().sum())
            if nat:
                issues.append(f"{nat} NaN ts")
            if name.startswith("book_") and "spread_bps" in df.columns:
                neg = int((df["spread_bps"].dropna() < 0).sum())
                if neg:
                    issues.append(f"{neg} negative spread")
            status = "FAIL" if issues else "OK"
            n_fail += int(bool(issues))
            results.append((name, status, f"{len(df)} rows" + ("; " + ", ".join(issues) if issues else "")))
        except Exception as e:
            results.append((name, "FAIL", f"{type(e).__name__}: {str(e)[:60]}")); n_fail += 1
    return results, n_fail


def main():
    ap = argparse.ArgumentParser(description="Binance perp RAW market-data collector (public read-only, store-only)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--qa", action="store_true", help="offline health-check the raw/ collected files")
    ap.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    ap.add_argument("--interval", type=int, default=60, help="seconds between snapshots")
    ap.add_argument("--duration", type=int, default=0, help="total seconds to poll (0 = one pass)")
    ap.add_argument("--backfill-days", type=int, default=0, help="if >0, backfill mark+index klines this many days")
    ap.add_argument("--tf", default="1h", help="interval for backfill klines")
    ap.add_argument("--cache-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache"))
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.qa:
        res, nf = qa_raw(args.cache_dir)
        for name, status, msg in res:
            print(f"  [{status}] {name}: {msg}")
        print(f"raw QA: {len(res)} files, {nf} FAIL")
        sys.exit(0 if nf == 0 else 1)
    syms = [s.upper() for s in args.symbols]
    if args.backfill_days > 0:
        for sym in syms:
            for kind in ("markPriceKlines", "indexPriceKlines"):
                try:
                    p, n = backfill_klines(sym, args.tf, args.backfill_days, kind, args.cache_dir)
                    print(f"  backfill {kind} {sym} {args.tf}: +{n} -> {p}")
                except Exception as e:
                    print(f"  [warn] backfill {kind} {sym}: {type(e).__name__}: {str(e)[:80]}")
    poll(syms, args.interval, args.duration, args.cache_dir)


if __name__ == "__main__":
    main()
