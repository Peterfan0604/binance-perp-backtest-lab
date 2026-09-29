#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os, io, json, time
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import argparse
try:
    import requests
except Exception:
    requests = None
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SPOT_CACHE = os.path.join(HERE, "spot_cache")
CANON_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time"]
DAY_MS = 86_400_000
YF_URL = "https://query1.finance.yahoo.com/v8/finance/chart/%s"

SYMBOL_MAP = {
    "MUUSDT":    dict(underlying="MU",    tier="A", note="Micron"),
    "AVGOUSDT":  dict(underlying="AVGO",  tier="A", note="Broadcom"),
    "GOOGLUSDT": dict(underlying="GOOGL", tier="A", note="Alphabet"),
    "TSMUSDT":   dict(underlying="TSM",   tier="A", note="TSMC ADR"),
    "MSFTUSDT":  dict(underlying="MSFT",  tier="A", note="Microsoft"),
    "LRCXUSDT":  dict(underlying="LRCX",  tier="A", note="Lam Research"),
    "INTCUSDT":  dict(underlying="INTC",  tier="A", note="Intel"),
    "NVDAUSDT":  dict(underlying="NVDA",  tier="A", note="Nvidia(2026-09-30 加:B 層 universe,日線級策略用)"),
    "QQQUSDT":   dict(underlying="QQQ",   tier="A", note="Invesco QQQ(那斯達克100 ETF;2026-09-30 加)"),
    "COHRUSDT":  dict(underlying="COHR",  tier="B", note="Coherent"),
    "COINUSDT":  dict(underlying="COIN",  tier="B", note="Coinbase (2021+)"),
    "SOXLUSDT":  dict(underlying="SOXL",  tier="C", note="3x 槓桿半導 ETF — 路徑相依、非單一標的 → skip v1"),
    "MSTRUSDT":  dict(underlying="MSTR",  tier="C", note="crypto 代理(BTC 儲備)→ skip v1"),
    "SNDKUSDT":  dict(underlying="SNDK",  tier="C", note="SanDisk 2025 重新上市、短史 → skip v1"),
    "IRENUSDT":  dict(underlying="IREN",  tier="C", note="IREN crypto miner、短史/波動 → skip v1"),
    "SPCXUSDT":  dict(underlying=None,    tier="C", note="pre-IPO/無公開現貨 → 不適用"),
    "STXXUSDT":  dict(underlying=None,    tier="C", note="標的不明/結構異 → 不適用"),
}


def yahoo_fetch_daily(ticker, session=None):
    if requests is None:
        raise RuntimeError("requests 不可用(離線)——抓取需本機連網")
    now = int(time.time())
    params = dict(period1=0, period2=now, interval="1d", events="div,split")
    r = (session or requests).get(YF_URL % ticker, params=params,
                                  headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    j = r.json()
    res = (j.get("chart") or {}).get("result")
    if not res:
        raise RuntimeError("%s: Yahoo 無資料(%s)" % (ticker, (j.get("chart") or {}).get("error")))
    return res[0]


def to_canonical(res):
    ts = res["timestamp"]
    q = res["indicators"]["quote"][0]
    adj = res["indicators"]["adjclose"][0]["adjclose"]
    rows = []
    for i, t in enumerate(ts):
        o, h, l, c, v, a = q["open"][i], q["high"][i], q["low"][i], q["close"][i], q["volume"][i], adj[i]
        if o is None or h is None or l is None or c is None or a is None or c == 0:
            continue
        f = a / c
        ot = int(t) * 1000
        rows.append((ot, o * f, h * f, l * f, c * f, float(v or 0), ot + DAY_MS - 1))
    df = pd.DataFrame(rows, columns=CANON_COLS)
    if len(df):
        df = df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    return df


def qa_spot_df(df):
    issues = []
    if df is None or len(df) < 50:
        issues.append("too_few_rows:%s" % (None if df is None else len(df)))
        return (False, issues)
    if list(df.columns) != CANON_COLS:
        issues.append("schema_mismatch")
    ot = df["open_time"].values.astype("int64")
    if not (np.diff(ot) > 0).all():
        issues.append("open_time_not_strictly_increasing")
    for c in ("open", "high", "low", "close"):
        v = df[c].values.astype(float)
        if not np.isfinite(v).all():
            issues.append("nan_in_%s" % c)
        if (v <= 0).any():
            issues.append("nonpositive_%s" % c)
    hi, lo = df["high"].values.astype(float), df["low"].values.astype(float)
    op, cl = df["open"].values.astype(float), df["close"].values.astype(float)
    if (hi < lo).any():
        issues.append("high_lt_low")
    if ((op > hi) | (op < lo) | (cl > hi) | (cl < lo)).any():
        issues.append("ohlc_out_of_hl")
    if (df["close_time"].values.astype("int64") <= ot).any():
        issues.append("close_time_le_open_time")
    return (len(issues) == 0, issues)


def write_spot(ticker, df, source_meta):
    os.makedirs(SPOT_CACHE, exist_ok=True)
    path = os.path.join(SPOT_CACHE, "%s_1d.csv" % ticker)
    tmp = path + ".tmp.%d" % os.getpid()
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    prov = dict(ticker=ticker, interval="1d", schema=CANON_COLS, rows=int(len(df)),
                first_ms=int(df["open_time"].iloc[0]), last_ms=int(df["open_time"].iloc[-1]),
                **source_meta)
    pv = os.path.join(SPOT_CACHE, "%s_1d.provenance.json" % ticker)
    ptmp = pv + ".tmp.%d" % os.getpid()
    with open(ptmp, "w", encoding="utf-8") as f:
        json.dump(prov, f, ensure_ascii=False, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.replace(ptmp, pv)
    return path


def _source_meta(fetched_utc):
    return dict(
        source="yahoo-v8-chart (free)",
        adjustment="split+dividend: OHLC *= adjclose/close; volume=yahoo split-adjusted (股利不影響股數)",
        session="daily (bar=交易日;RTH close 為主)",
        granularity_note="免費源僅深日線;分鐘級深歷史需付費 API=使用者成本決策(提案 §7)",
        governance="研究輔助;餵入排名/晉升=R-6/G1 待拍板;Champion 凍結",
        fetched_utc=fetched_utc,
    )


def resolve_tickers(arg_tickers):
    if arg_tickers:
        want = {t.strip().upper() for t in arg_tickers.split(",") if t.strip()}
        out = []
        for perp, m in SYMBOL_MAP.items():
            if m["underlying"] and m["underlying"].upper() in want:
                out.append((m["underlying"], m["tier"], m["note"]))
        return out
    return [(m["underlying"], m["tier"], m["note"]) for m in SYMBOL_MAP.values()
            if m["underlying"] and m["tier"] in ("A", "B")]


def fetch_ingest(arg_tickers=None):
    targets = resolve_tickers(arg_tickers)
    if not targets:
        print("無 tier A/B 目標(或 --tickers 未匹配);tier C 邊例 v1 skip。見 --list。")
        return 1
    fetched_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta = _source_meta(fetched_utc)
    n_ok = 0
    print("R-7 現貨 ingest → spot_cache/(僅 1d;調整=split+dividend;來源 Yahoo)")
    for tk, tier, note in targets:
        try:
            res = yahoo_fetch_daily(tk)
            df = to_canonical(res)
            ok, issues = qa_spot_df(df)
            if not ok:
                print("  [QA-FAIL] %-6s %s → 不落檔(fail-closed)" % (tk, issues))
                continue
            path = write_spot(tk, df, dict(meta, tier=tier, note=note))
            span = "%s..%s" % (pd.Timestamp(df["open_time"].iloc[0], unit="ms").date(),
                               pd.Timestamp(df["open_time"].iloc[-1], unit="ms").date())
            print("  [OK]   %-6s tier %s  rows=%-5d %s → %s" % (tk, tier, len(df), span, os.path.basename(path)))
            n_ok += 1
            time.sleep(0.3)
        except Exception as e:
            print("  [ERR]  %-6s %s: %s" % (tk, type(e).__name__, str(e)[:80]))
    print("完成:%d/%d 落檔(spot_cache/;proxy_backtest.py 可消費)。tier C 邊例未抓(提案 §3)。" % (n_ok, len(targets)))
    return 0 if n_ok else 1


def print_map():
    print("perp → underlying 代理映射(提案 §7/§39;A/B=v1 抓,C=邊例 skip):")
    for perp, m in SYMBOL_MAP.items():
        print("  %-11s → %-6s [tier %s] %s" % (perp, m["underlying"] or "—", m["tier"], m["note"]))


def _synth_yahoo(n=120, split_at=None):
    t0 = 1_600_000_000
    ts = [t0 + i * 86400 for i in range(n)]
    base = [100.0 + i * 0.1 for i in range(n)]
    op = base[:]; hi = [b + 1 for b in base]; lo = [b - 1 for b in base]; cl = base[:]; vol = [1000 + i for i in range(n)]
    adj = cl[:]
    if split_at:
        for i in range(split_at):
            adj[i] = cl[i] * 0.5
    return dict(timestamp=ts, indicators=dict(quote=[dict(open=op, high=hi, low=lo, close=cl, volume=vol)],
                                              adjclose=[dict(adjclose=adj)]))


def selftest():
    npass = nfail = 0
    def ck(name, cond):
        nonlocal npass, nfail
        ok = bool(cond); npass += ok; nfail += (not ok)
        print("  [%s] %s" % ("PASS" if ok else "FAIL", name))

    res = _synth_yahoo(120, split_at=60)
    df = to_canonical(res)
    ck("canonical schema 對齊 data_cache", list(df.columns) == CANON_COLS)
    ck("canonical 全部 bar 保留(無 null)", len(df) == 120)
    ck("open_time 為 ms 且嚴格遞增", (np.diff(df["open_time"].values) == DAY_MS).all())
    ck("split 調整已套用(前段 close 減半)", abs(df["close"].iloc[0] - 100.0 * 0.5) < 1e-9)
    ck("末根因子=1(不調整)", abs(df["close"].iloc[-1] - (100.0 + 119 * 0.1)) < 1e-6)

    res2 = _synth_yahoo(80)
    res2["indicators"]["quote"][0]["close"][10] = None
    res2["indicators"]["adjclose"][0]["adjclose"][10] = None
    df2 = to_canonical(res2)
    ck("null bar 整根跳過", len(df2) == 79)

    ok, iss = qa_spot_df(df); ck("QA 好資料 → ok", ok and not iss)
    bad = df.copy(); bad.loc[5, "open_time"] = bad.loc[4, "open_time"]
    ck("QA 抓 open_time 非嚴格遞增", not qa_spot_df(bad)[0])
    bad2 = df.copy(); bad2.loc[5, "close"] = np.nan
    ck("QA 抓 NaN", not qa_spot_df(bad2)[0])
    bad3 = df.copy(); bad3.loc[5, "low"] = -1.0
    ck("QA 抓 非正價", not qa_spot_df(bad3)[0])
    bad4 = df.copy(); bad4.loc[5, "high"] = bad4.loc[5, "low"] - 1
    ck("QA 抓 high<low", not qa_spot_df(bad4)[0])
    ck("QA 抓 列數過少", not qa_spot_df(df.head(10))[0])

    ck("tier 皆合法 A/B/C", all(m["tier"] in ("A", "B", "C") for m in SYMBOL_MAP.values()))
    ck("tier A/B underlying 非空", all(m["underlying"] for m in SYMBOL_MAP.values() if m["tier"] in ("A", "B")))
    ck("resolve 預設=tier A/B", len(resolve_tickers(None)) == sum(1 for m in SYMBOL_MAP.values() if m["tier"] in ("A", "B")))
    ck("resolve --tickers 過濾", [x[0] for x in resolve_tickers("MU,AVGO")] == ["MU", "AVGO"] or
       sorted(x[0] for x in resolve_tickers("MU,AVGO")) == ["AVGO", "MU"])

    tdir_before = set(os.listdir(SPOT_CACHE)) if os.path.isdir(SPOT_CACHE) else set()
    p = write_spot("_SELFTEST", df, _source_meta("1970-01-01T00:00:00Z"))
    ck("write_spot 路徑在 spot_cache/ 下", os.path.abspath(p).startswith(os.path.abspath(SPOT_CACHE) + os.sep))
    rb = pd.read_csv(p)
    ck("寫出 CSV schema + QA 複驗過", list(rb.columns) == CANON_COLS and qa_spot_df(rb)[0])
    ck("provenance sidecar 已寫", os.path.exists(os.path.join(SPOT_CACHE, "_SELFTEST_1d.provenance.json")))
    for f in ("_SELFTEST_1d.csv", "_SELFTEST_1d.provenance.json"):
        fp = os.path.join(SPOT_CACHE, f)
        if os.path.exists(fp) and f not in tdir_before:
            os.remove(fp)

    print("\nselftest: %d PASS / %d FAIL" % (npass, nfail))
    return 0 if nfail == 0 else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="R-7 現貨代理資料 抓取/調整/ingest/QA(→ spot_cache/;proxy_backtest 消費)")
    ap.add_argument("--selftest", action="store_true", help="離線自我驗證(不連網)")
    ap.add_argument("--list", action="store_true", help="印 symbol 映射表 + tier")
    ap.add_argument("--fetch", action="store_true", help="抓 tier A/B(或 --tickers)→ spot_cache/(需連網)")
    ap.add_argument("--tickers", help="逗號分隔 underlying(如 MU,AVGO);省略=tier A/B 全部")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.list:
        print_map(); return 0
    if a.fetch:
        return fetch_ingest(a.tickers)
    ap.print_help()
    print("\n沙盒無網路:--fetch 一律本機執行。分鐘級深歷史需付費源=使用者決策(提案 §7)。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
